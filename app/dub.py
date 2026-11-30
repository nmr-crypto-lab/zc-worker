"""Dub a finished cartoon into another language without touching the picture.

film (mp4, Russian voices) -> voices and background split (demucs) -> where each line is spoken (energy on the voice track,
matched in order to the screenplay) -> Claude translates each line to fit its time -> the same voices say it in the new
language (Chatterbox, cloned from each hero's own lines) -> fitted to the slot -> mixed over the original background.
No lip sync: the mouths keep moving as in the original, like a TV dub.

    python dub.py <comic_id> <lang> [out.mp4]
"""
import json, os, subprocess, sys, tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import store as ST
import llm
import zc_paths as P

LANGS = {"en": "English", "ru": "Russian", "id": "Indonesian", "th": "Thai", "de": "German", "es": "Spanish", "fr": "French"}
SR = 44100


def sh(*a):
    subprocess.run(a, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def utterances(d):
    """the spoken parts in the order the clips say them: the narrator's caption first, then the lines"""
    out = []
    for i, p in enumerate(d["panels"]):
        if p.get("caption"):
            out.append({"panel": i, "who": "narrator", "text": p["caption"]})
        for l in p.get("lines") or []:
            out.append({"panel": i, "who": l["who"], "text": l["text"]})
    return out


def speech_regions(vox, n, sr=SR):
    """where speech is on the voice track, merged or split until there are exactly n parts"""
    mono = vox.mean(axis=1) if vox.ndim > 1 else vox
    hop = int(sr * 0.02)
    rms = np.sqrt(np.convolve(mono ** 2, np.ones(hop) / hop, "same")[::hop])
    thr = max(0.02 * rms.max(), np.percentile(rms, 30) * 2.5)
    on = rms > thr
    regs, start = [], None
    for k, v in enumerate(on):
        if v and start is None:
            start = k
        if not v and start is not None:
            regs.append([start, k]); start = None
    if start is not None:
        regs.append([start, len(on)])
    merged = []                                     # glue tiny gaps inside a sentence
    for r in regs:
        if merged and r[0] - merged[-1][1] < int(0.3 / 0.02):
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    regs = [r for r in merged if r[1] - r[0] >= int(0.3 / 0.02)]
    while len(regs) > n:                            # too many: join the pair with the smallest gap
        g = min(range(len(regs) - 1), key=lambda k: regs[k + 1][0] - regs[k][1])
        regs[g] = [regs[g][0], regs[g + 1][1]]; del regs[g + 1]
    while len(regs) < n and regs:                   # too few: cut the longest at its quietest point
        k = max(range(len(regs)), key=lambda k: regs[k][1] - regs[k][0])
        a, b = regs[k]
        if b - a < 30:
            break
        mid = a + 10 + int(np.argmin(rms[a + 10:b - 10]))
        regs[k:k + 1] = [[a, mid], [mid, b]]
    return [(a * 0.02, b * 0.02) for a, b in regs]


TRANSLATE = """You translate the spoken lines of a short family cartoon for dubbing into LANG.
Each line has the seconds it must fit into. Keep the meaning, the jokes and the warmth; keep it natural and easy to say aloud;
make it about as long as the original so it fits the time (shorter is fine, longer is not). Names stay as they are.
Return ONLY JSON: {"lines": ["...", "..."]} in the same order and count."""


def translate(utts, lang):
    items = [{"who": u["who"], "text": u["text"], "seconds": round(u["end"] - u["start"], 1)} for u in utts]
    d = llm.ask_json(TRANSLATE.replace("LANG", LANGS.get(lang, lang)), json.dumps(items, ensure_ascii=False), max_tokens=2000)
    lines = d.get("lines") or []
    if len(lines) != len(utts):
        raise RuntimeError(f"translation came back with {len(lines)} lines for {len(utts)}")
    return [str(x).strip() for x in lines]


def fit(wav, sr, slot):
    """speed it up (at most 1.35x) when it is longer than its slot; never slow down"""
    dur = len(wav) / sr
    if dur <= slot:
        return wav
    t = min(dur / slot, 1.35)
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "a.wav"), os.path.join(td, "b.wav")
        sf.write(a, wav, sr)
        sh("ffmpeg", "-y", "-i", a, "-filter:a", f"atempo={t:.3f}", b)
        w, _ = sf.read(b)
    return w


def dub(cid, lang, out=None, log=print):
    c = ST.comic(cid)
    files = ST.comic_files(cid)
    film = (files.get("film") or [None])[0]
    if not film:
        raise RuntimeError("no film yet")
    d = c["data"]
    work = os.path.join(P.ROOT, "dub", cid)
    os.makedirs(work, exist_ok=True)
    src = os.path.join(P.OUTPUT, film)
    wav = os.path.join(work, "film.wav")
    sh("ffmpeg", "-y", "-i", src, "-vn", "-ac", "2", "-ar", str(SR), wav)
    log("split voices and background")
    sh(sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", "htdemucs", "-o", work, wav)
    sep = os.path.join(work, "htdemucs", "film")
    vox, _ = sf.read(os.path.join(sep, "vocals.wav"))
    bg, _ = sf.read(os.path.join(sep, "no_vocals.wav"))
    utts = utterances(d)
    total = len(vox) / SR
    # the film is the clips one after another: find the lines inside each clip's own window (much surer than the whole film)
    durs = []
    for i in range(len(d["panels"])):
        clip = (files.get(f"clip:{i}") or [None])[0]
        durs.append(float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                          os.path.join(P.OUTPUT, clip)], capture_output=True, text=True).stdout or 0) if clip else 0.0)
    scale = total / (sum(durs) or total)
    regs, t0 = [], 0.0
    for i, dur in enumerate(durs):
        a, b = t0, t0 + dur * scale
        t0 = b
        want = sum(1 for u in utts if u["panel"] == i)
        if not want:
            continue
        got = speech_regions(vox[int(a * SR):int(b * SR)], want)
        if len(got) != want:
            raise RuntimeError(f"scene {i + 1}: found {len(got)} spoken parts, the screenplay has {want}")
        regs += [(a + x, a + y) for x, y in got]
    for k, (u, (a, b)) in enumerate(zip(utts, regs)):
        u["start"], u["end"] = a, b
        nxt = regs[k + 1][0] if k + 1 < len(regs) else total
        u["slot"] = min(nxt, b + 0.6) - a
    log("found the lines: " + ", ".join(f"{u['who']} {u['start']:.1f}-{u['end']:.1f}" for u in utts))
    refs = {}                                       # each voice: its own longest parts, up to ~10 s
    for who in {u["who"] for u in utts}:
        parts = sorted([u for u in utts if u["who"] == who], key=lambda u: u["start"] - u["end"])
        chunks, got = [], 0.0
        for u in parts:
            chunks.append(vox[int(u["start"] * SR):int(u["end"] * SR)])
            got += u["end"] - u["start"]
            if got > 10:
                break
        refs[who] = os.path.join(work, f"ref_{who}.wav")
        sf.write(refs[who], np.concatenate(chunks), SR)
    log("translate")
    new = translate(utts, lang)
    for u, t in zip(utts, new):
        u["new"] = t
    log("voice the lines")
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    track = np.zeros(len(vox), dtype=np.float32)
    for u in utts:
        w = tts.generate(u["new"], language_id=lang, audio_prompt_path=refs[u["who"]], exaggeration=0.6, cfg_weight=0.5)
        w = w.squeeze().cpu().numpy() if hasattr(w, "cpu") else np.asarray(w).squeeze()
        import librosa
        w = librosa.resample(w, orig_sr=tts.sr, target_sr=SR)
        w = fit(w, SR, u["slot"])
        a = int(u["start"] * SR)
        seg = vox[int(u["start"] * SR):int(u["end"] * SR)]
        gain = (np.sqrt((seg ** 2).mean()) + 1e-6) / (np.sqrt((w ** 2).mean()) + 1e-6)
        w = np.clip(w * min(gain, 4.0), -1, 1)
        n = min(len(w), len(track) - a)
        track[a:a + n] += w[:n].astype(np.float32)
        log(f"  {u['who']}: {u['new']}")
    del tts
    torch.cuda.empty_cache()
    mix = bg + track[:, None]
    peak = np.abs(mix).max()
    if peak > 0.98:
        mix *= 0.98 / peak
    mixed = os.path.join(work, f"mix_{lang}.wav")
    sf.write(mixed, mix, SR)
    key = out or f"video/film/{cid}_{lang}.mp4"
    dst = key if os.path.isabs(key) else os.path.join(P.OUTPUT, key)
    sh("ffmpeg", "-y", "-i", src, "-i", mixed, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", dst)
    json.dump(utts, open(os.path.join(work, f"lines_{lang}.json"), "w"), ensure_ascii=False, indent=1)
    log("done: " + key)
    return key


if __name__ == "__main__":
    dub(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
