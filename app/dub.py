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


def speech_regions(vox, n=None, sr=SR, gap=0.3, shortest=0.3):
    """where speech is on the voice track (10 ms steps); with n: merged or split until there are exactly n parts"""
    mono = vox.mean(axis=1) if vox.ndim > 1 else vox
    st = 0.01
    hop = int(sr * st)
    rms = np.sqrt(np.convolve(mono ** 2, np.ones(hop * 2) / (hop * 2), "same")[::hop])
    thr = max(0.04 * rms.max(), np.percentile(rms, 25) * 3)
    on = rms > thr
    regs, start = [], None
    for k, v in enumerate(on):
        if v and start is None:
            start = k
        if not v and start is not None:
            regs.append([start, k]); start = None
    if start is not None:
        regs.append([start, len(on)])
    merged = []                                     # glue tiny gaps inside a word or a sentence
    for r in regs:
        if merged and r[0] - merged[-1][1] < int(gap / st):
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    regs = [r for r in merged if r[1] - r[0] >= int(shortest / st)]
    if n is not None:
        while len(regs) > n:                        # too many: join the pair with the smallest gap
            g = min(range(len(regs) - 1), key=lambda k: regs[k + 1][0] - regs[k][1])
            regs[g] = [regs[g][0], regs[g + 1][1]]; del regs[g + 1]
        while len(regs) < n and regs:               # too few: cut the longest at its quietest point
            k = max(range(len(regs)), key=lambda k: regs[k][1] - regs[k][0])
            a, b = regs[k]
            if b - a < 60:
                break
            mid = a + 20 + int(np.argmin(rms[a + 20:b - 20]))
            regs[k:k + 1] = [[a, mid], [mid, b]]
    return [(a * st, b * st) for a, b in regs]


def _norm(w):
    return "".join(ch for ch in w.lower().replace("ё", "е") if ch.isalnum())


def whisper_words(path, lang="ru"):
    """every spoken word with its time (faster-whisper on the voice track)"""
    from faster_whisper import WhisperModel
    m = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    import librosa
    audio, _ = librosa.load(path, sr=16000, mono=True)          # an array, not a file: the system PyAV is too old for it
    segs, _ = m.transcribe(audio, language=lang, word_timestamps=True, vad_filter=False, beam_size=5)
    words = [(_norm(w.word), w.start, w.end) for s in segs for w in (s.words or []) if _norm(w.word)]
    del m
    return words


def align_lines(utts, words):
    """match the screenplay words to the heard words: each line gets its own time, and its phrases are its words
    grouped by pauses. A line the ear missed falls back to the speech energy inside its scene."""
    import difflib
    exp = [(_norm(t), k) for k, u in enumerate(utts) for t in u["text"].split() if _norm(t)]
    sm = difflib.SequenceMatcher(a=[e[0] for e in exp], b=[w[0] for w in words], autojunk=False)
    hit = {}
    for a, b, n in sm.get_matching_blocks():
        for j in range(n):
            hit.setdefault(exp[a + j][1], []).append(words[b + j])
    for k, u in enumerate(utts):
        got = hit.get(k)
        if got and len(got) >= max(1, len([t for t in u["text"].split() if _norm(t)]) // 3):
            u["start"], u["end"] = got[0][1], got[-1][2]
            ph, cur = [], [got[0][1], got[0][2]]
            for w in got[1:]:
                if w[1] - cur[1] > 0.2:
                    ph.append(tuple(cur)); cur = [w[1], w[2]]
                else:
                    cur[1] = w[2]
            ph.append(tuple(cur))
            u["phrases"] = ph
            u["heard"] = True
    return utts


TRANSLATE = """You translate the spoken lines of a short family cartoon for DUBBING into LANG. The picture can't change:
the new words must be spoken exactly while the characters' mouths move. Every line comes with its "phrases" — the bits of speech
between pauses, each with its length in seconds and a syllable budget (about how many syllables fit). Translate each line and
split your translation into exactly that many parts, one per phrase, each part close to its syllable budget (±1); a part may be
a single word or exclamation. Keep the meaning, jokes and warmth; natural spoken LANG. Names stay as they are.
Return ONLY JSON: {"lines": [["part 1", "part 2"], ["part 1"], ...]} — same order and count of lines, same count of parts per line."""


def syllables_ru(t):
    return max(1, sum(1 for ch in t.lower() if ch in "аеёиоуыэюяaeiouy"))


def translate(utts, lang):
    items = [{"who": u["who"], "text": u["text"], "syllables": syllables_ru(u["text"]),
              "phrases": [{"seconds": round(b - a, 2), "syllables": max(1, round(syllables_ru(u["text"]) * (b - a) / sum(y - x for x, y in u["phrases"])))}
                          for a, b in u["phrases"]]} for u in utts]
    d = llm.ask_json(TRANSLATE.replace("LANG", LANGS.get(lang, lang)), json.dumps(items, ensure_ascii=False), max_tokens=3000)
    lines = d.get("lines") or []
    if len(lines) != len(utts):
        raise RuntimeError(f"translation came back with {len(lines)} lines for {len(utts)}")
    out = []
    for u, parts in zip(utts, lines):
        parts = [str(p).strip() for p in (parts if isinstance(parts, list) else [parts]) if str(p).strip()]
        if len(parts) != len(u["phrases"]):          # the model merged or split: fall back to one phrase over the whole line
            u["phrases"] = [(u["start"], u["end"])]
            parts = [" ".join(parts)]
        out.append(parts)
    return out


def trim(w, sr):
    import librosa
    t, _ = librosa.effects.trim(w, top_db=32, frame_length=512, hop_length=128)
    return t if len(t) > sr * 0.1 else w


def stretch(wav, sr, target):
    """exactly target seconds long (tempo 0.7x–1.45x; beyond that it is padded or cut softly)"""
    dur = len(wav) / sr
    t = min(max(dur / target, 0.7), 1.45)
    if abs(t - 1) > 0.02:
        with tempfile.TemporaryDirectory() as td:
            a, b = os.path.join(td, "a.wav"), os.path.join(td, "b.wav")
            sf.write(a, wav, sr)
            sh("ffmpeg", "-y", "-i", a, "-filter:a", f"atempo={t:.4f}", b)
            wav, _ = sf.read(b)
    n = int(target * sr)
    if len(wav) > n:
        wav = wav[:n].copy()
        f = min(len(wav), int(0.04 * sr))
        wav[-f:] *= np.linspace(1, 0, f)
    return wav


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
    windows, t0 = [], 0.0
    for dur in durs:
        windows.append((t0, t0 + dur * scale)); t0 += dur * scale
    log("listen to the voices")
    align_lines(utts, whisper_words(os.path.join(sep, "vocals.wav")))
    for i, (a, b) in enumerate(windows):                 # whatever the ear missed: speech energy inside its scene
        miss = [u for u in utts if u["panel"] == i and not u.get("heard")]
        if not miss:
            continue
        regs = [(a + x, a + y) for x, y in speech_regions(vox[int(a * SR):int(b * SR)], None)]
        regs = [r for r in regs if not any(u.get("heard") and u["start"] - 0.1 <= r[0] <= u["end"] + 0.1 for u in utts)]
        if len(regs) < len(miss):
            raise RuntimeError(f"scene {i + 1}: could not find where «{miss[-1]['text']}» is said")
        for u, r in zip(miss, regs):
            u["start"], u["end"] = r
            u["phrases"] = [r]
    log("found the lines: " + ", ".join(f"{u['who']} {u['start']:.2f}-{u['end']:.2f} ({len(u['phrases'])})" for u in utts))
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
    for u, parts in zip(utts, new):
        u["new"] = parts
    log("voice the lines")
    import torch
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    tts = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    track = np.zeros(len(vox), dtype=np.float32)
    import librosa
    for u in utts:
        for (a, b), part in zip(u["phrases"], u["new"]):
            w = tts.generate(part, language_id=lang, audio_prompt_path=refs[u["who"]], exaggeration=0.6, cfg_weight=0.5)
            w = w.squeeze().cpu().numpy() if hasattr(w, "cpu") else np.asarray(w).squeeze()
            w = trim(librosa.resample(w, orig_sr=tts.sr, target_sr=SR), SR)
            w = stretch(w, SR, b - a)                # the sound lasts exactly as long as the mouth moves
            seg = vox[int(a * SR):int(b * SR)]
            gain = (np.sqrt((seg ** 2).mean()) + 1e-6) / (np.sqrt((w ** 2).mean()) + 1e-6)
            w = np.clip(w * min(gain, 4.0), -1, 1)
            i = int(a * SR)
            k = min(len(w), len(track) - i)
            track[i:i + k] += w[:k].astype(np.float32)
        log(f"  {u['who']}: {' | '.join(u['new'])}")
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
