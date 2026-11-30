"""Subtitles for a finished cartoon, in any language, burned into a copy of the film (the original stays as it is).

The lines and who says them come from the screenplay; when they are said comes from listening to the film
(faster-whisper word times matched to the screenplay words). Claude translates when the language differs.

    python subs.py <comic_id> <lang>
"""
import ctypes, glob, json, os, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import store as ST
import llm
import zc_paths as P

LANGS = {"en": "English", "ru": "Russian", "id": "Indonesian", "de": "German", "es": "Spanish", "fr": "French", "it": "Italian", "pt": "Portuguese"}
FONT_DIR = "/usr/share/fonts/truetype/dejavu"


def _cuda_libs():
    """faster-whisper (ctranslate2) needs cuBLAS/cuDNN 12: they come with torch's nvidia packages, load them by hand"""
    for pat in ("nvidia/cublas/lib/libcublas.so.12", "nvidia/cublas/lib/libcublasLt.so.12", "nvidia/cudnn/lib/libcudnn.so.9"):
        for f in glob.glob(f"/usr/local/lib/python3*/dist-packages/{pat}") + glob.glob(f"{sys.prefix}/lib/python3*/site-packages/{pat}"):
            try:
                ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
                break
            except OSError:
                pass


def _norm(w):
    return "".join(ch for ch in w.lower().replace("ё", "е") if ch.isalnum())


def lines_of(d):
    out = []
    for i, p in enumerate(d["panels"]):
        if p.get("caption"):
            out.append({"panel": i, "who": "narrator", "text": p["caption"]})
        for l in p.get("lines") or []:
            out.append({"panel": i, "who": l["who"], "text": l["text"]})
    return out


def heard_words(media, lang):
    import numpy as np
    _cuda_libs()
    from faster_whisper import WhisperModel
    with tempfile.TemporaryDirectory() as td:
        raw = os.path.join(td, "a.f32")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", media, "-ac", "1", "-ar", "16000", "-f", "f32le", raw], check=True)
        audio = np.fromfile(raw, dtype=np.float32)
    m = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    segs, _ = m.transcribe(audio, language=lang, word_timestamps=True, beam_size=5)
    words = [(_norm(w.word), w.start, w.end) for s in segs for w in (s.words or []) if _norm(w.word)]
    del m
    return words


def timing(lines, words, windows):
    """each line: start/end from the heard words that match its own words; lines the ear missed share the free time of their scene"""
    import difflib
    exp = [(_norm(t), k) for k, u in enumerate(lines) for t in u["text"].split() if _norm(t)]
    sm = difflib.SequenceMatcher(a=[e[0] for e in exp], b=[w[0] for w in words], autojunk=False)
    hit = {}
    for a, b, n in sm.get_matching_blocks():
        for j in range(n):
            hit.setdefault(exp[a + j][1], []).append(words[b + j])
    for k, u in enumerate(lines):
        got = hit.get(k)
        if got:
            u["start"], u["end"] = got[0][1], got[-1][2]
    for i, (a, b) in enumerate(windows):
        scene = [u for u in lines if u["panel"] == i]
        miss = [u for u in scene if "start" not in u]
        if not miss:
            continue
        step = (b - a) / max(1, len(scene))         # rough: an even share of the scene, in screenplay order
        for n, u in enumerate(scene):
            if "start" not in u:
                u["start"], u["end"] = a + n * step + 0.1, a + (n + 1) * step - 0.1
    for k, u in enumerate(lines):                   # stay a little longer to read, never into the next line
        nxt = lines[k + 1]["start"] if k + 1 < len(lines) else u["end"] + 2
        u["end"] = max(u["end"] + 0.4, u["start"] + 1.2)
        u["end"] = min(u["end"], nxt - 0.05)
    return lines


TRANSLATE = """Translate the lines of a short family cartoon into LANG for subtitles. Keep the meaning, the jokes and the warmth,
natural and short enough to read in the time given. Names stay as they are.
Return ONLY JSON: {"lines": ["...", ...]} in the same order and count."""


def translate(lines, lang):
    items = [{"who": u["who"], "text": u["text"], "seconds": round(u["end"] - u["start"], 1)} for u in lines]
    d = llm.ask_json(TRANSLATE.replace("LANG", LANGS.get(lang, lang)), json.dumps(items, ensure_ascii=False), max_tokens=2500)
    out = d.get("lines") or []
    if len(out) != len(lines):
        raise RuntimeError(f"translation came back with {len(out)} lines for {len(lines)}")
    return [str(x).strip() for x in out]


def _ts(t):
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def ass(lines, w, h):
    fs = round(h * 0.042)
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Line,DejaVu Sans,{fs},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,{max(2, fs // 12)},1,2,{round(w * 0.06)},{round(w * 0.06)},{round(h * 0.07)},1
Style: Narrator,DejaVu Sans,{fs},&H00C8F0FF,&H00FFFFFF,&H00000000,&H64000000,-1,-1,0,0,100,100,0,0,1,{max(2, fs // 12)},1,2,{round(w * 0.06)},{round(w * 0.06)},{round(h * 0.07)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    for u in lines:
        txt = u["sub"].replace("\n", " ").replace("{", "(").replace("}", ")")
        ev.append(f"Dialogue: 0,{_ts(u['start'])},{_ts(u['end'])},{'Narrator' if u['who'] == 'narrator' else 'Line'},,0,0,0,,{txt}")
    return head + "\n".join(ev) + "\n"


def make(cid, lang, log=print):
    c = ST.comic(cid)
    files = ST.comic_files(cid)
    film = (files.get("film") or [None])[0]
    if not film:
        raise RuntimeError("no film yet")
    d = c["data"]
    src_lang = d.get("lang") or "en"
    src = os.path.join(P.OUTPUT, film)
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:format=duration",
                                       "-of", "json", src], capture_output=True, text=True).stdout)
    w, h = probe["streams"][0]["width"], probe["streams"][0]["height"]
    total = float(probe["format"]["duration"])
    durs = []
    for i in range(len(d["panels"])):
        clip = (files.get(f"clip:{i}") or [None])[0]
        durs.append(float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                          os.path.join(P.OUTPUT, clip)], capture_output=True, text=True).stdout or 0) if clip else 0.0)
    scale = total / (sum(durs) or total)
    windows, t0 = [], 0.0
    for dur in durs:
        windows.append((t0, t0 + dur * scale)); t0 += dur * scale
    lines = lines_of(d)
    log("listening for when each line is said")
    timing(lines, heard_words(src, src_lang), windows)
    subs = translate(lines, lang) if lang != src_lang else [u["text"] for u in lines]
    for u, t in zip(lines, subs):
        u["sub"] = t
    key = f"video/film/{cid}_sub_{lang}.mp4"
    with tempfile.TemporaryDirectory() as td:
        f = os.path.join(td, "s.ass")
        open(f, "w", encoding="utf-8").write(ass(lines, w, h))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", f"ass={f}:fontsdir={FONT_DIR}",
                        "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "copy",
                        os.path.join(P.OUTPUT, key)], check=True)
    log("done: " + key)
    return key, lines


if __name__ == "__main__":
    k, ls = make(sys.argv[1], sys.argv[2])
    for u in ls:
        print(f"{u['start']:6.2f}-{u['end']:6.2f} {u['who']:9} {u['sub']}")
