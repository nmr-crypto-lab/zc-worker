"""Greeting GIF: prompt -> still (Qwen-Image 2.1) -> seamless loop (Wan 2.2 first=last frame) -> text overlay
-> .gif + .mp4 for sharing (WhatsApp etc.). Every ComfyUI output passes the age gate inside zc.run();
the final files are built only from gated outputs. Safe-for-work only: the prompt gets no NSFW LoRA."""
import glob, os, re, subprocess, json

import zc_paths as P
import zc_client as zc
import registry as R
import templates as T

FPS = 16
LENGTH = 49            # Wan: 4n+1 frames -> ~3 s at 16 fps; the last frame equals the first and is dropped
SIDE = 512             # loop size (square)
GIF_W, GIF_FPS = 480, 12

FONT_CANDIDATES = [
    f"{P.ROOT}/fonts/*.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/local/lib/python3*/dist-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf",
    "/usr/lib/python3/dist-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf",
]
# emoji / pictographs are not in the fonts -> drop them instead of drawing empty boxes
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]")


def available():
    return bool(R.mains("qwen_image21")) and bool(R.mains("wan22_i2v"))


def font_path():
    for pat in FONT_CANDIDATES:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None


def _wrap(draw, text, font, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=font) <= max_w or not cur:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def text_layer(text, w, h, pos="bottom", out="/tmp/zc_gif_text.png"):
    """transparent PNG with white text + black outline, auto-sized to fit (max 3 lines)"""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    text = _EMOJI.sub("", text or "").strip()
    if not text:
        img.save(out)
        return out
    d = ImageDraw.Draw(img)
    fp = font_path()
    size = int(h / 9)
    while True:
        font = ImageFont.truetype(fp, size) if fp else ImageFont.load_default(size=size)
        lines = _wrap(d, text, font, w * 0.9)
        lh = int(size * 1.15)
        if (len(lines) <= 3 and max(d.textlength(l, font=font) for l in lines) <= w * 0.92
                and lh * len(lines) <= h * 0.4) or size <= 14:
            break
        size -= 2
    stroke = max(2, size // 12)
    total = lh * len(lines)
    y = int(h * 0.05) if pos == "top" else (h - total) // 2 if pos == "middle" else h - total - int(h * 0.06)
    for l in lines:
        x = (w - d.textlength(l, font=font)) / 2
        d.text((x, y), l, font=font, fill=(255, 255, 255, 255), stroke_width=stroke, stroke_fill=(0, 0, 0, 255))
        y += lh
    img.save(out)
    return out


def _probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=width,height,nb_read_frames", "-of", "json", path],
                       capture_output=True, text=True, check=True, timeout=60)
    s = json.loads(r.stdout)["streams"][0]
    return int(s["width"]), int(s["height"]), int(s.get("nb_read_frames") or 0)


def finish(src, text, pos, base):
    """src video -> <base>.mp4 + <base>.gif with the text burned in; drops the duplicated last frame"""
    w, h, n = _probe(src)
    png = text_layer(text, w, h, pos, out=base + ".text.png")
    keep = max(1, n - 1) if n > 1 else 9999
    pre = f"[0:v]trim=end_frame={keep},setpts=PTS-STARTPTS[v];[v][1:v]overlay=0:0"
    mp4, gif = base + ".mp4", base + ".gif"
    # mp4: one loop (~3 s). WhatsApp offers its "GIF" toggle only for videos up to 6 s; sent as GIF it loops forever
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-i", png, "-filter_complex",
                    pre + ",format=yuv420p[o]", "-map", "[o]", "-r", str(FPS),
                    "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-movflags", "+faststart", "-an", mp4],
                   check=True, timeout=300)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-i", png, "-filter_complex",
                    pre + f",fps={GIF_FPS},scale={GIF_W}:-1:flags=lanczos,split[a][b];"
                    "[a]palettegen=max_colors=192:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle[o]",
                    "-map", "[o]", "-loop", "0", gif], check=True, timeout=300)
    try:
        os.remove(png)
    except OSError:
        pass
    return [gif, mp4]


def make(inp, job_id, progress=None, cancel=None):
    """returns (final_paths, info); raises ValueError for user errors"""
    if not available():
        raise ValueError("GIF needs Qwen-Image 2.1 and Wan 2.2 on the volume")
    prompt = (inp.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("write a prompt")
    text = (inp.get("text") or "").strip()[:80]
    pos = inp.get("text_pos") if inp.get("text_pos") in ("top", "middle", "bottom") else "bottom"
    seed = inp.get("seed")
    seed = int(seed) if isinstance(seed, (int, float)) else zc.seed()
    work = f"gif/.work/{job_id}"
    room = "leave empty space at the top for a caption" if pos == "top" else \
        "leave empty space at the bottom for a caption" if pos == "bottom" else ""
    still_prompt = ", ".join(x for x in [prompt, "bright, warm, beautiful greeting card illustration, no text, no letters", room] if x)
    gates, removed, secs = [], 0, 0.0

    def stage(name):
        def cb(st):
            if progress:
                progress({**st, "detail": f"{name} · {st.get('detail') or ''}".strip(" ·")})
        return cb

    wf = T.build("qwen_image21", prompt=still_prompt, negative="text, letters, watermark, logo", seed=seed,
                 width=1024, height=1024, prefix=f"{work}_still")
    kept, info = zc.run(wf, {"job": job_id, "family": "gif", "step": "still", "seed": seed},
                        progress=stage("1/2 picture"), cancel=cancel)
    gates += info["gate"]; removed += info["removed"]; secs += info["secs"]
    if not kept:
        raise ValueError("the picture was removed by the age filter, try another prompt")
    name = zc.upload_image(kept[0])
    motion = (inp.get("motion") or "").strip() or \
        f"{prompt}. Gentle, smooth looping motion, cinemagraph, the camera does not move, soft natural movement"
    if prompt_bad(motion):
        raise ValueError("prompt refused: content involving minors is not allowed")
    # loop=False: the action may end somewhere else (a curtain pulled open); the default is a seamless loop
    loop = inp.get("loop") is not False
    wf2 = T.build("wan22_i2v", image=name, end_image=name if loop else None, mp4=True, prompt=motion, seed=seed, loras={},
                  negative="static, blurry, distorted, low quality, talking, speaking, mouth moving, lip movement, mumbling",
                  width=SIDE, height=SIDE, length=LENGTH, prefix=f"{work}_loop")
    kept2, info2 = zc.run(wf2, {"job": job_id, "family": "gif", "step": "loop", "seed": seed},
                          progress=stage("2/2 animation"), cancel=cancel)
    gates += info2["gate"]; removed += info2["removed"]; secs += info2["secs"]
    if not kept2:
        raise ValueError("the animation was removed by the age filter, try another prompt")
    if progress:
        progress({"stage": "saving", "frac": 1, "detail": "adding the text", "eta": None})
    os.makedirs(f"{P.ROOT}/output/gif", exist_ok=True)
    outs = finish(kept2[0], text, pos, f"{P.ROOT}/output/gif/{job_id}")
    return outs, {"gate": gates, "removed": removed, "secs": round(secs, 1), "seed": seed}


def prompt_bad(text):
    import handler as H
    return H.prompt_violation(text, True)


# ---------------------------------------------------------------------------------------------- story clips
# "Like the ones people forward": a real-looking animal at home behaving like a person, a 2-3 beat story with a
# reaction to the viewer, ~10 s, vertical. Still (photo-real) -> Wan part 1 -> its last frame -> Wan part 2 -> joined.
STORY_W, STORY_H, STORY_LEN = 480, 832, 81          # 9:16-ish, 81 frames = ~5 s per part at 16 fps
PHOTO = ("photorealistic candid smartphone video still, real animal, natural indoor home lighting, "
         "ordinary cozy home, slightly imperfect amateur framing, sharp focus, no text, no letters")


def _last_frame(video, out):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-sseof", "-0.08", "-i", video, "-frames:v", "1", "-update", "1", out],
                   check=True, timeout=60)
    return out


def make_story(inp, job_id, progress=None, cancel=None):
    """inp: prompt (the scene), beats (2 motion prompts), photo (bool), text (optional). returns (paths, info)"""
    if not available():
        raise ValueError("needs Qwen-Image 2.1 and Wan 2.2 on the volume")
    prompt, beats = (inp.get("prompt") or "").strip(), [b.strip() for b in (inp.get("beats") or []) if b and b.strip()][:3]
    if not prompt or not beats:
        raise ValueError("needs a scene and at least one beat")
    for t in [prompt, *beats]:
        if prompt_bad(t):
            raise ValueError("prompt refused")
    seed = inp.get("seed"); seed = int(seed) if isinstance(seed, (int, float)) else zc.seed()
    work, gates, removed, secs = f"gif/.work/{job_id}", [], 0, 0.0
    n = len(beats) + 1

    def stage(i, name):
        def cb(st):
            if progress:
                progress({**st, "detail": f"{i}/{n} {name} · {st.get('detail') or ''}".strip(" ·")})
        return cb
    style = PHOTO if inp.get("photo", True) else "bright, warm, beautiful 3D animated film still, no text, no letters"
    wf = T.build("qwen_image21", prompt=f"{prompt}, {style}", negative="text, letters, watermark, logo, cartoon, illustration, 3d render, cgi" if inp.get("photo", True) else "text, letters, watermark, logo",
                 seed=seed, width=768, height=1344, prefix=f"{work}_still")
    kept, info = zc.run(wf, {"job": job_id, "family": "gif", "step": "still", "seed": seed}, progress=stage(1, "picture"), cancel=cancel)
    gates += info["gate"]; removed += info["removed"]; secs += info["secs"]
    if not kept:
        raise ValueError("the picture was removed by the age filter")
    img, parts = kept[0], []
    for i, beat in enumerate(beats):
        name = zc.upload_image(img)
        wf2 = T.build("wan22_i2v", image=name, mp4=True, seed=seed + i, loras={},
                      prompt=f"{beat}. Only the animal acts, no people and no human hands appear. Realistic natural movement, handheld phone video, the camera barely moves",
                      negative="static, blurry, distorted, low quality, morphing, extra limbs, human hand, person, people, talking, lip sync, speaking words",
                      width=STORY_W, height=STORY_H, length=STORY_LEN, prefix=f"{work}_part{i}")
        k2, info2 = zc.run(wf2, {"job": job_id, "family": "gif", "step": f"part{i}", "seed": seed + i},
                           progress=stage(i + 2, "animation"), cancel=cancel)
        gates += info2["gate"]; removed += info2["removed"]; secs += info2["secs"]
        if not k2:
            raise ValueError("the animation was removed by the age filter")
        parts.append(k2[0])
        img = _last_frame(k2[0], f"{P.ROOT}/output/{work}_end{i}.png")
    os.makedirs(f"{P.ROOT}/output/gif", exist_ok=True)
    lst = f"{P.ROOT}/output/{work}_parts.txt"
    with open(lst, "w") as f:
        for i, pth in enumerate(parts):   # each next part starts on the previous last frame: drop that duplicate
            f.write(f"file '{pth}'\n" + ("" if i == 0 else "inpoint 0.0625\n"))
    joined = f"{P.ROOT}/output/{work}_joined.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-r", str(FPS),
                    "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", joined],
                   check=True, timeout=300)
    base = f"{P.ROOT}/output/gif/{job_id}"
    text = (inp.get("text") or "").strip()[:80]
    if text:
        w, h, _ = _probe(joined)
        png = text_layer(text, w, h, inp.get("text_pos") or "bottom", out=base + ".text.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", joined, "-i", png, "-filter_complex", "[0:v][1:v]overlay=0:0,format=yuv420p",
                        "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-movflags", "+faststart", "-an", base + ".mp4"], check=True, timeout=300)
    else:
        subprocess.run(["cp", joined, base + ".mp4"], check=True)
    return [base + ".mp4"], {"gate": gates, "removed": removed, "secs": round(secs, 1), "seed": seed}
