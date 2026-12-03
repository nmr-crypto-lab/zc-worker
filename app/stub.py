"""UI stand without a GPU (ZC_STUB=1): everything is real (pages, Pip and the story writer through Claude, the database,
projects, comics, albums) except the models. Each generation is replaced by a placeholder made on the CPU in a few
seconds: a picture card that shows what was asked, or a short video of that card (with a silent sound track).
The age check always passes here, because nothing real is generated.

Only for working on the interface. Never set ZC_STUB on a pod that serves people.
"""
import os, random, shutil, subprocess, textwrap, time

ON = os.environ.get("ZC_STUB") == "1"
VIDEO = {"wan22_i2v", "h3_fl2va", "h3_ref2va", "gif"}
SECS_IMAGE, SECS_VIDEO = float(os.environ.get("ZC_STUB_IMG_SECS", "3")), float(os.environ.get("ZC_STUB_VID_SECS", "7"))
PALETTE = [((255, 214, 165), (255, 140, 105)), ((186, 230, 253), (129, 140, 248)), ((187, 247, 208), (45, 212, 191)),
           ((254, 205, 211), (244, 114, 182)), ((253, 230, 138), (251, 146, 60)), ((221, 214, 254), (167, 139, 250))]


def _font(size):
    from PIL import ImageFont
    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def _src_image(inp):
    import zc_paths as P
    for it in inp.get("images") or []:
        p = os.path.realpath(os.path.join(P.ROOT, "output", it.get("path", "")))
        if it.get("path") and os.path.isfile(p):
            return p
    return None


def card(inp, path, w=None, h=None):
    """a placeholder picture: soft gradient, the input picture (if any) inside, what was asked in words"""
    from PIL import Image, ImageDraw
    src = _src_image(inp)
    if inp.get("keep_size") and src:
        with Image.open(src) as im:
            w, h = im.size
    w, h = int(w or inp.get("width") or 1024), int(h or inp.get("height") or 1024)
    a, b = random.choice(PALETTE)
    im = Image.new("RGB", (w, h), a)
    dr = ImageDraw.Draw(im)
    for y in range(h):
        t = y / max(1, h - 1)
        dr.line([(0, y), (w, y)], fill=tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3)))
    top = int(h * 0.06)
    if src:
        with Image.open(src) as s:
            s = s.convert("RGB")
            s.thumbnail((int(w * 0.86), int(h * 0.55)))
            x = (w - s.width) // 2
            im.paste(s, (x, top))
            top += s.height + int(h * 0.03)
    fs = max(16, w // 26)
    big = _font(int(fs * 1.4))
    dr.text((w // 2, top), "STUB · " + inp["family"], font=big, fill=(30, 30, 40), anchor="ma")
    top += int(fs * 2.2)
    txt = (inp.get("prompt") or inp.get("text") or "").strip()
    lines = textwrap.wrap(txt, width=max(20, int(w / (fs * 0.62))))
    f = _font(fs)
    for ln in lines[: max(1, (h - top - fs) // int(fs * 1.3))]:
        dr.text((int(w * 0.06), top), ln, font=f, fill=(30, 30, 40))
        top += int(fs * 1.3)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path)
    return path


def video(inp, path):
    """a few seconds of the card (or the start picture) with a slow zoom and a silent sound track"""
    secs = float(inp.get("seconds") or 5)
    src = _src_image(inp)
    still = path[:-4] + "_still.png"
    if src and inp["family"] in ("wan22_i2v", "h3_fl2va"):
        shutil.copy(src, still)                  # image-to-video: the first frame is the given picture
    else:
        card(inp, still)
    from PIL import Image
    with Image.open(still) as im:
        w, h = im.size
    w, h = w - w % 2, h - h % 2
    fr = int(secs * 24)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", still, "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo",
                    "-filter_complex", f"[0:v]scale={w * 2}:{h * 2},zoompan=z='min(zoom+0.0012,1.15)':d={fr}:s={w}x{h}:fps=24,format=yuv420p[v]",
                    "-map", "[v]", "-map", "1:a", "-t", f"{secs}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
                    "-c:a", "aac", "-shortest", path], check=True)
    os.remove(still)
    return path


def generate(H, inp, job_id, progress=None, cancel=None):
    import zc_paths as P
    fam = inp["family"]
    v = H.prompt_violation(inp.get("prompt"), fam in H.SFW_FAMILIES and not inp.get("_adult"))
    if v:
        raise ValueError("prompt refused: content involving minors is not allowed")
    is_vid = fam in VIDEO
    total = SECS_VIDEO if is_vid else SECS_IMAGE
    t0 = time.time()
    while time.time() - t0 < total:
        if cancel and cancel():
            raise RuntimeError("cancelled")
        if progress:
            fr = (time.time() - t0) / total
            progress({"stage": "generating", "frac": round(fr, 2), "detail": "stub", "eta": round(total * (1 - fr))})
        time.sleep(0.5)
    sub = "adult/" if inp.get("_adult") else ""
    path = f"{P.OUTPUT}/{sub}{'video' if is_vid else 'image'}/{job_id}_00001_.{'mp4' if is_vid else 'png'}"
    (video if is_vid else card)(inp, path)
    return {"outputs": [H.publish(path, job_id)], "removed": 0, "gate": [{"ok": True, "stub": True}],
            "secs": round(time.time() - t0, 1), "seed": random.randint(1, 2 ** 31)}


class Gate:
    def check(self, path):
        return {"ok": True, "faces": 1, "min_age": 30, "p_young_max": 0.0, "tag_max": 0.0, "tag_hits": {},
                "rating": {"general": 1.0, "sensitive": 0.0, "questionable": 0.0, "explicit": 0.0}, "note": "stub"}


def install():
    """swap the model parts for placeholders; everything else stays real"""
    import handler as H, registry as R, zc_client as zc
    real_mains = R.mains
    R.mains = lambda fam, *a, **k: real_mains(fam, *a, **k) or [{"key": "stub", "label": "stub", "default": True, "defaults": {}}]
    H.generate = lambda inp, job_id, progress=None, cancel=None: generate(H, inp, job_id, progress, cancel)
    g = Gate()
    zc.gate = lambda: g
    print("[zc] STUB mode: no models, placeholders instead of generations", flush=True)
