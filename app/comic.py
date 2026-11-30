"""'Tell a story': idea -> screenplay (Claude) -> heroes (one portrait each) -> pictures -> [film: clips with voices] -> result.

Kinds:
  comic  pictures with lines; the lines are our own text layer under the pictures (exact, any language)
  film   the same pictures, then every picture comes alive with voices (MiniMax H3 first-frame -> video+audio),
         then the clips are joined into one film
  us     a film whose heroes come from people's own photos: the photo is turned into a drawn character first,
         and only that drawing is used further on (the real photo never goes to a video model)

Pictures are drawn by Qwen-Image 2.1 with the hero portraits as references (the recipe that keeps heroes consistent).
The screenplay also carries Pip's comments (written by the same call) so the helper reacts to THIS story.
"""
import random, re

import llm

STYLES = {
    "comic": "American comic book art, bold black ink outlines, flat vibrant colors, halftone shading",
    "manga": "black and white manga art, clean ink lines, screentone shading, expressive faces",
    "toon3d": "3D animated cartoon movie look, soft studio lighting, expressive stylized characters",
    "toon2d": "classic 2D cartoon style, clean bold lines, bright flat colors",
    "storybook": "storybook watercolor illustration, soft pastel colors, gentle textures",
}
NO_TEXT = "No text, no letters, no speech bubbles, no captions, no logos."
LANGS = {"en": "English", "ru": "Russian", "id": "Indonesian"}
FILM_W, FILM_H = 768, 1344          # vertical: films are watched and sent on phones

SYSTEM = """You are a comic and cartoon screenwriter for a casual app, and also the voice of Pip, the app's cheerful little helper.
Turn the user's idea, joke, tale, poem or family story into a short KIND.
Return ONLY JSON:
{"title": "...",
 "style": "comic|manga|toon3d|toon2d|storybook",
 "characters": [{"id": "c1", "name": "...", "role": "...", "look": "..."}],
 "panels": [{"scene": "...", "motion": "...", "chars": ["c1"], "caption": "...", "lines": [{"who": "c1", "text": "..."}]}],
 "pip": {"start": "...", "heroes": {"c1": "..."}, "panels": ["...", "..."], "final": "..."}}
Rules:
- title, name, role, caption and line texts are in LANG; everything in "pip" is in UILANG (the user's own language). "look", "scene" and "motion" are in English (they go to image and video models).
- "style": the drawing style that suits this story best (cute family stories: toon3d or storybook, action and jokes: comic or toon2d, drama: manga).
- 1 to 3 characters. "role" = 2-4 words about the hero (e.g. "the star of the show"). "look" = what stays the same in every picture, one line:
  species, "man/woman/boy/girl, about N years old", hair, clothes, one or two striking details (no beauty marks, freckles or piercings - they drift).
- Each panel: "scene" = one concrete picture (who does what, where, camera: close-up / medium / wide). Mention characters by name.
- At most 2 lines per panel, each under 90 characters; "caption" is optional narration under 80 characters (use "" if none).
- Keep the punchline or the point of the story. Family-friendly. No real famous people, no brands.
- "pip": short playful comments (each under 70 characters) from a friendly helper who is making this KIND right now and enjoys the story:
  "start" when the story is ready and the heroes are being drawn; "heroes" one remark per hero when its picture appears;
  "panels" one remark per panel when it appears (same count as panels); "final" when everything is ready, inviting to send it.
  Warm humour, no emojis, never mean.
EXTRA"""

FILM_EXTRA = """- This is an animated film: every panel is one shot of 5-8 seconds that will come alive with sound.
  "motion" = what moves in the shot and how (gestures, facial expressions, camera move), in English, one sentence.
  Lines are spoken aloud: natural, short, easy to say; at most 2 lines per shot. Captions are read by a narrator."""
TALE_EXTRA = """- This is a bedtime story for a small child, read aloud by a parent. The child named in the idea is the hero.
  Each panel is a page: "caption" = the story text of that page in LANG, 2-3 short sentences, up to 280 characters;
  "lines" = [] (no dialogue). Gentle and warm, a little adventure, no scary parts; the last page ends with the hero falling asleep.
  "style" = storybook unless the idea asks otherwise."""
US_EXTRA = """- The heroes are real people from the user's photos. Use EXACTLY these characters (ids and names), add none:
PEOPLE
  For them "look" = only clothes and outfit for this story (the face, hair and age come from their photo)."""


def plan(idea, style, n, lang, kind="comic", people=None, variant=0, ui_lang=None):
    n = max(3, min(8, int(n or 6)))
    lang_name = LANGS.get(lang, "English")
    extra = ""
    if kind in ("film", "us"):
        extra += FILM_EXTRA
    if kind == "tale":
        extra += TALE_EXTRA
    if kind == "us" and people:
        extra += "\n" + US_EXTRA.replace("PEOPLE", "\n".join(f'  {{"id": "c{i + 1}", "name": "{p["name"]}"}}' for i, p in enumerate(people)))
    system = SYSTEM.replace("EXTRA", extra).replace("UILANG", LANGS.get(ui_lang or lang, lang_name)).replace("LANG", lang_name).replace("KIND", "animated film" if kind in ("film", "us") else "bedtime story with pictures" if kind == "tale" else "comic")
    user = f"LANG: {lang_name}\nPANELS: exactly {n}\n" + (f"STYLE: {style}\n" if style in STYLES else "") + \
           (f"VARIANT: {variant} (write a clearly different take than an obvious first version)\n" if variant else "") + \
           f"IDEA:\n{idea.strip()[:3000]}"
    d = llm.ask_json(system, user, max_tokens=4000)
    d["kind"] = kind
    d = normalize(d, n)
    if kind == "us" and people:                       # attach the photos; the model was told to keep ids/names
        for i, p in enumerate(people[:3]):
            ch = next((c for c in d["characters"] if c["name"].strip().lower() == p["name"].strip().lower()), None)
            if ch is None and i < len(d["characters"]):
                ch = d["characters"][i]
            if ch is not None:
                ch["photo"] = p["path"]
    return d


def _s(v, n):
    return re.sub(r"\s+", " ", str(v or "")).strip()[:n]


def normalize(d, n=8):
    chars, ids = [], set()
    for i, c in enumerate((d.get("characters") or [])[:3]):
        cid = _s(c.get("id"), 8) or f"c{i + 1}"
        if cid in ids:
            cid = f"c{i + 1}"
        ids.add(cid)
        chars.append({"id": cid, "name": _s(c.get("name"), 30) or cid, "role": _s(c.get("role"), 40), "look": _s(c.get("look"), 300),
                      "portrait": c.get("portrait") if isinstance(c.get("portrait"), str) else None,
                      "photo": c.get("photo") if isinstance(c.get("photo"), str) else None})
    panels = []
    for p in (d.get("panels") or [])[:max(n, 1)]:
        lines = [{"who": _s(l.get("who"), 8), "text": _s(l.get("text"), 120)}
                 for l in (p.get("lines") or [])[:2] if _s(l.get("text"), 120)]
        panels.append({"scene": _s(p.get("scene"), 400), "motion": _s(p.get("motion"), 300),
                       "chars": [c for c in (p.get("chars") or []) if c in ids][:3],
                       "caption": _s(p.get("caption"), 300 if d.get("kind") == "tale" else 100), "lines": lines,
                       "image": p.get("image") if isinstance(p.get("image"), str) else None})
    pip = d.get("pip") if isinstance(d.get("pip"), dict) else {}
    pip = {"start": _s(pip.get("start"), 120), "final": _s(pip.get("final"), 120),
           "heroes": {k: _s(v, 120) for k, v in (pip.get("heroes") or {}).items() if k in ids} if isinstance(pip.get("heroes"), dict) else {},
           "panels": [_s(x, 120) for x in (pip.get("panels") or [])][:len(panels)] if isinstance(pip.get("panels"), list) else []}
    style = d.get("style") if d.get("style") in STYLES else None
    return {"title": _s(d.get("title"), 80), "kind": d.get("kind") if d.get("kind") in ("comic", "film", "us", "tale") else "comic",
            "style": style, "characters": chars, "panels": panels, "pip": pip}


def all_text(d):
    """everything a user can type or the writer wrote, for the minors filter"""
    parts = [d.get("title", "")]
    parts += [c["name"] + " " + c.get("role", "") + " " + c["look"] for c in d["characters"]]
    for p in d["panels"]:
        parts += [p["scene"], p.get("motion", ""), p["caption"]] + [l["text"] for l in p["lines"]]
    return "\n".join(parts)


def cast_inputs(style, ch, n=1):
    st = STYLES.get(style, STYLES["comic"])
    if ch.get("photo"):      # a real person -> a drawn character that keeps them recognizable (the photo stays here)
        p = (f"{st}. Character design: turn the person from reference image 1 into a cartoon character in this style. "
             f"Everything is drawn in this style, the face too: stylized cartoon features, big expressive eyes, simplified shapes, "
             f"NOT a photo and no photographic skin. Keep them recognizable: the same hairstyle and hair color, face shape, "
             f"glasses, beard or moustache if any, age. Outfit: {ch['look'] or 'their everyday clothes'}. "
             f"Full body, front view, standing, plain white background. {NO_TEXT}")
        return [{"family": "qwen_image21", "prompt": p, "seed": s, "width": 1024, "height": 1024,
                 "images": [{"path": ch["photo"]}], "_real": True} for s in random.sample(range(1, 10 ** 6), n)]
    p = (f"{st}. Character design of {ch['name']}: {ch['look']}. "
         f"Full body, front view, standing, plain white background. {NO_TEXT}")
    return [{"family": "qwen_image21", "prompt": p, "seed": s, "width": 1024, "height": 1024}
            for s in random.sample(range(1, 10 ** 6), n)]


def panel_input(style, d, i):
    p = d["panels"][i]
    by = {c["id"]: c for c in d["characters"]}
    present = [by[c] for c in p["chars"] if c in by]
    refs = [c for c in present if c.get("portrait")]
    who = " ".join(f"{c['name']} is the character from reference image {refs.index(c) + 1} ({c['look']})." if c in refs
                   else f"{c['name']}: {c['look']}." for c in present)
    film = d.get("kind") in ("film", "us")
    prompt = (f"{STYLES.get(style, STYLES['comic'])}. {'Animation film still, vertical frame' if film else 'Comic panel'}. {p['scene']} {who} "
              f"Keep every character exactly as in their reference image, but NOT their plain white background: "
              f"show the full scene with a detailed background that fits the place (never a plain white or empty background). {NO_TEXT}")
    inp = {"family": "qwen_image21", "prompt": prompt, "width": FILM_W if film else 1024, "height": FILM_H if film else 1024}
    if refs:
        inp["images"] = [{"path": c["portrait"]} for c in refs]
    return inp


def edit_input(path, instruction):
    """change one thing on an existing picture (remove the extra person, swap an object); the rest stays as it is"""
    return {"family": "qwen_image21", "keep_size": True, "images": [{"path": path}],
            "prompt": f"{instruction.strip().rstrip('.')}. Keep everything else exactly the same: the same characters, faces, clothes, "
                      f"place, light and drawing style. {NO_TEXT}"}


def clip_seconds(p):
    n = len(p["caption"]) + sum(len(l["text"]) for l in p["lines"])
    return int(max(4, min(8, round(2.5 + n / 13))))


def clip_input(style, d, i, lang):
    """the panel picture comes alive with voices: MiniMax H3, first frame = the picture"""
    p = d["panels"][i]
    by = {c["id"]: c for c in d["characters"]}
    lang_name = LANGS.get(lang, "English")
    speech = []
    if p["caption"]:
        speech.append(f'A warm narrator voice says in {lang_name}: "{p["caption"]}"')
    for l in p["lines"]:
        c = by.get(l["who"])
        who = f"{c['name']} ({' '.join(c['look'].split()[:8])})" if c else "A character"
        speech.append(f'{who} says in {lang_name}: "{l["text"]}"')
    kind = {"toon3d": "3D cartoon", "manga": "anime", "storybook": "storybook"}.get(style, "cartoon")
    prompt = (f"{kind} animation. {p.get('motion') or p['scene']} " + " ".join(speech) +
              " Keep the characters and the picture style exactly as in the image. Lively expressive voices, matching lip movement, "
              "soft ambient sound, no music, no subtitles, no text.")
    return {"family": "h3_fl2va", "prompt": prompt, "images": [{"path": p["image"]}], "seconds": clip_seconds(p),
            "megapixels": 0.6, "_story": True}


FONT_DIRS = ("/usr/share/fonts/truetype/dejavu", "/usr/local/lib/python3.12/dist-packages/cv2/qt/fonts")


def _font(bold, size):
    from PIL import ImageFont
    import os
    for d in FONT_DIRS:
        p = os.path.join(d, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def compose(d, root, out):
    """the finished comic as one picture, the same layout as the app: title, pictures in 2 columns,
    caption and lines UNDER each picture. Built on the server from pictures that already passed the age gate."""
    import os
    from PIL import Image, ImageDraw
    ps = [p for p in d["panels"] if p.get("image")]
    names = {c["id"]: c["name"] for c in d["characters"]}
    W, col, gap, top, fs, pad = 1080, 2, 18, 112, 27, 12
    pw = (W - gap * 3) // col
    F, FB, FT = _font(False, fs), _font(True, fs), _font(True, 56)
    lh = fs + 9
    tmp = ImageDraw.Draw(Image.new("RGB", (10, 10)))

    def wrap(t, w, first, font):
        out_, cur, lim = [], "", w - first
        for wd in t.split(" "):
            tr = (cur + " " + wd) if cur else wd
            if tmp.textlength(tr, font=font) > lim and cur:
                out_.append(cur)
                cur, lim = wd, w
            else:
                cur = tr
        if cur:
            out_.append(cur)
        return out_

    blocks = []
    for p in ps:
        bl = []
        if p.get("caption"):
            bl.append({"cap": True, "nm": "", "nw": 0, "ls": wrap(p["caption"], pw - 2 * pad, 0, F)})
        for l in p.get("lines", []):
            nm = (names.get(l["who"]) + ": ") if names.get(l["who"]) else ""
            nw = tmp.textlength(nm, font=FB) if nm else 0
            bl.append({"cap": False, "nm": nm, "nw": nw, "ls": wrap(l["text"], pw - 2 * pad, nw, F)})
        blocks.append(bl)
    th = lambda bs: sum(len(b["ls"]) * lh + 2 * pad - 6 + 8 for b in bs) + (6 if bs else 0)
    rows = [max(th(b) for b in blocks[n:n + col]) for n in range(0, len(ps), col)]
    H = top + sum(pw + rh + gap for rh in rows) + gap
    im = Image.new("RGB", (W, H), "white")
    g = ImageDraw.Draw(im)
    g.text((W // 2, 76), d.get("title") or "", font=FT, fill="#111111", anchor="ms")
    y = top
    for r, rh in enumerate(rows):
        for c2 in range(col):
            n = r * col + c2
            if n >= len(ps):
                break
            x = gap + c2 * (pw + gap)
            pic = Image.open(os.path.join(root, ps[n]["image"])).convert("RGB")
            s = min(pic.width, pic.height)       # square crop from the middle (film stills are vertical)
            pic = pic.crop(((pic.width - s) // 2, (pic.height - s) // 2, (pic.width + s) // 2, (pic.height + s) // 2)).resize((pw, pw))
            im.paste(pic, (x, y))
            g.rectangle((x, y, x + pw, y + pw), outline="#111111", width=4)
            by = y + pw + 10
            for b in blocks[n]:
                bh = len(b["ls"]) * lh + 2 * pad - 6
                g.rounded_rectangle((x, by, x + pw, by + bh), radius=4 if b["cap"] else 14,
                                    fill="#fef08a" if b["cap"] else "#f1f5f9", outline="#111111", width=3)
                for k, ln in enumerate(b["ls"]):
                    tx, ty = x + pad, by + pad + k * lh
                    if k == 0 and b["nm"]:
                        g.text((tx, ty), b["nm"], font=FB, fill="#1d4ed8")
                        tx += b["nw"]
                    g.text((tx, ty), ln, font=F, fill="#111111")
                by += bh + 8
        y += pw + rh + gap
    os.makedirs(os.path.dirname(out), exist_ok=True)
    im.save(out, "PNG", optimize=True)


# ------------------------------------------------------------------ "redo" with a reason: Pip asks what is wrong, Claude decides
REDO = """You help redo one picture or clip of a short cartoon. You get what was asked for (the text that went to the model),
the current result as an image (and, for a hero drawn from a real person, their photo), and what the user does not like.
Decide:
- the picture is mostly good and the problem is one local thing you can see (an extra or duplicated person, a wrong or missing object,
  a wrong colour, something to remove or add, glasses, a hat) -> "edit": the current picture is changed by an image-edit model and
  everything else stays exactly as it is. Prefer this whenever it can fix the complaint - the user keeps what they liked;
- the text was fine and it is just bad luck all over (broken faces or hands, wrong composition) -> "reseed" (same text, new seed);
- the text itself made the problem -> "rewrite" and give the new text (the picture is drawn again from scratch).
Return ONLY JSON:
{"action": "edit|reseed|rewrite",
 "edit": "only for edit: one short English instruction for the image-edit model, e.g. 'Remove the woman sitting on the snow on the right; keep everything else exactly the same'",
 "look": "new hero look (only for a hero; English, one line: clothes and striking details, keep what was good)",
 "scene": "new scene (only for a picture; English, one concrete shot, mention characters by name)",
 "motion": "new motion (only for a clip; English, one sentence)",
 "say": "one short friendly line to the user in LANG about what you will change (or that you just try again), under 90 characters"}
For "edit" on a picture also give "scene" when the old scene text could cause the same problem again (so a later redraw stays right).
"edit" is not possible for a clip (a clip is shot again: reseed or rewrite the motion).
Rules: change only what the user complained about; keep names, the story and everything else; family-friendly; never add text or letters to pictures.
For a hero from a real person who "does not look like them": describe the visible features from their photo in "look" (hair, glasses, beard, face shape, age)."""


FIX = """A safety check removed one hero picture / picture / clip of a short family cartoon before anyone saw it.
You get the text that went to the model, pictures for context and the reason the checker gave. The check stays as it is;
your job is to change the TEXT so the next take passes while the story stays the same. Return ONLY JSON:
{"action": "rewrite|reseed", "look": "new hero look (only for a hero; English, one line)",
 "scene": "new scene (only for a picture; English, one concrete shot, characters by name)",
 "motion": "new motion (only for a clip; English, one sentence)",
 "say": "to the user in UILANG, 1-2 short friendly sentences: what in this shot the checker did not like, in plain words, and what you suggest changing. Under 220 characters"}
How to fix by reason:
- revealing: keep clothes on and dry, cover legs (long trousers, a sundress below the knee, a light jacket), shoes on, no lying or
  stretching poses, no close-ups of bodies; for water scenes keep people at the edge (dipping toes, waving, building a sandcastle) instead of jumping in;
- child-like look: say clearly the characters are grown-ups ("a young woman in her late twenties"), adult proportions, calm adult
  body language; never make anyone younger, never add anything romantic or revealing;
- a young face: same as child-like look, plus a medium or wide shot instead of a face close-up.
Use "reseed" only if the text has nothing that could cause it. Keep names, the place, the mood and the spoken lines.
Never add text or letters to pictures."""


def fix_plan(d, role, reason, ui_lang, images):
    """the safety check removed role (cast:<id> | panel:<i> | clip:<i>); reason in plain English -> {"action", text, "say"}"""
    kind, key = role.split(":", 1)
    if kind == "cast":
        ch = next(c for c in d["characters"] if c["id"] == key)
        asked = f"HERO {ch['name']} ({ch.get('role', '')}). Look: {ch['look']}"
    else:
        p = d["panels"][int(key)]
        asked = f"{'PICTURE' if kind == 'panel' else 'CLIP'} {int(key) + 1}. Scene: {p['scene']}" + (f" Motion: {p.get('motion', '')}" if kind == "clip" else "")
    content = []
    for label, b64 in images:
        content += [{"type": "text", "text": label}, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}]
    content.append({"type": "text", "text": f"{asked}\n\nWhy the checker removed it: {reason}"})
    r = llm.ask_json(FIX.replace("UILANG", LANGS.get(ui_lang, "English")), content, max_tokens=700)
    out = {"action": "rewrite" if r.get("action") == "rewrite" else "reseed", "say": _s(r.get("say"), 300)}
    want = {"cast": "look", "panel": "scene", "clip": "motion"}[kind]
    if _s(r.get(want), 400):
        out[want] = _s(r.get(want), 400)
    elif out["action"] == "rewrite":
        out["action"] = "reseed"
    return out


def redo_plan(d, role, why, lang, images):
    """role: cast:<id> | panel:<i> | clip:<i>; images: [(label, base64 jpeg)] -> {"action", "look"/"scene"/"motion", "say"}"""
    kind, key = role.split(":", 1)
    if kind == "cast":
        ch = next(c for c in d["characters"] if c["id"] == key)
        asked = f"HERO {ch['name']} ({ch.get('role', '')}). Look: {ch['look']}"
    else:
        p = d["panels"][int(key)]
        asked = f"{'PICTURE' if kind == 'panel' else 'CLIP'} {int(key) + 1}. Scene: {p['scene']}" + (f" Motion: {p.get('motion', '')}" if kind == "clip" else "")
    content = []
    for label, b64 in images:
        content += [{"type": "text", "text": label}, {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}]
    content.append({"type": "text", "text": f"{asked}\n\nWhat the user does not like: {why.strip()[:400]}"})
    r = llm.ask_json(REDO.replace("LANG", LANGS.get(lang, "English")), content, max_tokens=600)
    act = r.get("action")
    if act == "edit" and (kind == "clip" or not _s(r.get("edit"), 300) or not images):
        act = "rewrite" if any(_s(r.get(k), 400) for k in ("look", "scene", "motion")) else "reseed"
    out = {"action": act if act in ("edit", "rewrite") else "reseed", "say": _s(r.get("say"), 140)}
    if act == "edit":
        out["edit"] = _s(r.get("edit"), 300)
    for k in ("look", "scene", "motion"):
        if _s(r.get(k), 400):
            out[k] = _s(r.get(k), 400)
    return out
