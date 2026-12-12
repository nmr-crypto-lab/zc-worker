"""ZC prototype UI: one page + small JSON API, served from the pod (port 8000).

Generation goes through handler.generate (registry -> family template -> ComfyUI -> age gate), so the UI and the
serverless worker share exactly the same code path. Jobs run one at a time on the GPU (in-process queue).

Accounts (closed test): people sign in with a personal invitation link /i/<token> made on the admin page; a signed
cookie keeps them signed in. Everyone sees only their own jobs, results and movie projects (store.py, SQLite).
The admin page (/admin) needs the admin password ($ZC_ADMIN_PASSWORD or <volume>/zc/state/admin_password.txt);
signing in with it makes you the owner account, which sees everything.
"""
import asyncio, base64, random, subprocess, glob, hashlib, hmac, json, os, queue, re, secrets, sys, threading, time, traceback, uuid, mimetypes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zc_paths as P

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response

import handler as H
import registry as R
import projects as PJ
import store as ST
import adult as AD
import comic as CM
import llm
import pipchat as PIP
import album as AL
import stub
if stub.ON:
    stub.install()          # UI stand without a GPU: placeholders instead of generations

APP_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.realpath(f"{P.ROOT}/output")
MEDIA = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm", ".mov")
JOBS_LOG = f"{P.LOGS}/ui_jobs.jsonl"


def _password(env="ZC_UI_PASSWORD", name="ui_password.txt"):
    if os.environ.get(env):
        return os.environ[env]
    f = f"{P.STATE}/{name}"
    try:
        return open(f).read().strip()
    except OSError:
        pw = secrets.token_urlsafe(9)
        os.makedirs(P.STATE, exist_ok=True)
        open(f, "w").write(pw)
        return pw


ADMIN_PASSWORD = _password("ZC_ADMIN_PASSWORD", "admin_password.txt")
ADMIN_ONLY = ("/admin", "/api/admin/")     # owner only: testers get the user app and the studio
PUBLIC = ("/i/", "/ui/ex/", "/favicon", "/a/")
SESSION_DAYS = 120


def _secret():
    f = f"{P.STATE}/session_secret.txt"
    try:
        return open(f).read().strip()
    except OSError:
        os.makedirs(P.STATE, exist_ok=True)
        s = secrets.token_urlsafe(32)
        open(f, "w").write(s)
        return s


SECRET = os.environ.get("ZC_SESSION_SECRET") or _secret()


def _sig(uid, exp):
    return hmac.new(SECRET.encode(), f"{uid}.{exp}".encode(), hashlib.sha256).hexdigest()[:32]


def make_session(uid):
    exp = int(time.time()) + SESSION_DAYS * 86400
    return f"{uid}.{exp}.{_sig(uid, exp)}"


def read_session(tok):
    try:
        uid, exp, sig = (tok or "").rsplit(".", 2)
        if int(exp) < time.time() or not hmac.compare_digest(sig, _sig(uid, exp)):
            return None
    except ValueError:
        return None
    u = ST.user(uid)
    return u if u and not u["disabled"] else None


def _set_session(resp, uid):
    resp.set_cookie("zc_s", make_session(uid), max_age=SESSION_DAYS * 86400, httponly=True, secure=True, samesite="lax")


_PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Wishly</title><style>body{margin:0;font-family:system-ui,sans-serif;background:#f3f6fb;color:#172033;display:flex;min-height:100vh;
align-items:center;justify-content:center;padding:24px;box-sizing:border-box}div{max-width:420px;text-align:center}h1{font-size:28px;margin:0 0 12px}
p{font-size:17px;line-height:1.45;color:#4a5568;margin:8px 0}</style></head><body><div><h1>Wishly</h1>%s</div></body></html>"""
LOGIN_HTML = _PAGE % ("<p>Closed testing. Open your personal invitation link to sign in.</p>"
                      "<p>Закрытое тестирование. Откройте свою персональную ссылку-приглашение.</p>"
                      "<p>Uji tertutup. Buka tautan undangan pribadi Anda untuk masuk.</p>")
BAD_INVITE_HTML = _PAGE % ("<p>This invitation link is not valid any more. Ask for a new one.</p>"
                           "<p>Эта ссылка больше не действует. Попросите новую.</p>"
                           "<p>Tautan ini sudah tidak berlaku. Minta tautan baru.</p>")
app = FastAPI(title="ZC")


@app.middleware("http")
async def auth(request: Request, call_next):
    path = request.url.path
    if path.startswith(PUBLIC):
        return await call_next(request)
    pw = ""
    h = request.headers.get("authorization", "")
    if h.startswith("Basic "):
        try:
            pw = base64.b64decode(h[6:]).decode().partition(":")[2]
        except Exception:
            pw = ""
    key = request.query_params.get("key") or ""
    u = read_session(request.cookies.get("zc_s"))
    became_owner = False
    if (pw and secrets.compare_digest(pw, ADMIN_PASSWORD)) or (key and secrets.compare_digest(key, ADMIN_PASSWORD)):
        u, became_owner = ST.owner(), True
    if path.startswith(ADMIN_ONLY) and not (u and u["role"] == "admin"):
        # a separate realm makes the browser ask for the admin password
        return Response("admin only", status_code=401, headers={"WWW-Authenticate": 'Basic realm="ZC admin"'})
    if not u:
        if path.startswith(("/api/", "/files/", "/thumb/")):
            return JSONResponse({"detail": "sign in with your invitation link"}, status_code=401)
        return HTMLResponse(LOGIN_HTML, status_code=401)
    m = re.match(r"^/(?:api/projects|files/projects|thumb/projects)/([^/?]+)", path)
    if m and u["role"] != "admin" and ST.project_owner(m.group(1)) != u["id"]:
        return JSONResponse({"detail": "not found"}, status_code=404)
    request.state.user = u
    resp = await call_next(request)
    if became_owner:
        _set_session(resp, u["id"])
    return resp


def me(request):
    return request.state.user


def is_admin(request):
    return me(request)["role"] == "admin"


def can_file(request, key):
    """results belong to whoever made them; movie project files to the project owner; the admin sees everything"""
    if is_admin(request):
        return True
    if key.startswith("projects/"):
        return ST.project_owner(key.split("/")[1]) == me(request)["id"]
    return ST.file_owner(key) == me(request)["id"] or ST.is_public_anchor(key)


def can_job(request, job):
    return is_admin(request) or job.get("user") == me(request)["id"]


# ------------------------------------------------------------------ job queue (single GPU, one job at a time)
JOBS = {}          # id -> dict
ORDER = []         # newest last
Q = queue.Queue()
LOCK = threading.Lock()


def _save(job):
    """one line per finished job; the actual seed (also when it was random), timing and the age-gate verdict included"""
    res = job.get("result") or {}
    rec = {k: v for k, v in job.items() if k not in ("result", "progress")}
    rec.update(outputs=[o.get("path") for o in res.get("outputs", [])], seed=res.get("seed"), gen_secs=res.get("secs"),
               gate_why=job.get("gate_why"),
               removed=res.get("removed"), gate=[{k: g.get(k) for k in ("ok", "faces", "min_age", "error") if k in g}
                                                 for g in (res.get("gate") or [])])
    try:
        with open(JOBS_LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def _restore():
    """Reload the recent job history so the queue panel survives a server restart or a new pod.
    The local log is copied to <volume>/zc/logs every 30 s; a fresh pod continues from that copy."""
    vol = f"{P.ROOT}/logs/ui_jobs.jsonl"
    try:
        if not os.path.exists(JOBS_LOG) and os.path.exists(vol):
            os.makedirs(os.path.dirname(JOBS_LOG), exist_ok=True)
            __import__("shutil").copyfile(vol, JOBS_LOG)
        lines = open(JOBS_LOG).read().splitlines()[-500:]
    except OSError:
        return
    for ln in lines:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if "id" not in r or "input" not in r:
            continue
        outs = [{"path": p, "type": "video" if p.lower().endswith((".mp4", ".webm", ".mov")) else "image"}
                for p in (r.get("outputs") or []) if os.path.exists(os.path.join(OUT, p))]
        job = {k: r.get(k) for k in ("id", "status", "input", "created", "started", "finished", "error", "note", "user", "gate_why")}
        job["result"] = {"outputs": outs, "seed": r.get("seed")}
        if job["status"] in ("queued", "running"):
            job.update(status="error", error="interrupted by a server restart")
        if r["id"] not in JOBS:
            ORDER.append(r["id"])
        JOBS[r["id"]] = job
    ORDER.sort(key=lambda k: JOBS[k].get("created") or 0)
    del ORDER[:-50]


def worker():
    while True:
        jid = Q.get()
        job = JOBS[jid]
        if job["status"] != "queued":          # cancelled while waiting
            Q.task_done()
            continue
        job.update(status="running", started=time.time())
        try:
            res = H.generate(dict(job["input"]), jid, progress=lambda st, job=job: job.__setitem__("progress", st),
                             cancel=lambda job=job: job.get("cancel", False))
            if job["input"].get("_project"):
                PJ.on_done(job, res)           # final clip name 000_1.mp4 + what it was made with
            for o in res.get("outputs", []):
                o.pop("b64", None)
            job.update(status="done", result=res)
            if not res.get("outputs"):
                job["note"] = "result removed by the age filter" if res.get("removed") else "no result"
                if res.get("removed"):
                    import zc_client as zc
                    bad = [g for g in (res.get("gate") or []) if isinstance(g, dict) and not g.get("ok")]
                    job["gate_why"] = zc.explain(bad[-1] if bad else {})
        except ValueError as e:
            job.update(status="error", error=str(e))
        except Exception as e:
            if job.get("cancel"):
                job.update(status="cancelled")
            else:
                traceback.print_exc()
                job.update(status="error", error=f"{e.__class__.__name__}: {str(e)[:300]}")
        job.pop("progress", None)
        job["finished"] = time.time()
        _cache_want()
        _save(job)
        try:
            ST.finish_job(jid, job["status"], job["finished"])
            for o in (job.get("result") or {}).get("outputs", []):
                if not o["path"].startswith("projects/"):
                    ST.add_file(o["path"], job.get("user") or ST.owner()["id"], jid, o.get("type"),
                                adult=bool(job["input"].get("_adult")))
            _hero_after(job)
            _comic_after(job)
            _chain_after(job)
            _album_after(job)
        except Exception:
            traceback.print_exc()
        Q.task_done()


def _comic_after(job):
    m = job["input"].get("_comic")
    if not m:
        return
    if job["status"] == "done":
        want = "video" if m["role"].startswith("clip:") else "image"
        for o in (job.get("result") or {}).get("outputs", []):
            if o.get("type") == want and (want == "image" or o["path"].lower().endswith(".mp4")):
                ST.add_comic_file(o["path"], m["id"], m["role"])
    c = ST.comic(m["id"])
    if not c:
        return
    if m["role"].startswith("cast:") and job["status"] == "done" and (job.get("result") or {}).get("outputs"):
        d, hid, files = c["data"], m["role"][5:], ST.comic_files(c["id"])
        old = [i for i, p in enumerate(d["panels"]) if hid in (p.get("chars") or []) and files.get(f"panel:{i}")]
        if old:                                 # the hero got a new look after the pictures: offer to redraw those
            d["stale"] = sorted(set(d.get("stale") or []) | set(old))
            ST.save_comic(c["id"], d)
    _comic_blocked(c, m["role"], job)
    c = ST.comic(m["id"])
    if c["data"].get("auto"):
        _comic_auto_step(c, m["role"], job)


AUTO_TRIES = 2


def _comic_blocked(c, role, job):
    """remember why the safety check removed a hero / picture / clip, so the page can say it in words;
    when no more automatic takes will follow, Pip prepares a rewrite that should pass (shown as a suggestion)"""
    d = c["data"]
    bl = d.setdefault("blocked", {})
    if job.get("gate_why"):
        retry = d.get("auto") and job["status"] != "cancelled" and d.get("auto_tries", {}).get(role, 0) + 1 < AUTO_TRIES
        bl[role] = {"why": job["gate_why"], "at": time.time(), "fix": None, "busy": not retry, "retrying": bool(retry)}
        ST.save_comic(c["id"], d)
        if not retry:
            threading.Thread(target=_comic_fix_plan, args=(c["id"], role), daemon=True).start()
    elif role in bl and job["status"] == "done" and (job.get("result") or {}).get("outputs"):
        bl.pop(role)
        ST.save_comic(c["id"], d)


def _comic_fix_plan(cid, role):
    import zc_client as zc
    r = {"action": "reseed", "say": ""}
    try:
        c = ST.comic(cid)
        d = _comic_out(c)["data"]
        why = d["blocked"][role]["why"]
        kind, _, key = role.partition(":")
        imgs = []
        if kind == "cast":
            ch = next(x for x in d["characters"] if x["id"] == key)
            if ch.get("photo"):
                imgs.append(("The real person's photo:", _jpeg_b64(ch["photo"])))
        else:
            p = d["panels"][int(key)]
            if kind == "clip" and p["image"]:
                imgs.append(("The picture the clip starts from (it passed the check):", _jpeg_b64(p["image"])))
            for ch in d["characters"]:
                if ch["id"] in (p.get("chars") or []) and ch.get("portrait"):
                    imgs.append((f"Hero {ch['name']}:", _jpeg_b64(ch["portrait"], 384)))
        r = CM.fix_plan(d, role, zc.explain_text(why), d.get("ui_lang") or d.get("lang") or "en", imgs)
    except Exception as e:
        print("[comic] fix plan failed:", repr(e)[:200], flush=True)
    raw = ST.comic(cid)["data"]
    if role in raw.get("blocked", {}):
        raw["blocked"][role].update(fix=r, busy=False)
        ST.save_comic(cid, raw)


def _comic_auto_step(c, role, job=None):
    """Pip's hands-off run (after the user said "make it" in the chat): heroes -> pictures -> clips with voices -> the film.
    Runs in the worker after every job of this comic; a step that failed is tried once more, then skipped."""
    cid, d = c["id"], c["data"]
    uid = c["user_id"]
    files = ST.comic_files(cid)
    tries = d.setdefault("auto_tries", {})
    if job is not None and not (job["status"] == "done" and any(files.get(role, []))):
        tries[role] = tries.get(role, 0) + 1
        ST.save_comic(cid, d)
        if tries[role] < AUTO_TRIES and job["status"] != "cancelled":
            enqueue(dict(job["input"], seed=random.randint(1, 10 ** 6)), uid)     # one more take with another seed
            return
    busy = any((JOBS[k]["input"].get("_comic") or {}).get("id") == cid for k in ORDER if JOBS[k]["status"] in ("queued", "running"))
    if busy:
        return
    out = _comic_out(c)["data"]
    gave_up = lambda r: tries.get(r, 0) >= AUTO_TRIES
    heroes = [ch for ch in out["characters"] if not ch.get("portrait") and not gave_up("cast:" + ch["id"])]
    if heroes:
        _cast(cid, c, heroes, ST.user(uid))
        return
    todo = [i for i, p in enumerate(out["panels"]) if not p["image"] and not gave_up(f"panel:{i}")]
    if todo:
        for i in todo:
            enqueue(dict(CM.panel_input(c["style"], out, i), _comic={"id": cid, "role": f"panel:{i}"}), uid)
        return
    if out.get("kind") in ("film", "us"):
        todo = [i for i, p in enumerate(out["panels"]) if p["image"] and not p["clip"] and not gave_up(f"clip:{i}")]
        if todo:
            lang = out.get("lang") or "en"
            for i in todo:
                enqueue(dict(CM.clip_input(c["style"], out, i, lang), _comic={"id": cid, "role": f"clip:{i}"}), uid)
            return
        clips = [p["clip"] for p in out["panels"] if p["clip"]]
        if clips and not out.get("film"):
            key = f"video/film/{cid}_{int(time.time())}.mp4"            # joined from gated clips only
            try:
                _montage([_media(k) for k in clips], os.path.join(OUT, key), False, True)
                ST.add_file(key, uid, None, "video")
                ST.add_comic_file(key, cid, "film")
            except Exception:
                traceback.print_exc()
    d["auto"] = False
    d["auto_done"] = time.time()
    ST.save_comic(cid, d)


def _album_after(job):
    m = job["input"].get("_album")
    if not m:
        return
    outs = (job.get("result") or {}).get("outputs", []) if job["status"] == "done" else []
    uid = job.get("user") or ST.owner()["id"]
    nxt = []

    def f(a):
        p = a["photos"][m["idx"]]
        if m["step"] == "restore":
            img = next((o["path"] for o in outs if o.get("type") == "image"), None)
            if img:
                p["path"], p["restored"] = img, True
            else:
                p["restored"] = False          # keep the original photo
            nxt.append(AL.alive_input(a, m["idx"], _safe_motion))
        else:
            mp4 = next((o["path"] for o in outs if o.get("type") == "video" and o["path"].lower().endswith(".mp4")), None)
            if mp4:
                p["video"] = mp4
            else:
                p["failed"] = True             # stays a still photo with a slow zoom
        if all(a["photos"][i].get("video") or a["photos"][i].get("failed") for i in AL.active(a)):
            a["status"], a["stage"] = "ready", "done"
    AL.update(m["id"], f)
    for inp in nxt:
        enqueue(inp, uid)


def _safe_motion(t):
    return not H.prompt_violation(t, True) and not H._SEXUAL.search(t)


def _chain_after(job):
    """two-step recipes built by the server (a picture, then a clip of it): run the second step on the first result"""
    then = job["input"].get("_then")
    if not then or job["input"].get("_hero") or job["status"] != "done":
        return
    outs = [o for o in (job.get("result") or {}).get("outputs", []) if o.get("type") == "image"]
    if outs:
        job["next"] = enqueue(dict(then, images=[{"path": outs[0]["path"]}]), job.get("user") or ST.owner()["id"])


def _hero_after(job):
    """18+ heroine jobs: file the results in her album (or as portrait candidates); run the follow-up edit step"""
    m = job["input"].get("_hero")
    if not m or job["status"] != "done":
        return
    outs = [o for o in (job.get("result") or {}).get("outputs", []) if o.get("type") == "image"]
    uid = job.get("user") or ST.owner()["id"]
    for o in outs:
        if m.get("cand"):
            ST.add_candidate(o["path"], m["id"], job["id"])
        else:
            ST.add_hero_item(o["path"], m["id"], uid, m.get("ask"), job["id"])
    then = job["input"].get("_then")
    if then and outs:
        nxt = dict(then, images=[{"path": outs[0]["path"]}], _hero=m, _adult=True)
        job["next"] = enqueue(nxt, uid)


_restore()
ST.owner()
try:
    ST.adopt_legacy(OUT, MEDIA, [p["slug"] for p in PJ.list_projects()])
except Exception:
    traceback.print_exc()
try:
    AD.seed_catalog(ST)
except Exception:
    traceback.print_exc()
threading.Thread(target=worker, daemon=True).start()


def _warm_gate():
    """the photo check takes ~20 s to load: do it now, not on somebody's first upload"""
    try:
        import zc_client as zc
        zc.gate()
    except Exception:
        traceback.print_exc()


threading.Thread(target=_warm_gate, daemon=True).start()


@app.get("/i/{tok}")
def invite_login(tok: str):
    u = ST.use_invite(tok)
    if not u:
        return HTMLResponse(BAD_INVITE_HTML, status_code=404)
    ST.event("login", u["id"])
    r = RedirectResponse("/", status_code=302)
    _set_session(r, u["id"])
    return r


@app.get("/api/me")
def whoami(request: Request):
    u = me(request)
    return {"id": u["id"], "name": u["name"], "role": u["role"], "daily_limit": u["daily_limit"],
            "used_24h": ST.jobs_last_24h(u["id"])}


# ------------------------------------------------------------------ admin: testers and invitation links
@app.get("/api/admin/users")
def admin_users():
    return ST.users_overview()


@app.post("/api/admin/users")
async def admin_user_create(request: Request):
    b = await request.json()
    uid = ST.create_user(b.get("name"), b.get("role") or "user", int(b.get("daily_limit") or 60))
    return {"id": uid, "invite": ST.new_invite(uid)}


@app.post("/api/admin/users/{uid}/invite")
def admin_user_invite(uid: str):
    if not ST.user(uid):
        raise HTTPException(404)
    return {"invite": ST.new_invite(uid)}


@app.patch("/api/admin/users/{uid}")
async def admin_user_update(uid: str, request: Request):
    if not ST.user(uid):
        raise HTTPException(404)
    b = await request.json()
    ST.update_user(uid, **{k: b.get(k) for k in ("name", "role", "daily_limit", "disabled")})
    return ST.user(uid)


# ------------------------------------------------------------------ API
@app.get("/", response_class=HTMLResponse)
def index():
    """the casual user app (by task); the full studio/admin UI lives at /admin"""
    return open(f"{APP_DIR}/ui/app.html", encoding="utf-8").read()


@app.get("/admin", response_class=HTMLResponse)
def admin():
    return open(f"{APP_DIR}/ui/index.html", encoding="utf-8").read()


@app.get("/ui/ex/{name}")
def example_file(name: str):
    """bundled examples for the user app (made with this service)"""
    if not re.fullmatch(r"[a-z0-9_-]+\.(mp4|jpg|png|webp)", name):
        raise HTTPException(404)
    # baked into the image (app/ui/ex) or kept on the volume (zc/ui_ex) so examples can change without a rebuild
    p = next((q for q in (f"{P.ROOT}/ui_ex/{name}", f"{APP_DIR}/ui/ex/{name}") if os.path.isfile(q)), None)
    if not p:
        raise HTTPException(404)
    return FileResponse(p, media_type=mimetypes.guess_type(p)[0], headers={"Cache-Control": "public, max-age=604800"})


@app.get("/api/job/{jid}")
def job_one(jid: str, request: Request):
    j = JOBS.get(jid)
    if not j or not can_job(request, j):
        raise HTTPException(404)
    d = {k: j.get(k) for k in ("id", "status", "error", "progress", "note", "next")}
    d["queue_pos"] = next((n + 1 for n, k in enumerate(k for k in ORDER if JOBS[k]["status"] == "queued") if k == jid), None)
    if j.get("result"):
        d["outputs"] = [{"path": o["path"], "type": o["type"]} for o in j["result"].get("outputs", [])]
        d["seed"] = j["result"].get("seed")
    return d


@app.post("/api/gif/{jid}/retext")
async def gif_retext(jid: str, request: Request):
    """re-render the text on a finished GIF job without the GPU (new words / position)"""
    import gif as G
    j = JOBS.get(jid)
    if not j or j["status"] != "done" or j["input"].get("family") != "gif" or not can_job(request, j):
        raise HTTPException(404, "no finished GIF with this id")
    body = await request.json()
    text = (body.get("text") or "").strip()[:80]
    v = H.prompt_violation(text, True)
    if v:
        raise HTTPException(400, "text refused")
    pos = body.get("text_pos") if body.get("text_pos") in ("top", "middle", "bottom") else "bottom"
    raw = sorted(glob.glob(f"{P.ROOT}/output/gif/.work/{jid}_loop*.mp4"))
    if not raw:
        raise HTTPException(404, "the raw loop is gone")
    n = int(time.time())
    outs = await asyncio.to_thread(G.finish, raw[-1], text, pos, f"{P.ROOT}/output/gif/{jid}_t{n}")
    rel = [os.path.relpath(o, f"{P.ROOT}/output") for o in outs]
    for k in rel:
        ST.add_file(k, j.get("user") or me(request)["id"], jid, "video")
    return {"outputs": [{"path": k, "type": "video"} for k in rel]}


# ------------------------------------------------------------------ photo uploads (real photos for the photo recipes)
UPLOAD_MAX = 20 * 1024 * 1024
UPLOAD_PX = 2048
UPLOAD_DAYS = 30
UPLOAD_RISKY = float(os.environ.get("ZC_UPLOAD_RISKY", "0.35"))


def _upload_check(path):
    """an uploaded photo is refused if it shows nudity / sexual content, or a young person in a not clearly safe picture"""
    import zc_client as zc
    g = zc.gate().check(path)
    r = g.get("rating") or {}
    risky = r.get("questionable", 0) + r.get("explicit", 0)
    return bool(g.get("ok")) and risky < UPLOAD_RISKY, g, risky


@app.post("/api/uploads")
async def upload_photo(request: Request):
    """body = the image bytes (the app sends a downscaled JPEG). Stored privately under output/upload/<user>/,
    EXIF removed, at most 2048 px; deleted after 30 days."""
    from io import BytesIO
    from PIL import Image, ImageOps
    u = me(request)
    data = await request.body()
    if not data or len(data) > UPLOAD_MAX:
        raise HTTPException(400, "photo too large" if data else "no photo")
    if u["role"] != "admin" and ST.jobs_last_24h(u["id"]) >= u["daily_limit"]:
        raise HTTPException(429, f"Daily limit reached ({u['daily_limit']} per 24 h). Please try again later.")
    try:
        im = Image.open(BytesIO(data))
        im.load()
        im = ImageOps.exif_transpose(im).convert("RGB")       # drops EXIF (place, phone) as well
    except Exception:
        raise HTTPException(400, "This file is not a photo we can read. Please choose a JPG or PNG.")
    if min(im.size) < 128:
        raise HTTPException(400, "The photo is too small.")
    im.thumbnail((UPLOAD_PX, UPLOAD_PX))
    key = f"upload/{u['id']}/{uuid.uuid4().hex[:16]}.jpg"
    path = os.path.join(OUT, key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    im.save(path, "JPEG", quality=92)
    ok, g, risky = await asyncio.to_thread(_upload_check, path)
    if not ok:
        os.remove(path)
        ST.event("upload_refused", u["id"], {"min_age": g.get("min_age"), "risky": round(risky, 3), "error": g.get("error")})
        raise HTTPException(400, "This photo can't be used here. Please choose another one.")
    ST.add_file(key, u["id"], None, "upload")
    ST.event("upload", u["id"])
    return {"path": key, "w": im.size[0], "h": im.size[1]}


@app.get("/api/uploads")
def uploads_list(request: Request, limit: int = 30):
    out = []
    for r in ST.files_of(me(request)["id"], "upload", limit):
        p = os.path.join(OUT, r["key"])
        try:
            from PIL import Image
            w, h = Image.open(p).size
            out.append({"path": r["key"], "w": w, "h": h, "mtime": int(os.path.getmtime(p))})
        except OSError:
            continue
    return out


def _upload_cleanup():
    while True:
        try:
            for k in ST.old_uploads(UPLOAD_DAYS):
                try:
                    os.remove(os.path.join(OUT, k))
                except OSError:
                    pass
                ST.delete_file(k)
        except Exception:
            traceback.print_exc()
        time.sleep(6 * 3600)


threading.Thread(target=_upload_cleanup, daemon=True).start()


def _probe_secs(p):
    import subprocess
    try:
        return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p],
                                    capture_output=True, text=True, timeout=30).stdout.strip())
    except Exception:
        return 5.0


def _has_audio(p):
    import subprocess
    try:
        return bool(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", p],
                                   capture_output=True, text=True, timeout=30).stdout.strip())
    except Exception:
        return False


def _montage(paths, out, landscape, audio=False):
    """clips one after another with a soft fade between them (memory video, story film). No GPU.
    audio=True keeps each clip's sound (silence for a clip without any)."""
    import subprocess
    W, H = (1280, 720) if landscape else (720, 1280)
    fd = 0.25 if audio else 0.5
    args, chains, n_in = ["ffmpeg", "-y", "-loglevel", "error"], [], 0
    vs, as_ = [], []
    for i, p in enumerate(paths):
        args += ["-i", p]
        vi, n_in = n_in, n_in + 1
        d = _probe_secs(p)
        chains.append(f"[{vi}:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,"
                      f"setsar=1,fps=24,format=yuv420p,fade=t=in:st=0:d={fd},fade=t=out:st={max(0.1, d - fd):.2f}:d={fd}[v{i}]")
        vs.append(f"[v{i}]")
        if audio:
            if _has_audio(p):
                ai = vi
            else:
                args += ["-f", "lavfi", "-t", f"{d:.2f}", "-i", "anullsrc=r=48000:cl=stereo"]
                ai, n_in = n_in, n_in + 1
            chains.append(f"[{ai}:a]aresample=48000,aformat=channel_layouts=stereo,apad,atrim=0:{d:.2f},"
                          f"afade=t=in:st=0:d=0.08,afade=t=out:st={max(0.1, d - 0.12):.2f}:d=0.12[a{i}]")
            as_.append(f"[a{i}]")
    if audio:
        graph = ";".join(chains) + ";" + "".join(v + a for v, a in zip(vs, as_)) + f"concat=n={len(paths)}:v=1:a=1[out][aout]"
        maps = ["-map", "[out]", "-map", "[aout]", "-c:a", "aac", "-b:a", "160k"]
    else:
        graph = ";".join(chains) + ";" + "".join(vs) + f"concat=n={len(paths)}:v=1:a=0[out]"
        maps = ["-map", "[out]"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    subprocess.run(args + ["-filter_complex", graph] + maps + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                           "-movflags", "+faststart", out], check=True, timeout=900)


@app.post("/api/montage")
async def montage(request: Request):
    b = await request.json()
    paths = [p for p in (b.get("paths") or []) if isinstance(p, str)][:12]
    if len(paths) < 2:
        raise HTTPException(400, "need at least 2 clips")
    for p in paths:
        if not can_file(request, p) or not p.lower().endswith((".mp4", ".webm", ".mov", ".webp")):
            raise HTTPException(403, "you can only use your own videos")
        if ST.file_is_adult(p):
            raise HTTPException(403, "videos from the 18+ section stay there")
    key = f"video/montage/{uuid.uuid4().hex[:12]}.mp4"
    try:
        await asyncio.to_thread(_montage, [_media(p) for p in paths], os.path.join(OUT, key), bool(b.get("landscape")))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"could not join the clips: {e.__class__.__name__}")
    ST.add_file(key, me(request)["id"], None, "video")
    return {"path": key, "type": "video"}


# ------------------------------------------------------------------ video greeting with a voice (picture -> H3 clip)
VOICE_CHARS = {
    "cat": "a fluffy ginger cat", "bear": "a cute brown teddy bear", "santa": "Santa Claus with a white beard in a red coat",
    "puppy": "a cute beagle puppy", "snowman": "a friendly snowman with a carrot nose and a scarf", "dragon": "a cute little green dragon",
}
LANG_NAMES = {"en": "English", "ru": "Russian", "id": "Indonesian"}


@app.post("/api/recipe/voice")
async def recipe_voice(request: Request):
    b = await request.json()
    u = me(request)
    ch = VOICE_CHARS.get(b.get("char")) or VOICE_CHARS["cat"]
    scene = re.sub(r"\s+", " ", str(b.get("scene") or ""))[:300]
    text = re.sub(r"\s+", " ", str(b.get("text") or "")).strip()[:140]
    if len(text) < 2:
        raise HTTPException(400, "write what to say")
    if H.prompt_violation(text + " " + scene, True) or H._SEXUAL.search(text + " " + scene):
        ST.event("prompt_refused", u["id"], {"where": "voice"})
        raise HTTPException(400, "Refused: this greeting can't be made here")
    n = max(1, min(3, int(b.get("n") or 2)))
    _limit_ok(u, 2 * n)
    first = {"family": "qwen_image21", "width": 768, "height": 1344,
             "prompt": f"{ch} looking straight at the camera, front view, cheerful, mouth closed, {scene}, "
                       f"3D animated cartoon movie look, soft warm light, vertical frame. No text, no letters."}
    secs = int(max(4, min(8, round(2.5 + len(text) / 13))))
    then = {"family": "h3_fl2va", "seconds": secs, "megapixels": 0.6, "_story": True,
            "prompt": f"Cartoon animation. {ch} looks at the camera, smiles and says warmly in {LANG_NAMES.get(b.get('lang'), 'English')}: "
                      f"\"{text}\" Friendly expressive voice, matching mouth movement, soft festive background sound, no music, no subtitles, no text."}
    ST.event("voice", u["id"])
    return {"ids": [enqueue(dict(first, _then=then), u["id"]) for _ in range(n)]}


# ------------------------------------------------------------------ Tell a story -> Comic / Film / Cartoon about us
def _comic_or_404(request, cid):
    c = ST.comic(cid)
    if not c or (c["user_id"] != me(request)["id"] and not is_admin(request)):
        raise HTTPException(404)
    return c


def _comic_out(c):
    files, d = ST.comic_files(c["id"]), c["data"]
    d.setdefault("kind", "comic")
    d.setdefault("pip", {})
    for ch in d["characters"]:
        ch["candidates"] = files.get("cast:" + ch["id"], [])
        if ch["candidates"] and ch.get("portrait") not in ch["candidates"]:
            ch["portrait"] = ch["candidates"][0]          # the newest take is used unless the user picked an older one
    for i, p in enumerate(d["panels"]):
        p["takes"] = files.get(f"panel:{i}", [])
        p["image"] = p["takes"][0] if p["takes"] else None
        p["clips"] = files.get(f"clip:{i}", [])
        p["clip"] = p["clips"][0] if p["clips"] else None
    d["film"] = (files.get("film") or [None])[0]
    d["subs"] = {k[4:]: v[0] for k, v in files.items() if k.startswith("sub:") and v}
    jobs = [{"id": k, "role": JOBS[k]["input"]["_comic"]["role"], "status": JOBS[k]["status"],
             "progress": JOBS[k].get("progress"), "queue_pos": _qpos(k)}
            for k in ORDER if JOBS[k]["status"] in ("queued", "running") and (JOBS[k]["input"].get("_comic") or {}).get("id") == c["id"]]
    failed = [{"role": JOBS[k]["input"]["_comic"]["role"], "error": JOBS[k].get("error") or JOBS[k].get("note")}
              for k in ORDER[-60:] if (JOBS[k]["input"].get("_comic") or {}).get("id") == c["id"]
              and (JOBS[k]["status"] == "error" or (JOBS[k]["status"] == "done" and not (JOBS[k].get("result") or {}).get("outputs")))
              and (JOBS[k].get("finished") or 0) > time.time() - 900]
    return {"id": c["id"], "style": c["style"], "data": d, "jobs": jobs, "failed": failed}


def _qpos(jid):
    if JOBS[jid]["status"] != "queued":
        return None
    return next((n + 1 for n, k in enumerate(k for k in ORDER if JOBS[k]["status"] == "queued") if k == jid), None)


def _comic_check_text(request, d):
    t = CM.all_text(d)
    if H.prompt_violation(t, True) or (d.get("kind") in ("film", "us", "tale") and H._SEXUAL.search(t)):
        ST.event("prompt_refused", me(request)["id"], {"where": "comic"})
        raise HTTPException(400, "Refused: this story can't be made here")


def _cast(cid, c, chars, u):
    _limit_ok(u, len(chars))
    return [enqueue(dict(inp, _comic={"id": cid, "role": "cast:" + ch["id"]}), u["id"])
            for ch in chars for inp in CM.cast_inputs(c["style"], ch)]


@app.get("/api/comics")
def comics_list(request: Request):
    """my comics / cartoons with what is needed to show them as projects: a cover, where they are, whether something is being made"""
    out = []
    busy = {}
    for k in ORDER:
        m = JOBS[k]["input"].get("_comic")
        if m and JOBS[k]["status"] in ("queued", "running"):
            busy[m["id"]] = busy.get(m["id"], 0) + 1
    for r in ST.comics_of(me(request)["id"]):
        files = ST.comic_files(r["id"])
        n = r.pop("n", 0)
        pics = sum(1 for i in range(n) if files.get(f"panel:{i}"))
        clips = sum(1 for i in range(n) if files.get(f"clip:{i}"))
        cover = next((files[f"panel:{i}"][0] for i in range(n) if files.get(f"panel:{i}")), None) \
            or next((v[0] for k2, v in files.items() if k2.startswith("cast:") and v), None)
        r.update(cover=cover, panels=n, pics=pics, clips=clips, film=(files.get("film") or [None])[0],
                 busy=busy.get(r["id"], 0), blocked=r.pop("blocked", 0))
        out.append(r)
    return out


@app.post("/api/pip")
async def pip_chat(request: Request):
    """Pip, the home-screen chat helper (Claude): a short reply + a UI action. 503 = not switched on, the page falls back to its own simple replies."""
    b = await request.json()
    u = me(request)
    msgs = [m for m in (b.get("messages") or []) if isinstance(m, dict)][-14:]
    last = next((str(m.get("t") or "") for m in reversed(msgs) if m.get("me")), "")
    if not last.strip():
        raise HTTPException(400, "say something first")
    if H.prompt_violation(last, True):
        ST.event("prompt_refused", u["id"], {"where": "pip"})
        return {"t": {"ru": "С этим я не помогу. Давайте лучше сделаем открытку или мультик?", "id": "Itu tidak bisa. Bagaimana kalau kartu atau kartun?"}.get(b.get("lang"), "I can't help with that. How about a card or a cartoon instead?")}
    if not PIP.allow(u["id"]):
        raise HTTPException(429, "Pip needs a rest — try again tomorrow")
    hist = [PIP.BY_ID[tuple(x.split("/", 1))]["title"] for x in (b.get("hist") or [])[:5] if isinstance(x, str) and tuple(x.split("/", 1)) in PIP.BY_ID]
    ctx = time.strftime("today is %A %d %B %Y") + (f"; earlier they made: {', '.join(hist)}" if hist else "; first time here")
    try:
        r = await asyncio.to_thread(PIP.chat, msgs, b.get("lang") or "en", ctx)
    except llm.NotConfigured as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(502, f"pip: {str(e)[:200]}")
    ST.event("pip", u["id"], {"offer": (r.get("offer") or {}).get("task")})
    return r


CARD_IDEAS = """You are Pip, the friendly helper of a greeting-card app. You invent short looping animated greeting cards (5 seconds, square, no sound).
Formula that people love to forward: ONE cute character doing ONE small gentle action toward the viewer, in a cozy scene that fits the occasion and, above all, the person the card is for.
Return only JSON: {"say": "...", "ideas": [{"title": "...", "scene": "...", "motion": "..."}, ... exactly 3]}
- ideas: three clearly different ideas (different character AND setting), each tied to what was said about the person (their hobby, what they love, where they live...).
- scene: English prompt for an image model: "cute 3D animated <character> <doing/holding...>, <setting>, Pixar style, <light>". Characters are animals, toys or fantasy creatures only: no humans, no real people, no celebrities, no brands or logos. No text, letters or words anywhere in the picture. Wholesome only.
- motion: English, ONE simple action for a 5-second loop, ending with "its mouth stays closed, not talking".
- title: 2-5 words in {lang} naming the idea for the user.
- say: one short warm line in {lang}, Pip's voice, playful, no emoji, introducing the ideas (or saying what changed).
- If there were earlier ideas and the user asks for a change ("a dog instead of the cat", "add snow"), change only that and keep the rest.
- If the request is not about a card or is not okay for a family app, return "ideas": [] and a polite "say" that offers a card instead."""


@app.post("/api/card/ideas")
async def card_ideas(request: Request):
    """Pip invents 3 card ideas from what the user says about the person (or changes the last ones). Nothing is generated here."""
    b = await request.json()
    u = me(request)
    wish = str(b.get("wish") or "")[:400].strip()
    lang = {"ru": "Russian", "id": "Indonesian"}.get(b.get("lang"), "English")
    if not wish:
        raise HTTPException(400, "say something first")
    if H.prompt_violation(wish, True):
        ST.event("prompt_refused", u["id"], {"where": "card"})
        return {"say": {"ru": "С этим не помогу. Давайте сделаем открытку повеселее?", "id": "Itu tidak bisa. Bagaimana kalau kartu yang ceria?"}.get(b.get("lang"), "I can't help with that. How about a cheerful card?"), "ideas": []}
    if not PIP.allow(u["id"]):
        raise HTTPException(429, "Pip needs a rest — try again tomorrow")
    prev = [i for i in (b.get("prev") or []) if isinstance(i, dict)][:3]
    user = f"Occasion: {str(b.get('occ') or 'just because')[:60]}\nWords on the card: {str(b.get('text') or '')[:80]}\n"
    if prev:
        user += "Earlier ideas:\n" + "\n".join(f"- {str(i.get('title',''))[:60]}: {str(i.get('scene',''))[:300]} / {str(i.get('motion',''))[:200]}" for i in prev) + "\n"
    user += f"The user says: {wish}"
    try:
        r = await asyncio.to_thread(llm.ask_json, CARD_IDEAS.replace("{lang}", lang), user, max_tokens=1200, timeout=60)
    except llm.NotConfigured as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(502, f"pip: {str(e)[:200]}")
    ideas = []
    for i in (r.get("ideas") or [])[:3]:
        sc, mo = str(i.get("scene") or "")[:600], str(i.get("motion") or "")[:300]
        if sc and mo and not H.prompt_violation(sc, True):
            ideas.append({"title": str(i.get("title") or "")[:60], "scene": sc, "motion": mo})
    ST.event("card_ideas", u["id"], {"n": len(ideas), "change": bool(prev)})
    return {"say": str(r.get("say") or "")[:300], "ideas": ideas}


# ------------------------------------------------------------------ family album
def _album_or_404(request, aid):
    a = AL.load(aid)
    if not a or (a["user"] != me(request)["id"] and not is_admin(request)):
        raise HTTPException(404, "album not found")
    return a


def _album_plan(aid, files):
    """Claude looks at the photos: chapters, captions, a few questions. Nothing is generated yet."""
    a = AL.load(aid)
    try:
        AL.plan(a, files)
    except Exception:
        traceback.print_exc()
    a["status"] = "draft"
    AL.save(a)


@app.get("/api/albums")
def albums_list(request: Request):
    return [{"id": a["id"], "title": a["title"], "status": a["status"]} for a in AL.mine(me(request)["id"])]


@app.post("/api/albums")
async def album_create(request: Request):
    b = await request.json()
    u = me(request)
    paths = [p for p in (b.get("photos") or []) if isinstance(p, str)][:30]
    if len(paths) < 4:
        raise HTTPException(400, "add at least 4 photos")
    photos = []
    from PIL import Image
    for p in paths:
        if not can_file(request, p) or not ST.is_upload(p):
            raise HTTPException(403, "use photos you uploaded")
        f = _media(p)
        try:
            w, h = Image.open(f).size
        except Exception:
            raise HTTPException(400, "a photo could not be read")
        photos.append({"path": p, "file": f, "w": w, "h": h})
    a = AL.create(u["id"], b.get("title"), photos, b.get("lang") or "en")
    ST.event("album_new", u["id"], {"id": a["id"], "photos": len(photos)})
    threading.Thread(target=_album_plan, args=(a["id"], [p["file"] for p in photos]), daemon=True).start()
    return AL.out(a)


def _draft_or_409(request, aid):
    a = _album_or_404(request, aid)
    if a["status"] != "draft":
        raise HTTPException(409, "the album is already being made")
    return a


@app.post("/api/albums/{aid}/answers")
async def album_answers(aid: str, request: Request):
    """the user's answers to Pip's questions -> names, years and the occasion go into the captions and the title"""
    a = _draft_or_409(request, aid)
    b = await request.json()
    await asyncio.to_thread(AL.refine, a, b.get("answers") or [])
    with AL.LOCK:
        AL.save(a)
    return AL.out(a)


@app.patch("/api/albums/{aid}")
async def album_edit(aid: str, request: Request):
    """the user's own changes before start: order, chapters, captions, title, photos to leave out"""
    b = await request.json()

    def f(a):
        if a["status"] != "draft":
            raise HTTPException(409, "the album is already being made")
        try:
            AL.edit(a, b)
        except ValueError as e:
            raise HTTPException(400, str(e))
    _album_or_404(request, aid)
    return AL.out(AL.update(aid, f))


@app.post("/api/albums/{aid}/start")
def album_start(aid: str, request: Request):
    """only now the photos are cleaned up and brought to life"""
    a = _draft_or_409(request, aid)
    u = me(request)
    ids = AL.active(a)
    _limit_ok(u, len(ids))

    def f(x):
        x["status"], x["stage"] = "making", "alive"
    a = AL.update(aid, f)
    ST.event("album_start", u["id"], {"id": aid, "photos": len(ids)})
    for i in ids:
        p = a["photos"][i]
        enqueue(AL.restore_input(a, i) if p.get("old") else AL.alive_input(a, i, _safe_motion), a["user"])
    return AL.out(a)


@app.get("/api/albums/{aid}")
def album_one(aid: str, request: Request):
    return AL.out(_album_or_404(request, aid))


@app.post("/api/albums/{aid}/video")
async def album_video(aid: str, request: Request):
    a = _album_or_404(request, aid)
    if a["status"] != "ready":
        raise HTTPException(409, "the album is not ready yet")
    if a.get("video") and os.path.exists(os.path.join(OUT, a["video"])):
        return {"path": a["video"]}
    key = f"video/montage/album_{a['id']}_{uuid.uuid4().hex[:6]}.mp4"     # joined from gated clips only
    try:
        await asyncio.to_thread(AL.make_video, a, _media, _montage, os.path.join(OUT, key))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"could not make the video: {e.__class__.__name__}")
    ST.add_file(key, a["user"], None, "video")
    AL.update(a["id"], lambda x: x.__setitem__("video", key))
    return {"path": key}


@app.get("/a/{code}", response_class=HTMLResponse)
def album_public(code: str):
    """the shared album: anyone with the link can leaf through it, nothing else is reachable"""
    a = AL.by_share(code)
    if not a or a["status"] != "ready":
        return HTMLResponse("<h3 style='font-family:sans-serif;text-align:center;margin-top:20vh'>Album not found</h3>", status_code=404)
    return HTMLResponse(open(os.path.join(P.CODE, "ui", "album_view.html")).read())


@app.get("/a/{code}/data")
def album_public_data(code: str):
    a = AL.by_share(code)
    if not a or a["status"] != "ready":
        raise HTTPException(404, "not found")
    keys = {p["path"] for p in a["photos"]} | {p["video"] for p in a["photos"] if p.get("video")}
    idx = {k: i for i, k in enumerate(sorted(keys))}
    o = AL.out(a, url=lambda k: f"/a/{code}/m/{idx[k]}{os.path.splitext(k)[1]}")
    for k in ("id", "share", "video", "status"):
        o.pop(k, None)
    return o


@app.get("/a/{code}/m/{name}")
def album_public_media(code: str, name: str):
    a = AL.by_share(code)
    if not a or a["status"] != "ready":
        raise HTTPException(404, "not found")
    keys = sorted({p["path"] for p in a["photos"]} | {p["video"] for p in a["photos"] if p.get("video")})
    m = re.match(r"^(\d+)\.\w+$", name)
    if not m or int(m.group(1)) >= len(keys):
        raise HTTPException(404, "not found")
    return FileResponse(_media(keys[int(m.group(1))]), headers={"Cache-Control": "public, max-age=86400"})


@app.post("/api/comics")
async def comic_create(request: Request):
    """idea -> screenplay; the heroes start drawing at once (one picture each)"""
    b = await request.json()
    u = me(request)
    idea = (b.get("idea") or "").strip()
    kind = b.get("kind") if b.get("kind") in ("comic", "film", "us", "tale") else "comic"
    style = b.get("style") if b.get("style") in CM.STYLES else None
    if len(idea) < 3:
        raise HTTPException(400, "tell the idea first")
    if H.prompt_violation(idea, True) or (kind != "comic" and H._SEXUAL.search(idea)):
        ST.event("prompt_refused", u["id"], {"where": "comic"})
        raise HTTPException(400, "Refused: this story can't be made here")
    people = []
    if kind == "us":
        for p in (b.get("people") or [])[:3]:
            path, name = (p or {}).get("path") or "", ((p or {}).get("name") or "").strip()[:30]
            if not path or not can_file(request, path) or not ST.is_upload(path):
                raise HTTPException(403, "use photos you uploaded")
            people.append({"path": path, "name": name or f"Hero {len(people) + 1}"})
        if not people:
            raise HTTPException(400, "add at least one photo")
    n = b.get("panels")
    if not n:                                   # a cartoon: one line -> 4 scenes, a whole joke/tale/poem -> as many as it needs
        ln = len(str(b.get("idea") or "").strip())
        n = (6 if kind in ("comic", "tale") else 4) if kind != "film" or ln < 200 else 6 if ln < 900 else 8
    n = int(n)
    try:
        d = await asyncio.to_thread(CM.plan, idea, style, n, b.get("lang") or "en", kind, people, int(b.get("variant") or 0),
                                     b.get("ui_lang") or b.get("lang") or "en")
    except llm.NotConfigured as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(502, f"could not write the story: {str(e)[:200]}")
    d["idea"] = idea[:3000]
    d["lang"] = b.get("lang") or "en"
    d["ui_lang"] = b.get("ui_lang") or d["lang"]
    _comic_check_text(request, d)
    cid = ST.add_comic(u["id"], style or d.get("style") or "toon2d", d)
    c = ST.comic(cid)
    ST.event("comic_new", u["id"], {"id": cid, "panels": len(d["panels"]), "kind": kind})
    if b.get("cast", True):                  # Pip's talk sends cast=false: nothing is drawn before the user says "make it"
        try:
            _cast(cid, c, d["characters"], u)
        except HTTPException:
            pass                               # over the daily limit: the page shows the heroes without pictures
    return _comic_out(ST.comic(cid))


@app.get("/api/comics/{cid}")
def comic_one(cid: str, request: Request):
    return _comic_out(_comic_or_404(request, cid))


@app.patch("/api/comics/{cid}")
async def comic_edit(cid: str, request: Request):
    """lines, captions and the title (a tap on a line in the app); heroes keep their photos and pictures"""
    c = _comic_or_404(request, cid)
    b = await request.json()
    old = c["data"]
    d = CM.normalize({"title": b.get("title", old["title"]), "characters": b.get("characters", old["characters"]),
                      "panels": b.get("panels", old["panels"]), "kind": old.get("kind"), "pip": old.get("pip"), "style": old.get("style")})
    byid = {ch["id"]: ch for ch in old["characters"]}
    for ch in d["characters"]:
        o = byid.get(ch["id"]) or {}
        ch["photo"] = o.get("photo")                       # never from the client
        ch["portrait"] = o.get("portrait") if o.get("look") == ch["look"] else None
        if o and o.get("look") != ch["look"]:
            ST.drop_comic_role(cid, "cast:" + ch["id"])
    for k in ("idea", "lang"):
        d[k] = old.get(k, "")
    _comic_check_text(request, d)
    ST.save_comic(cid, d)
    if [(p["caption"], p["lines"]) for p in d["panels"]] != [(p.get("caption"), p.get("lines")) for p in old["panels"]]:
        for i, (p, q) in enumerate(zip(d["panels"], old["panels"])):     # new words -> that clip has to be voiced again
            if (p["caption"], p["lines"]) != (q.get("caption"), q.get("lines")):
                ST.drop_comic_role(cid, f"clip:{i}")
        ST.drop_comic_role(cid, "film")
    return _comic_out(ST.comic(cid))


@app.post("/api/comics/{cid}/cast")
async def comic_cast(cid: str, request: Request):
    """one picture for every hero that has none yet, or a new take of one hero ({"char": id})"""
    c = _comic_or_404(request, cid)
    b = await request.json()
    files = ST.comic_files(cid)
    chars = [ch for ch in c["data"]["characters"] if (ch["id"] == b.get("char")) or (not b.get("char") and not files.get("cast:" + ch["id"]))]
    return {"jobs": _cast(cid, c, chars, me(request))}


@app.post("/api/comics/{cid}/style")
async def comic_style(cid: str, request: Request):
    """another drawing style: the heroes are drawn again, pictures and clips start over"""
    c = _comic_or_404(request, cid)
    st = (await request.json()).get("style")
    if st not in CM.STYLES:
        raise HTTPException(400, "unknown style")
    ST.set_comic_style(cid, st)
    for pre in ("cast:", "panel:", "clip:", "film"):
        ST.drop_comic_prefix(cid, pre)
    for ch in c["data"]["characters"]:
        ch["portrait"] = None
    ST.save_comic(cid, c["data"])
    c = ST.comic(cid)
    _cast(cid, c, c["data"]["characters"], me(request))
    return _comic_out(ST.comic(cid))


@app.post("/api/comics/{cid}/pick")
async def comic_pick(cid: str, request: Request):
    c = _comic_or_404(request, cid)
    b = await request.json()
    files = ST.comic_files(cid)
    for ch in c["data"]["characters"]:
        if ch["id"] == b.get("char"):
            if b.get("path") not in files.get("cast:" + ch["id"], []):
                raise HTTPException(400, "pick one of the portraits")
            ch["portrait"] = b["path"]
    ST.save_comic(cid, c["data"])
    return _comic_out(ST.comic(cid))


@app.post("/api/comics/{cid}/draw")
async def comic_draw(cid: str, request: Request):
    """draw all pictures, or one again ({"panel": i}); a new picture needs a new clip"""
    c = _comic_or_404(request, cid)
    b = await request.json()
    d = _comic_out(c)["data"]
    if any(not ch.get("portrait") for ch in d["characters"]):
        raise HTTPException(400, "draw the heroes first")
    if b.get("panels") is not None:          # some pictures again (a hero got a new look); keep=true: leave them as they are
        idx = [int(i) for i in b["panels"]]
    else:
        idx = [int(b["panel"])] if b.get("panel") is not None else list(range(len(d["panels"])))
    idx = [i for i in idx if 0 <= i < len(d["panels"])]
    raw = c["data"]
    if raw.get("stale"):
        raw["stale"] = [] if b.get("keep") else [i for i in raw["stale"] if i not in idx]
        ST.save_comic(cid, raw)
    if not idx:
        return {"jobs": []}
    u = me(request)
    _limit_ok(u, len(idx))
    for i in idx:
        ST.drop_comic_role(cid, f"clip:{i}")
    ST.drop_comic_role(cid, "film")
    return {"jobs": [enqueue(dict(CM.panel_input(c["style"], d, i), _comic={"id": cid, "role": f"panel:{i}"}), u["id"]) for i in idx]}


@app.post("/api/comics/{cid}/animate")
async def comic_animate(cid: str, request: Request):
    """film: every picture comes alive with voices (or one again: {"panel": i})"""
    c = _comic_or_404(request, cid)
    b = await request.json()
    d = _comic_out(c)["data"]
    idx = [int(b["panel"])] if b.get("panel") is not None else [i for i, p in enumerate(d["panels"]) if not p["clip"]]
    idx = [i for i in idx if 0 <= i < len(d["panels"]) and d["panels"][i]["image"]]
    if not idx:
        raise HTTPException(400, "draw the pictures first")
    u = me(request)
    _limit_ok(u, len(idx))
    ST.drop_comic_role(cid, "film")
    return {"jobs": [enqueue(dict(CM.clip_input(c["style"], d, i, d.get("lang") or "en"), _comic={"id": cid, "role": f"clip:{i}"}), u["id"])
                     for i in idx]}


def _jpeg_b64(key, side=640):
    import io
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(_media(key))).convert("RGB")
    im.thumbnail((side, side))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=82)
    return base64.b64encode(b.getvalue()).decode()


@app.post("/api/comics/{cid}/redo")
async def comic_redo(cid: str, request: Request):
    """"redo" with a reason (Pip asked what is wrong): Claude looks at the result and the complaint and either fixes the text
    (hero look / scene / motion) or just tries again with another seed. Body: {"role": "cast:c1|panel:2|clip:2", "why": "..."}"""
    c = _comic_or_404(request, cid)
    b = await request.json()
    role, why = str(b.get("role") or ""), str(b.get("why") or "").strip()
    d = _comic_out(c)["data"]
    kind, _, key = role.partition(":")
    if kind == "cast":
        ch = next((x for x in d["characters"] if x["id"] == key), None)
        if not ch:
            raise HTTPException(404, "no such hero")
    elif kind in ("panel", "clip") and key.isdigit() and int(key) < len(d["panels"]):
        i = int(key)
        if kind == "clip" and not d["panels"][i]["image"]:
            raise HTTPException(400, "draw the picture first")
    else:
        raise HTTPException(400, "bad role")
    u = me(request)
    _limit_ok(u, 1)
    r = {"action": "reseed", "say": ""}
    if why:
        imgs = []
        try:
            if kind == "cast":
                if ch.get("portrait"):
                    imgs.append(("The current picture of this hero:", _jpeg_b64(ch["portrait"])))
                if ch.get("photo"):
                    imgs.append(("The real person's photo:", _jpeg_b64(ch["photo"])))
            elif d["panels"][i]["image"]:
                imgs.append(("The current picture:" if kind == "panel" else "The picture the clip starts from:", _jpeg_b64(d["panels"][i]["image"])))
            r = await asyncio.to_thread(CM.redo_plan, d, role, why, d.get("ui_lang") or d.get("lang") or "en", imgs)
        except Exception as e:
            print("[comic] redo plan failed:", repr(e)[:200], flush=True)
    raw = c["data"]
    if raw.get("blocked", {}).pop(role, None) is not None and raw.get("auto_done"):
        raw["auto"] = True                     # Pip made the film: join it again after this take
        raw.setdefault("auto_tries", {}).pop(role, None)
    if r["action"] == "edit" and kind == "panel" and r.get("scene"):
        raw["panels"][i]["scene"] = r["scene"]       # so a later redraw does not bring the problem back
        _comic_check_text(request, raw)
    if r["action"] == "rewrite":
        if kind == "cast" and r.get("look"):
            next(x for x in raw["characters"] if x["id"] == key)["look"] = r["look"]
        if kind == "panel" and r.get("scene"):
            raw["panels"][i]["scene"] = r["scene"]
        if kind == "clip" and r.get("motion"):
            raw["panels"][i]["motion"] = r["motion"]
        _comic_check_text(request, raw)
    ST.save_comic(cid, raw)
    ST.event("comic_redo", u["id"], {"id": cid, "role": role, "why": bool(why), "action": r["action"]})
    c = ST.comic(cid)
    d = _comic_out(c)["data"]
    if r["action"] == "edit":                   # change one thing on the current picture, keep the rest
        src = ch.get("portrait") if kind == "cast" else d["panels"][i]["image"]
        if kind == "panel":
            ST.drop_comic_role(cid, f"clip:{i}")
        ST.drop_comic_role(cid, "film")
        inp = dict(CM.edit_input(src, r["edit"]), _comic={"id": cid, "role": role})   # keep_size: same frame as before
        jobs = [enqueue(inp, u["id"])]
    elif kind == "cast":
        jobs = _cast(cid, c, [x for x in d["characters"] if x["id"] == key], u)
    elif kind == "panel":
        ST.drop_comic_role(cid, f"clip:{i}")
        ST.drop_comic_role(cid, "film")
        jobs = [enqueue(dict(CM.panel_input(c["style"], d, i), _comic={"id": cid, "role": role}), u["id"])]
    else:
        ST.drop_comic_role(cid, "film")
        jobs = [enqueue(dict(CM.clip_input(c["style"], d, i, d.get("lang") or "en"), _comic={"id": cid, "role": role}), u["id"])]
    return {"say": r["say"], "action": r["action"], "jobs": jobs}


@app.post("/api/comics/{cid}/fix")
async def comic_fix(cid: str, request: Request):
    """after the safety check removed a result: {"role", "mode": "fix" (take Pip's rewrite) | "again" (same text, new seed)}.
    If Pip was making the whole film, he carries on to the end afterwards."""
    c = _comic_or_404(request, cid)
    b = await request.json()
    role, mode = str(b.get("role") or ""), str(b.get("mode") or "fix")
    raw = c["data"]
    bl = raw.get("blocked", {}).get(role)
    if not bl:
        raise HTTPException(404, "nothing to fix here")
    u = me(request)
    _limit_ok(u, 1)
    kind, _, key = role.partition(":")
    fix = bl.get("fix") or {}
    if mode == "fix" and fix.get("action") == "rewrite":
        if kind == "cast" and fix.get("look"):
            next(x for x in raw["characters"] if x["id"] == key)["look"] = fix["look"]
        if kind == "panel" and fix.get("scene"):
            raw["panels"][int(key)]["scene"] = fix["scene"]
        if kind == "clip" and fix.get("motion"):
            raw["panels"][int(key)]["motion"] = fix["motion"]
        _comic_check_text(request, raw)
    raw["blocked"].pop(role)
    raw.setdefault("auto_tries", {}).pop(role, None)
    if raw.get("auto_done") or raw.get("auto"):
        raw["auto"] = True                     # finish the film after this take
    ST.save_comic(cid, raw)
    ST.event("comic_fix", u["id"], {"id": cid, "role": role, "mode": mode})
    c = ST.comic(cid)
    d = _comic_out(c)["data"]
    for r in ["film"] + [f"sub:{k}" for k in d.get("subs", {})]:
        ST.drop_comic_role(cid, r)                # the film (and its subtitles) is joined again with the new take
    if kind == "cast":
        jobs = _cast(cid, c, [x for x in d["characters"] if x["id"] == key], u)
    elif kind == "panel":
        jobs = [enqueue(dict(CM.panel_input(c["style"], d, int(key)), _comic={"id": cid, "role": role}), u["id"])]
    else:
        jobs = [enqueue(dict(CM.clip_input(c["style"], d, int(key), d.get("lang") or "en"), _comic={"id": cid, "role": role}), u["id"])]
    return {"jobs": jobs, "comic": _comic_out(ST.comic(cid))}


SUBS_LOCK = threading.Lock()


def _subs_python():
    """faster-whisper lives in the image; on an older image a dev venv may have it"""
    import importlib.util
    if stub.ON or importlib.util.find_spec("faster_whisper"):
        return sys.executable
    for p in ("/tmp/ttsenv/bin/python", "/workspace/zc/venv/bin/python"):
        if os.path.exists(p):
            return p
    raise HTTPException(503, "subtitles are not set up on this server yet")


@app.post("/api/comics/{cid}/subs")
async def comic_subs(cid: str, request: Request):
    """subtitles in any language burned into a copy of the finished film (~20-40 s, no video generation). Body: {"lang": "en"}"""
    c = _comic_or_404(request, cid)
    lang = str((await request.json()).get("lang") or "")
    import subs as SB
    if lang not in SB.LANGS:
        raise HTTPException(400, "unknown language")
    files = ST.comic_files(cid)
    if not files.get("film"):
        raise HTTPException(400, "put the film together first")
    u = me(request)
    py = _subs_python()

    def run():
        with SUBS_LOCK:                                    # one at a time: it uses the GPU next to the generations
            r = subprocess.run([py, "-u", os.path.join(APP_DIR, "subs.py"), cid, lang], capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            print("[subs]", r.stdout[-800:], r.stderr[-1500:], flush=True)
            raise HTTPException(500, "subtitles failed, try again")
        return f"video/film/{cid}_sub_{lang}.mp4"
    key = await asyncio.to_thread(run)
    ST.add_file(key, u["id"], None, "video")
    ST.drop_comic_role(cid, f"sub:{lang}")
    ST.add_comic_file(key, cid, f"sub:{lang}")
    ST.event("comic_subs", u["id"], {"id": cid, "lang": lang})
    return {"path": key, "lang": lang}


@app.post("/api/comics/{cid}/auto")
async def comic_auto(cid: str, request: Request):
    """"make it" from Pip's chat: the server draws the heroes, the pictures, voices the scenes and joins the film by itself"""
    c = _comic_or_404(request, cid)
    d = c["data"]
    u = me(request)
    n = len(d["panels"])
    _limit_ok(u, len(d["characters"]) + n * (2 if d.get("kind") in ("film", "us") else 1))
    d["auto"], d["auto_tries"] = True, {}
    ST.save_comic(cid, d)
    ST.event("comic_auto", u["id"], {"id": cid, "panels": n})
    await asyncio.to_thread(_comic_auto_step, ST.comic(cid), "")
    return _comic_out(ST.comic(cid))


@app.post("/api/comics/{cid}/film")
async def comic_film(cid: str, request: Request):
    """join the clips (with their sound) into one film"""
    c = _comic_or_404(request, cid)
    d = _comic_out(c)["data"]
    clips = [p["clip"] for p in d["panels"]]
    if not clips or not all(clips):
        raise HTTPException(400, "some scenes are not ready yet")
    key = f"video/film/{cid}_{int(time.time())}.mp4"
    try:
        await asyncio.to_thread(_montage, [_media(k) for k in clips], os.path.join(OUT, key), False, True)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"could not join the clips: {e.__class__.__name__}")
    ST.add_file(key, c["user_id"], None, "video")
    ST.add_comic_file(key, cid, "film")
    return _comic_out(ST.comic(cid))


@app.post("/api/comics/{cid}/final")
async def comic_final(cid: str, request: Request):
    """the finished comic as one picture, put together on the server from its (already checked) pictures;
    kept as a work of its own (gallery, My works)"""
    c = _comic_or_404(request, cid)
    d = _comic_out(c)["data"]
    if not any(p["image"] for p in d["panels"]):
        raise HTTPException(400, "no pictures yet")
    key = f"image/comic/{cid}_{int(time.time())}.png"
    try:
        await asyncio.to_thread(CM.compose, d, OUT, os.path.join(OUT, key))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"could not put the comic together: {e.__class__.__name__}")
    for old in ST.comic_files(cid).get("final", []):
        ST.delete_file(old)
    ST.drop_comic_role(cid, "final")
    ST.add_file(key, c["user_id"], None, "image")
    ST.add_comic_file(key, cid, "final")
    return {"path": key}


@app.delete("/api/comics/{cid}")
def comic_delete(cid: str, request: Request):
    _comic_or_404(request, cid)
    ST.delete_comic(cid)
    return {"ok": True}


# ------------------------------------------------------------------ 18+: heroines ("Meet someone", phase 1)
def _adult(request):
    u = me(request)
    if u["role"] != "admin" and not ST.user_flag(u["id"], "adult_ok"):
        raise HTTPException(403, "confirm that you are 18+ first")
    return u


def _hero_or_404(request, hid):
    h = ST.heroine(hid)
    u = me(request)
    if not h or (h["owner_id"] and h["owner_id"] != u["id"] and u["role"] != "admin"):
        raise HTTPException(404)
    return h


def _can_edit_hero(request, h):
    u = me(request)
    return h["owner_id"] == u["id"] or (u["role"] == "admin" and not h["owner_id"])


def _limit_ok(u, n=1):
    if u["role"] != "admin" and ST.jobs_last_24h(u["id"]) + n > u["daily_limit"]:
        ST.event("limit_hit", u["id"])
        raise HTTPException(429, f"Daily limit reached ({u['daily_limit']} per 24 h). Please try again later.")


def _hero_out(h, uid):
    return {k: h.get(k) for k in ("id", "name", "age", "style", "vibe", "story", "tags", "anchor", "items", "last_used")} | \
        {"mine": h.get("owner_id") == uid, "catalog": not h.get("owner_id")}


@app.post("/api/adult/ok")
def adult_ok(request: Request):
    u = me(request)
    if not ST.user_flag(u["id"], "adult_ok"):
        ST.user_flag(u["id"], "adult_ok", time.time())
        ST.event("adult_ok", u["id"])
    return {"ok": True}


@app.get("/api/heroines")
def heroines_list(request: Request):
    u = _adult(request)
    return [_hero_out(h, u["id"]) for h in ST.heroines_for(u["id"])]


@app.get("/api/heroines/{hid}")
def heroine_one(hid: str, request: Request):
    u = _adult(request)
    h = _hero_or_404(request, hid)
    d = _hero_out(h, u["id"])
    d["can_edit"] = _can_edit_hero(request, h)
    d["items"] = [{"path": i["key"], "ask": i["ask"], "type": "video" if i["key"].lower().endswith((".mp4", ".webm")) else "image"}
                  for i in ST.hero_items(hid, u["id"])]
    d["candidates"] = ST.candidates(hid) if d["can_edit"] else []
    d["jobs"] = [k for k in ORDER if JOBS[k]["status"] in ("queued", "running") and JOBS[k].get("user") == u["id"]
                 and (JOBS[k]["input"].get("_hero") or {}).get("id") == hid]
    return d


@app.post("/api/heroines")
async def heroine_create(request: Request):
    u = _adult(request)
    b = await request.json()
    look = AD.look_from_form(b)
    name = (b.get("name") or "").strip()[:30]
    try:
        age = int(b.get("age") or 0)
    except ValueError:
        age = 0
    if not name or not look:
        raise HTTPException(400, "name and appearance are needed")
    if age < AD.MIN_AGE:
        raise HTTPException(400, f"heroines are {AD.MIN_AGE} or older")
    if b.get("style") not in AD.STYLES:
        raise HTTPException(400, "unknown style")
    if H.prompt_violation(look) or H.prompt_violation(name):
        ST.event("prompt_refused", u["id"], {"where": "heroine"})
        raise HTTPException(400, "Refused: content involving minors is not allowed")
    _limit_ok(u, 4)
    catalog = bool(b.get("catalog")) and u["role"] == "admin"
    hid = ST.add_heroine(None if catalog else u["id"], name, age, b["style"], look, vibe=(b.get("vibe") or "")[:20])
    ST.event("heroine_new", u["id"], {"id": hid, "style": b["style"]})
    h = ST.heroine(hid)
    jobs = [enqueue(dict(inp, _hero={"id": hid, "cand": True}, _adult=True), u["id"]) for inp in AD.portrait_inputs(h)]
    return {"id": hid, "jobs": jobs}


@app.post("/api/heroines/{hid}/portraits")
def heroine_portraits(hid: str, request: Request):
    u = _adult(request)
    h = _hero_or_404(request, hid)
    if not _can_edit_hero(request, h):
        raise HTTPException(403)
    _limit_ok(u, 4)
    return {"jobs": [enqueue(dict(inp, _hero={"id": hid, "cand": True}, _adult=True), u["id"]) for inp in AD.portrait_inputs(h)]}


@app.post("/api/heroines/{hid}/anchor")
async def heroine_anchor(hid: str, request: Request):
    _adult(request)
    h = _hero_or_404(request, hid)
    if not _can_edit_hero(request, h):
        raise HTTPException(403)
    key = (await request.json()).get("path")
    if key not in ST.candidates(hid):
        raise HTTPException(400, "pick one of her portraits")
    ST.update_heroine(hid, anchor=key)
    return {"ok": True}


@app.delete("/api/heroines/{hid}")
def heroine_delete(hid: str, request: Request):
    _adult(request)
    h = _hero_or_404(request, hid)
    if not _can_edit_hero(request, h):
        raise HTTPException(403)
    ST.delete_heroine(hid)
    return {"ok": True}


@app.post("/api/heroines/{hid}/ask")
async def heroine_ask(hid: str, request: Request):
    u = _adult(request)
    h = _hero_or_404(request, hid)
    b = await request.json()
    opt = b.get("opt") or {}
    if H.prompt_violation(opt.get("place_text")):
        ST.event("prompt_refused", u["id"], {"where": "ask"})
        raise HTTPException(400, "Refused: content involving minors is not allowed")
    try:
        first, then = AD.ask_inputs(h, b.get("ask"), opt)
    except ValueError as e:
        raise HTTPException(400, str(e))
    _limit_ok(u, 2 if then else 1)
    meta = {"id": hid, "ask": b.get("ask")}
    first = dict(first, _hero=meta, _adult=True)
    if then:
        first["_then"] = then
    ST.event("heroine_ask", u["id"], {"id": hid, "ask": b.get("ask")})
    return {"id": enqueue(first, u["id"])}


@app.get("/api/models")
def models():
    return H.models_info()


def enqueue(inp, uid):
    jid = uuid.uuid4().hex[:12]
    with LOCK:
        JOBS[jid] = {"id": jid, "status": "queued", "input": inp, "created": time.time(), "user": uid}
        ORDER.append(jid)
    ST.add_job(jid, uid, inp.get("family"), "queued", JOBS[jid]["created"])
    Q.put(jid)
    _cache_want()
    return jid


def _cache_want():
    """tell the model-cache copier which families the queue needs, the running one first (it copies those next)"""
    try:
        run = [JOBS[k]["input"].get("family") for k in ORDER if JOBS[k]["status"] == "running"]
        que = [JOBS[k]["input"].get("family") for k in ORDER if JOBS[k]["status"] == "queued"]
        uses = {"gif": ["qwen_image21", "wan22_i2v"]}      # pipelines made of other families' models
        fams = list(dict.fromkeys(g for f in run + que if f for g in uses.get(f, [f])))
        json.dump(fams, open(os.path.join(P.LOGS, "cache_want.json"), "w"))
    except Exception:
        pass


@app.post("/api/generate")
async def generate(request: Request):
    inp = await request.json()
    for k in ("out_prefix", "_project", "_hero", "_then", "_adult", "_comic", "_real", "_story"):   # internal keys, set only by the server
        inp.pop(k, None)
    if inp.get("family") not in H.models_info()["families"]:
        raise HTTPException(400, "unknown family")
    imgs = inp.get("images") or []
    for it in imgs:
        if "path" not in it or not can_file(request, it["path"]):
            raise HTTPException(403, "you can only use your own pictures")
    if any(ST.file_is_adult(it["path"]) for it in imgs):
        # pictures from the 18+ section stay there; the one exception is the owner's studio (Ivan, 29 Nov 2026):
        # the job then counts as 18+ — 18+ prompt rules, the age check on the output, results only under adult/
        if not is_admin(request):
            raise HTTPException(403, "pictures from the 18+ section stay there")
        if any(ST.is_upload(it["path"]) for it in imgs):
            raise HTTPException(403, "an 18+ picture can't be mixed with real photos")
        inp["_adult"] = True
    v = H.prompt_violation(inp.get("prompt"), inp.get("family") in H.SFW_FAMILIES and not inp.get("_adult"))
    if v:
        ST.event("prompt_refused", me(request)["id"], {"family": inp.get("family")})
        raise HTTPException(400, "Prompt refused: content involving minors is not allowed")
    for it in imgs:
        if ST.is_upload(it["path"]):
            inp["_real"] = True
    if inp.get("_real"):          # a real photo: everyday models only, no LoRAs, no sexual words (handler re-checks)
        if inp["family"] not in H.REAL_FAMILIES:
            raise HTTPException(403, "uploaded photos can only be used in the photo recipes")
        if H._SEXUAL.search(inp.get("prompt") or ""):
            ST.event("prompt_refused", me(request)["id"], {"family": inp.get("family"), "real": True})
            raise HTTPException(400, "Prompt refused for a real photo")
        inp["loras"] = {}
    u = me(request)
    if u["role"] != "admin" and ST.jobs_last_24h(u["id"]) >= u["daily_limit"]:
        ST.event("limit_hit", u["id"])
        raise HTTPException(429, f"Daily limit reached ({u['daily_limit']} per 24 h). Please try again later.")
    return {"id": enqueue(inp, u["id"])}


def _cancel(job):
    if job["status"] == "queued":
        job.update(status="cancelled", finished=time.time())
        _save(job)
        return True
    if job["status"] == "running":
        job["cancel"] = True           # the worker interrupts ComfyUI and marks it cancelled
        return True
    return False


@app.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: str, request: Request):
    job = JOBS.get(jid)
    if not job or not can_job(request, job):
        raise HTTPException(404, "no such job")
    with LOCK:
        if not _cancel(job):
            raise HTTPException(409, f"job is already {job['status']}")
    return {"ok": True}


@app.post("/api/jobs/cancel_queued")
def cancel_queued(request: Request):
    with LOCK:
        n = sum(_cancel(j) for j in list(JOBS.values()) if j["status"] == "queued" and can_job(request, j))
    return {"cancelled": n}


@app.get("/api/jobs")
def jobs(request: Request, all: int = 0):
    """your own jobs; the admin page asks for everybody's (all=1)"""
    now = time.time()
    out = []
    mine = (lambda j: True) if (all and is_admin(request)) else \
        (lambda j: j.get("user") == me(request)["id"] and not j["input"].get("_adult"))   # 18+ jobs show on the heroine page
    active = [k for k in ORDER if JOBS[k]["status"] in ("queued", "running") and mine(JOBS[k])]
    recent = [k for k in ORDER if JOBS[k]["status"] not in ("queued", "running") and mine(JOBS[k])][-30:]
    qpos = {k: n + 1 for n, k in enumerate(k for k in ORDER if JOBS[k]["status"] == "queued")}
    for jid in reversed(sorted(set(active + recent), key=ORDER.index)):
        j = JOBS[jid]
        d = {k: j.get(k) for k in ("id", "status", "error", "note", "progress", "cancel")}
        d["family"] = j["input"].get("family")
        pj = j["input"].get("_project")
        if pj:
            d["label"] = f"{pj['slug']} · {PJ.cname(pj['i'], pj['v'])}"
        d["prompt"] = (j["input"].get("prompt") or "")[:120]
        d["queue_pos"] = qpos.get(jid)
        t0 = j.get("started") or j["created"]
        d["secs"] = round((j.get("finished") or now) - t0)
        if j.get("result"):
            d["outputs"] = [{"path": o["path"], "type": o["type"]} for o in j["result"].get("outputs", [])]
            d["seed"] = j["result"].get("seed")
        out.append(d)
    return out


@app.get("/api/gallery")
def gallery(request: Request, limit: int = 120, kind: str = "", all: int = 0):
    if not (all and is_admin(request)):          # your own results, newest first; never the 18+ section
        out = []
        for r in ST.files_of(me(request)["id"], kind, limit):
            p = os.path.join(OUT, r["key"])
            try:
                out.append({"path": r["key"], "type": r["kind"] or "image", "mtime": int(os.path.getmtime(p))})
            except OSError:
                continue
        return out
    items = []
    for root, dirs, files in os.walk(OUT):
        dirs[:] = [x for x in dirs if not x.startswith(".")]      # skip .ipynb_checkpoints etc.
        if root == OUT and "projects" in dirs:                    # projects have their own page
            dirs.remove("projects")
        for f in files:
            if f.lower().endswith(MEDIA):
                p = os.path.join(root, f)
                try:
                    m = os.path.getmtime(p)
                except OSError:
                    continue
                rel = os.path.relpath(p, OUT)
                t = "video" if f.lower().endswith((".mp4", ".webm", ".mov")) or "/video/" in "/" + rel else "image"
                if f.lower().endswith((".webp", ".gif")) and rel.startswith("video"):
                    t = "video_anim"
                items.append((m, rel, t))
    items.sort(reverse=True)
    if kind:
        items = [i for i in items if i[2].startswith(kind)]
    return [{"path": r, "type": t, "mtime": int(m)} for m, r, t in items[:limit]]


def _media(path):
    p = os.path.realpath(os.path.join(OUT, path))
    if not p.startswith(OUT + os.sep) or not os.path.isfile(p):
        raise HTTPException(404)
    return p


@app.get("/files/{path:path}")
def files(path: str, request: Request, dl: int = 0):
    if not can_file(request, path):
        raise HTTPException(404)
    p = _media(path)
    h = {"Cache-Control": "private, max-age=86400"}
    if dl:
        h["Content-Disposition"] = f'attachment; filename="{os.path.basename(p)}"'
    return FileResponse(p, media_type=mimetypes.guess_type(p)[0] or "application/octet-stream", headers=h)


THUMBS = os.environ.get("ZC_THUMBS", "/root/zcthumbs")
THUMB_PX = 360


@app.get("/thumb/{path:path}")
def thumb(path: str, request: Request):
    """Small JPEG preview for the gallery (a frame for videos). Cached on local disk, rebuilt if the file changes.
    Phones would otherwise download and decode every full PNG / MP4 in the grid."""
    import subprocess
    from PIL import Image
    if not can_file(request, path):
        raise HTTPException(404)
    p = _media(path)
    t = os.path.join(THUMBS, os.path.relpath(p, OUT)) + ".jpg"
    if not (os.path.exists(t) and os.path.getmtime(t) >= os.path.getmtime(p)):
        os.makedirs(os.path.dirname(t), exist_ok=True)
        tmp = t + ".tmp.jpg"
        try:
            if p.lower().endswith((".mp4", ".webm", ".mov")):
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "0.5", "-i", p, "-frames:v", "1",
                                "-vf", f"scale={THUMB_PX}:-2", "-q:v", "5", tmp], check=True, timeout=60)
            else:
                im = Image.open(p)
                im.seek(0)
                im = im.convert("RGB")
                im.thumbnail((THUMB_PX, THUMB_PX * 2))
                im.save(tmp, "JPEG", quality=80)
            os.replace(tmp, t)
        except Exception:
            raise HTTPException(404)
    return FileResponse(t, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=604800"})


@app.delete("/api/files/{path:path}")
def delete_file(path: str, request: Request):
    """Permanently delete a result (the UI asks for a second tap first)."""
    if path.startswith("projects/"):
        raise HTTPException(403, "project files are managed on the project page")
    if not can_file(request, path):
        raise HTTPException(404)
    p = os.path.realpath(os.path.join(OUT, path))
    if not p.startswith(OUT + os.sep) or not os.path.isfile(p) or not p.lower().endswith(MEDIA):
        raise HTTPException(404)
    os.remove(p)
    ST.delete_file(path)
    with open(JOBS_LOG, "a") as f:
        f.write(json.dumps({"deleted": path, "ts": time.time()}) + "\n")
    return {"ok": True}


# ------------------------------------------------------------------ Create Movie projects
def _pj(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except PJ.ProjectError as e:
        raise HTTPException(400, str(e))


@app.get("/ui/movie.js")
def movie_js():
    return Response(open(f"{APP_DIR}/ui/movie.js", encoding="utf-8").read(), media_type="application/javascript")


@app.get("/api/projects")
def projects_list(request: Request):
    ps = PJ.list_projects()
    if is_admin(request):
        return ps
    own = ST.projects_of(me(request)["id"])
    return [p for p in ps if p["slug"] in own]


@app.post("/api/projects")
async def projects_create(request: Request):
    slug = _pj(PJ.create, (await request.json()).get("title"))
    ST.add_project(slug, me(request)["id"])
    return {"slug": slug}


@app.get("/api/projects/{slug}")
def project_get(slug: str):
    return _pj(PJ.state, slug, sorted(JOBS.values(), key=lambda j: j.get("created") or 0))


@app.delete("/api/projects/{slug}")
def project_delete(slug: str):
    if any((j["input"].get("_project") or {}).get("slug") == slug and j["status"] in ("queued", "running")
           for j in JOBS.values()):
        raise HTTPException(400, "the project still has clips in the queue")
    _pj(PJ.delete_project, slug)
    ST.drop_project(slug)
    return {"ok": True}


@app.post("/api/projects/{slug}/refs")
async def project_add_ref(slug: str, request: Request):
    b = await request.json()
    if not can_file(request, b.get("path") or ""):
        raise HTTPException(403, "you can only use your own pictures")
    if ST.file_is_adult(b.get("path") or ""):
        raise HTTPException(403, "pictures from the 18+ section stay there")
    if ST.is_upload(b.get("path") or ""):
        raise HTTPException(403, "uploaded photos can only be used in the photo recipes")
    return {"name": _pj(PJ.add_ref, slug, b.get("name"), b.get("path"), b.get("desc", ""))}


@app.patch("/api/projects/{slug}/refs/{name}")
async def project_ref_desc(slug: str, name: str, request: Request):
    _pj(PJ.set_ref_desc, slug, name, (await request.json()).get("desc", ""))
    return {"ok": True}


@app.delete("/api/projects/{slug}/refs/{name}")
def project_del_ref(slug: str, name: str):
    _pj(PJ.delete_ref, slug, name)
    return {"ok": True}


@app.put("/api/projects/{slug}/plan")
async def project_plan(slug: str, request: Request):
    b = await request.json()
    return {"warnings": _pj(PJ.save_plan, slug, b.get("plan"), H.prompt_violation)}


def _active(slug):
    return {(j["input"]["_project"]["i"], j["input"]["_project"]["v"]) for j in JOBS.values()
            if (j["input"].get("_project") or {}).get("slug") == slug and j["status"] in ("queued", "running")}


@app.post("/api/projects/{slug}/generate")
def project_generate(slug: str, request: Request):
    """queue every clip variant that is not on disk and not already queued: 000_1..000_N, 001_1, ..."""
    p, m = _pj(PJ.plan, slug), _pj(PJ.meta, slug)
    if not p:
        raise HTTPException(400, "upload the JSON plan first")
    files, busy = PJ.clip_files(slug), _active(slug)
    todo = [(i, v) for i in range(len(p["clips"])) for v in range(1, p["variants"] + 1)
            if (i, v) not in files and (i, v) not in busy]
    inputs = [_pj(PJ.job_input, slug, i, v, p, m) for i, v in todo]      # validate all before queueing any
    for inp in inputs:
        enqueue(inp, me(request)["id"])
    return {"queued": len(inputs)}


@app.post("/api/projects/{slug}/clips/{i}/{v}/regenerate")
def project_regen(slug: str, i: int, v: int, request: Request):
    if (i, v) in _active(slug):
        raise HTTPException(400, "this clip is already in the queue")
    inp = _pj(PJ.job_input, slug, i, v)
    inp.pop("seed", None)                         # a new take: always a fresh random seed
    return {"id": enqueue(inp, me(request)["id"])}


@app.delete("/api/projects/{slug}/clips/{i}/{v}")
def project_del_clip(slug: str, i: int, v: int):
    _pj(PJ.delete_clip, slug, i, v)
    return {"ok": True}


@app.post("/api/projects/{slug}/select/{i}/{v}")
def project_select(slug: str, i: int, v: int):
    return {"selection": _pj(PJ.select, slug, i, v)}


@app.post("/api/projects/{slug}/montage")
async def project_montage(slug: str, request: Request):
    b = await request.json()
    if b.get("custom"):
        return _pj(PJ.montage, slug, custom=True)
    return _pj(PJ.montage, slug, variant=int(b.get("variant") or 1), fallback=bool(b.get("fallback")))


@app.delete("/api/projects/{slug}/movies/{name}")
def project_del_movie(slug: str, name: str):
    _pj(PJ.delete_movie, slug, name)
    return {"ok": True}


@app.get("/api/projects/{slug}/export")
def project_export(slug: str):
    data = _pj(PJ.export_zip, slug)
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{slug}-for-llm.zip"'})


@app.get("/api/status")
def status():
    import zc_client as zc
    try:
        st = zc._req("/system_stats")
        dev = (st.get("devices") or [{}])[0]
        gpu = {"name": dev.get("name"), "vram_free_gb": round((dev.get("vram_free") or 0) / 2**30, 1),
               "vram_total_gb": round((dev.get("vram_total") or 0) / 2**30, 1)}
    except Exception as e:
        gpu = {"error": str(e)[:100]}
    return {"thumbs": True, "gpu": gpu, "queued": sum(1 for j in JOBS.values() if j["status"] == "queued"),
            "running": sum(1 for j in JOBS.values() if j["status"] == "running"), "mode": P.MODE}


if __name__ == "__main__":
    import uvicorn
    print(f"[ui] testers sign in with invitation links made on /admin; the admin password is in "
          f"{P.STATE}/admin_password.txt (or $ZC_ADMIN_PASSWORD)", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("ZC_UI_PORT", "8000")), log_level="warning")
