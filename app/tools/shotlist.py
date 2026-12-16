"""Run a shot list of MiniMax H3 clips (own references, own prompts) one after another.
usage: python3 tools/shotlist.py shots.json [ids...]
shot: {id, fam: h3_ref2va|h3_fl2va|qwen_image21, prompt, args: {extra template kwargs}, seconds, refs: [paths], image: path, last_image: path,
       megapixels, aspect, turbo, seed}  -> output/shots/<id>.mp4 ; prints one JSON line per shot"""
import json, os, shutil, sys, time, traceback
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import zc_client as zc, templates as T, zc_paths as P

shots = json.load(open(sys.argv[1]))
only = set(sys.argv[2:])
os.makedirs(f"{P.ROOT}/output/shots", exist_ok=True)
for s in shots:
    if only and s["id"] not in only:
        continue
    t = time.time()
    try:
        if s["fam"].startswith("h3_"):
            kw = {"prompt": s["prompt"], "seconds": s["seconds"], "megapixels": s.get("megapixels", 0.41),
                  "aspect": s.get("aspect", "16:9"), "turbo": s.get("turbo", False)}
        else:                     # stills (e.g. qwen_image21 edit of a reference): prompt + refs + args
            kw = {"prompt": s["prompt"]}
        kw.update(s.get("args", {}))
        kw["prefix"] = f"shots/{s['id']}_raw"
        if s.get("steps"):
            kw["steps"] = s["steps"]
        if s.get("image"):
            kw["image"] = zc.upload_image(s["image"])
        if s.get("last_image"):
            kw["last_image"] = zc.upload_image(s["last_image"])
        if s.get("refs"):
            kw["refs"] = [zc.upload_image(r) for r in s["refs"]]
        seed = s.get("seed") or zc.seed()
        wf = T.build(s["fam"], seed=seed, loras={}, **kw)
        kept, info = zc.run(wf, {"job": "shot_" + s["id"], "family": s["fam"], "seed": seed})
        out = None
        if kept:
            out = f"{P.ROOT}/output/shots/{s['id']}{os.path.splitext(kept[0])[1]}"
            shutil.copyfile(kept[0], out)   # copyfile: the network volume refuses copystat
        print(json.dumps({"id": s["id"], "ok": out, "seed": seed, "secs": info["secs"], "wall": round(time.time() - t),
                          "removed": info["removed"]}), flush=True)
    except Exception as e:
        print(json.dumps({"id": s["id"], "err": str(e)[:300], "tb": traceback.format_exc()[-500:]}), flush=True)
print("DONE", flush=True)
