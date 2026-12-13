"""Run story-clip trials one after another (used for example cards). usage: python3 tools/story_batch.py jobs.json"""
import json, sys, time, traceback, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gif

jobs = json.load(open(sys.argv[1]))
for j in jobs:
    t = time.time()
    try:
        outs, info = gif.make_story(j, "story_" + j["id"], progress=None)
        print(json.dumps({"id": j["id"], "ok": outs, "secs": info["secs"], "wall": round(time.time() - t), "removed": info["removed"]}), flush=True)
    except Exception as e:
        print(json.dumps({"id": j["id"], "err": str(e)[:300], "tb": traceback.format_exc()[-600:]}), flush=True)
print("DONE", flush=True)
