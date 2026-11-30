"""Run subtitles over every finished cartoon in several languages and print a quality summary (for checking robustness).

    python tools/subs_batch.py en,id,ru
"""
import json, os, sys, traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import store as ST
import subs

langs = (sys.argv[1] if len(sys.argv) > 1 else "en").split(",")
films = [r[0] for r in ST._db().execute("select id from comics order by rowid desc").fetchall() if ST.comic_files(r[0]).get("film")]
print("films:", films, flush=True)
for cid in films:
    for lang in langs:
        try:
            key, lines = subs.make(cid, lang, log=lambda *a: None)
            rep = json.load(open(os.path.join(subs.P.LOGS, f"subs_{cid}_{lang}.json")))
            print(f"OK {cid} {lang}: {rep['subtitles']} subs, re-listened {rep['relistened']} (found {rep['found_on_relisten']}), "
                  f"unheard {rep['unheard_speech']}, filled {rep.get('filled_from_screenplay', 0)}, noise {rep['dropped_as_noise']}", flush=True)
            for u in lines:
                print(f"   {u['start']:6.2f}-{u['end']:6.2f} {u['heard'][:50]!r:54} -> {u['sub']}", flush=True)
        except Exception:
            print(f"FAIL {cid} {lang}:", traceback.format_exc()[-600:], flush=True)
