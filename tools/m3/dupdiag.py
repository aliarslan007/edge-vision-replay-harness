"""Why are there duplicate / false records?  python3 dupdiag.py runs/L15 streams/test_01.gt.json [more run gt pairs...]
For each run: the box size (fraction of the 800x600 frame) of every first record, every duplicate and every false
record, and the gap between a duplicate and the first record of the same person. Ends with a suggested GATE_MIN_AREA:
just under the smallest real person, if every false record and duplicate is smaller than that."""
import json, sys
sys.path.insert(0, ".")
from harness.scoring import build_visits
W, H = 800, 600
area = lambda b: None if not b else round((b[2] - b[0]) * (b[3] - b[1]) / (W * H), 3)
firsts, bad = [], []
args = sys.argv[1:]
for run, gtp in zip(args[::2], args[1::2]):
    ev = [json.loads(l) for l in open(f"{run}/events.jsonl")]
    visits = build_visits(json.load(open(gtp))["entries"])
    box = {e["frame_id"]: e.get("bbox") for e in ev if e["ev"] == "gate" and e.get("passed")}
    recs = sorted([e for e in ev if e["ev"] == "record" and e.get("parse_ok") and e.get("person")], key=lambda r: r["post_wall_ts"])
    per = {}
    print(f"\n== {run}")
    for r in recs:
        ts = r["frame_media_ts"]
        c = [v for v in visits if v["start_s"] - 1 <= ts <= v["end_s"] + 1]
        a = area(box.get(r["frame_id"]))
        stub = all(x == "unknown" for x in r["person"].values())
        if not c:
            print(f"  FALSE  t={ts:7.1f}s  box area {a}  {'stub' if stub else r['person']}")
            bad.append(a); continue
        v = min(c, key=lambda v: 0 if v["start_s"] <= ts <= v["end_s"] else min(abs(ts - v["start_s"]), abs(ts - v["end_s"])))
        if v["visit_id"] in per:
            f = per[v["visit_id"]]
            print(f"  DUP    t={ts:7.1f}s  subject {v['subject_id']}  {ts - f['frame_media_ts']:.1f}s after its first record  box area {a}  {'stub' if stub else ''}")
            bad.append(a)
        else:
            per[v["visit_id"]] = r
            firsts.append(a)
    print(f"  first records: {len(per)}  box areas min {min([x for x in firsts if x] or [0])}")
real = [x for x in firsts if x]
badv = [x for x in bad if x is not None]
if real:
    lo = min(real)
    print(f"\nsmallest real person box: {lo}   false/dup boxes: {sorted(badv)}")
    small = [x for x in badv if x < lo]
    print(f"{len(small)} of {len(badv)} bad records are smaller than every real person")
    if small:
        print(f"suggested GATE_MIN_AREA = {round((max(small) + lo) / 2, 3)}")
