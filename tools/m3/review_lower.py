"""One contact sheet of every record's crop with the model's answer and the label, wrong lower colours first.
  python3 review_lower.py runs/L19_crops streams/test_01.gt.json streams/labels.json
Writes <run>/lower_review.jpg and prints, for each record, whether the box touches the bottom of the frame."""
import json, sys
import cv2, numpy as np
sys.path.insert(0, ".")
from harness.scoring import build_visits
run, gtp, labp = sys.argv[1:4]
ev = [json.loads(l) for l in open(f"{run}/events.jsonl")]
labels = json.load(open(labp))
visits = build_visits(json.load(open(gtp))["entries"])
box = {e["frame_id"]: e.get("bbox") for e in ev if e["ev"] == "gate" and e.get("passed")}
seen, tiles, rows = set(), [], []
for r in sorted([e for e in ev if e["ev"] == "record" and e.get("person")], key=lambda r: r["post_wall_ts"]):
    ts = r["frame_media_ts"]
    c = [v for v in visits if v["start_s"] - 1 <= ts <= v["end_s"] + 1]
    if not c: continue
    v = min(c, key=lambda v: abs(ts - v["start_s"]))
    if v["visit_id"] in seen: continue
    seen.add(v["visit_id"])
    lab = labels.get(f"{v['subject_id']}_{v['portal']}" if v.get("portal") else str(v["subject_id"]), {})
    p, b = r["person"], box.get(r["frame_id"])
    bottom = b is not None and b[3] >= 600 - 4          # box reaches the bottom edge of the 800x600 frame
    ok = p.get("lower_color") == lab.get("lower_color")
    rows.append((ok, r["frame_id"], v["subject_id"], p.get("lower_color"), lab.get("lower_color"), bottom,
                 None if b is None else round((b[3] - b[1]) / 600, 2)))
rows.sort(key=lambda x: x[0])
print("frame   subject  said     label    legs cut by frame edge   box height/frame")
for ok, fid, sid, said, truth, bottom, hgt in rows:
    print(f"{fid:6d}  {sid:7}  {str(said):8} {str(truth):8} {'YES' if bottom else 'no':24} {hgt}   {'ok' if ok else 'WRONG'}")
    img = cv2.imread(f"{run}/crops/{fid:06d}.jpg")
    if img is None: continue
    img = cv2.resize(img, (int(img.shape[1] * 260 / img.shape[0]), 260))
    t = np.full((300, max(img.shape[1], 200), 3), 255, np.uint8); t[:260, :img.shape[1]] = img
    cv2.putText(t, f"{sid} said {said} / {truth}", (3, 285), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 120, 0) if ok else (0, 0, 220), 1)
    tiles.append(t)
if tiles:
    w = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for t in tiles]
    rws = [np.hstack(tiles[i:i + 6] + [np.full_like(tiles[0], 255)] * (6 - len(tiles[i:i + 6]))) for i in range(0, len(tiles), 6)]
    cv2.imwrite(f"{run}/lower_review.jpg", np.vstack(rws))
    print("wrote", f"{run}/lower_review.jpg")
