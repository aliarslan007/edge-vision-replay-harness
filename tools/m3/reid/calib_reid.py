"""How well does each re-ID signature separate 'same person again' from 'a different person soon after'?
  python3 calib_reid.py streams/test_01.mp4 streams/test_01.gt.json
For every annotated pass: the largest detected person in 3 frames inside the pass -> mean signature (colour histogram
and OSNet). Then distances for same-subject repeat passes (should merge) and for different subjects within 30 s
(must stay apart). Prints both, and the threshold that separates them for OSNet."""
import json, os, sys
import cv2, numpy as np
sys.path.insert(0, ".")
from gating.detector import YoloOnnxDetector
from gating import gate as G
from gating.core import sig_distance

vid, gtp = sys.argv[1:3]
model = os.environ.get("GATE_REID_MODEL", "models/osnet_x0_25_msmt17.onnx")
det = YoloOnnxDetector(os.environ.get("GATE_ONNX", "models/yolo11n_320_int8.onnx"), conf=0.25)
cap = cv2.VideoCapture(vid); fps = cap.get(cv2.CAP_PROP_FPS) or 30
ents = sorted(json.load(open(gtp))["entries"], key=lambda e: e["start_s"])
sig = {}
for i, e in enumerate(ents):
    hs, es = [], []
    for f in np.linspace(e["start_s"], e["end_s"], 5)[1:4]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f * fps)); ok, img = cap.read()
        if not ok: continue
        boxes = det.detect(img, conf=0.25)
        if not boxes: continue
        b = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        os.environ.pop("GATE_REID_MODEL", None); h = G.signature(img, b[:4])
        os.environ["GATE_REID_MODEL"] = model; v = G.signature(img, b[:4])
        if h is not None: hs.append(h)
        if v is not None: es.append(v)
    if hs and es:
        v = np.mean(es, 0); sig[i] = (np.mean(hs, 0), v / np.linalg.norm(v))
same, diff = [], []
for i in sig:
    for j in sig:
        if j <= i: continue
        gap = ents[j]["start_s"] - ents[i]["end_s"]
        dh, de = sig_distance(sig[i][0], sig[j][0]), sig_distance(sig[i][1], sig[j][1])
        if ents[i]["subject_id"] == ents[j]["subject_id"] and gap <= 60:
            same.append((dh, de, ents[i]["subject_id"], round(gap, 1)))
        elif ents[i]["subject_id"] != ents[j]["subject_id"] and gap <= 30:
            diff.append((dh, de, f"{ents[i]['subject_id']}/{ents[j]['subject_id']}", round(gap, 1)))
print(f"passes with a signature: {len(sig)} of {len(ents)}")
for name, k in (("colour histogram", 0), ("OSNet", 1)):
    s = sorted(x[k] for x in same); d = sorted(x[k] for x in diff)
    print(f"\n{name}: same person again {[round(x, 3) for x in s]}")
    print(f"{name}: different people  smallest {[round(x, 3) for x in d[:6]]}")
    if s and d:
        print(f"  separable: {'YES' if max(s) < min(d) else 'no'}   max same {max(s):.3f}   min different {min(d):.3f}")
        if max(s) < min(d): print(f"  suggested GATE_REID = {(max(s) + min(d)) / 2:.3f}")
print("\nsame-person pairs (hist, osnet, subject, gap s):", [(round(a, 3), round(b, 3), c, g) for a, b, c, g in same])
print("closest different pairs:", sorted([(round(a, 3), round(b, 3), c, g) for a, b, c, g in diff], key=lambda x: x[1])[:5])
