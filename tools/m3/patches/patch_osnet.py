"""Person re-ID model in the gate: GATE_REID_MODEL=models/osnet_x0_25_msmt17.onnx replaces the colour-histogram
signature with an OSNet embedding (512-d, L2-normalised); distance becomes cosine distance (0 = same, 2 = opposite).
GATE_REID is then a cosine-distance threshold (calibrate with calib_reid.py). Off unless GATE_REID_MODEL is set.
Run once from ~/a2/m2:  python3 patch_osnet.py   (needs gating/osnet.py next to the gate files)"""
import pathlib, shutil
g = pathlib.Path("gating/gate.py"); s = g.read_text()
a = 'def signature(img: np.ndarray, box) -> Optional[np.ndarray]:\n    """Upper-body and lower-body HSV histograms of the person box (cheap appearance signature)."""\n    x1, y1, x2, y2 = [int(round(v)) for v in box]\n    crop = img[max(0, y1):y2, max(0, x1):x2]\n    if crop.shape[0] < 8 or crop.shape[1] < 4:\n        return None\n'
if "GATE_REID_MODEL" not in s:
    assert a in s, "gate.py signature() is not the expected version"
    shutil.copy(g, str(g) + ".bak_osnet")
    s = s.replace(a, a + (
        '    if __import__("os").environ.get("GATE_REID_MODEL"):   # GATE_REID_MODEL: person re-ID embedding\n'
        '        return _reid_embed(crop)\n'), 1)
    s = s.replace("def signature(img: np.ndarray, box)", '''_REID = None
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _reid_embed(crop: np.ndarray) -> np.ndarray:
    """OSNet x0.25 (MSMT17) embedding of a person crop, L2-normalised. Runs on the gate's core with one thread."""
    global _REID
    if _REID is None:
        import os, onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        _REID = ort.InferenceSession(os.environ["GATE_REID_MODEL"], so, providers=["CPUExecutionProvider"])
    x = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255.0
    x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None]
    v = _REID.run(None, {"input": np.ascontiguousarray(x)})[0][0].astype(np.float32)
    return v / max(1e-9, float(np.linalg.norm(v)))


def signature(img: np.ndarray, box)''', 1)
    g.write_text(s)
c = pathlib.Path("gating/core.py"); s = c.read_text()
b = "    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)\n"
if "cosine distance for re-ID embeddings" not in s:
    assert b in s
    shutil.copy(c, str(c) + ".bak_osnet")
    s = s.replace(b, b + ("    if a.shape[0] == 512:                          # cosine distance for re-ID embeddings\n"
                          "        return 1.0 - float(np.dot(a, b)) / max(1e-9, float(np.linalg.norm(a) * np.linalg.norm(b)))\n"), 1)
    c.write_text(s)
import gating.gate, gating.core
print("patched, imports ok")
