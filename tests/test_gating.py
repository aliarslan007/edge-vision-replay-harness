"""Tests for the gating chain. Run:  python tests/test_gating.py   (about 1 minute)
Covers: YOLO ONNX decoding (fake model with known output), tracker/gate logic with scripted detections,
and the whole chain on the harness's synthetic stream, scored with the harness's own scorer."""
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from gating import GateConfig, GateCore, PersonGate, YoloOnnxDetector
from gating import offline as off
from gating.core import Det
from harness.schema import Frame

TMP = Path(tempfile.mkdtemp(prefix="gate_"))


class BlobDetector:
    """Test double: boxes of big foreground blobs on the flat synthetic background (ignores whole-frame changes)."""
    def __init__(self, bg=90):
        self.bg, self.last_ms = bg, 0.0
    def describe(self): return {"detector": "blob_test_double"}
    def detect(self, img, conf=0.1):
        m = (np.abs(img.astype(int) - self.bg).max(2) > 25).astype(np.uint8)
        if m.mean() > 0.5:
            return []
        n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((9, 9), np.uint8)))
        return [(float(x), float(y), float(x + w), float(y + h), 0.9) for x, y, w, h, a in st[1:] if a > 600]


def test_decode_with_fake_onnx():
    try:
        import onnx
    except ImportError:
        print("  (skipped: pip install onnx to run this one)"); return
    from onnx import TensorProto, helper
    N, nc = 2100, 80
    out = np.zeros((1, 4 + nc, N), np.float32)
    out[0, :4, 0] = [160, 160, 60, 120]; out[0, 4, 0] = 0.90       # person
    out[0, :4, 1] = [162, 162, 62, 122]; out[0, 4, 1] = 0.60       # overlapping duplicate -> removed by NMS
    out[0, :4, 2] = [60, 60, 50, 80];   out[0, 4 + 5, 2] = 0.95    # another class -> ignored
    out[0, :4, 3] = [250, 100, 40, 90]; out[0, 4, 3] = 0.20        # person below threshold
    X = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 320, 320])
    Y = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 4 + nc, N])
    C = helper.make_tensor("c", TensorProto.FLOAT, out.shape, out.flatten().tolist())
    mul = helper.make_node("ReduceMean", ["images"], ["m"], keepdims=0)
    zero = helper.make_node("Mul", ["m", "z"], ["mz"])
    add = helper.make_node("Add", ["c", "mz"], ["output0"])
    Z = helper.make_tensor("z", TensorProto.FLOAT, [], [0.0])
    g = helper.make_graph([mul, zero, add], "fake", [X], [Y], initializer=[C, Z])
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)]); model.ir_version = 8
    p = TMP / "fake_yolo.onnx"; onnx.save(model, str(p))
    det = YoloOnnxDetector(str(p), conf=0.35)
    res = det.detect(np.zeros((600, 800, 3), np.uint8))
    assert len(res) == 1, res
    x1, y1, x2, y2, s = res[0]
    # letterbox of 800x600 into 320: r = 0.4, top pad 40 -> expected box (325, 150, 475, 450)
    assert abs(x1 - 325) < 1 and abs(y1 - 150) < 1 and abs(x2 - 475) < 1 and abs(y2 - 450) < 1 and abs(s - 0.9) < 1e-4, res
    assert len(det.detect(np.zeros((600, 800, 3), np.uint8), conf=0.15)) == 2        # the 0.20 person appears at conf 0.15


def scripted(core, steps):
    """steps: list of (t, motion, [boxes]); returns list of StepResult."""
    return [core.step(t, mo, lambda b=b: [Det(x, 0.9) for x in b]) for t, mo, b in steps]


def test_core_tracking_and_single_send():
    cfg = GateConfig(conf=0.5, min_hits=2, motion_thr=0.01, min_box_area=0.001, max_lost_s=1.0)
    core = GateCore(cfg, (600, 800))
    walk = [(i * 0.5, 0.05, [(100 + 40 * i, 100, 200 + 40 * i, 400)]) for i in range(8)]     # one person walking
    res = scripted(core, walk)
    assert [r.passed for r in res].count(True) == 1 and res[1].passed, [r.reason for r in res]   # sent on 2nd hit, once
    # no motion and no active track: detector is not even run
    core2 = GateCore(cfg, (600, 800))
    r = core2.step(0.0, 0.0, lambda: (_ for _ in ()).throw(AssertionError("detector must not run")))
    assert r.reason == "no_motion" and not r.detector_ran


def test_core_visit_window_and_overlap():
    base = dict(conf=0.5, min_hits=2, motion_thr=0.0, min_box_area=0.001, max_lost_s=1.0)
    person = lambda t0: [(t0 + i * 0.5, 0.05, [(300, 100, 420, 420)]) for i in range(4)]
    gap = [(t, 0.0, []) for t in (2.0, 2.5, 3.0, 3.5)]
    seq = person(0.0) + gap + person(4.0)                                    # same spot, 2 s apart
    off_ = scripted(GateCore(GateConfig(**base), (600, 800)), seq)
    assert sum(r.passed for r in off_) == 2
    on = scripted(GateCore(GateConfig(**base, visit_window_s=4.0), (600, 800)), seq)
    assert sum(r.passed for r in on) == 1 and any(r.reason == "suppressed_time_window" for r in on)
    # two different people on screen at the same time are both sent (overlap is never one visit)
    two = [(i * 0.5, 0.05, [(50, 100, 170, 420)] + ([(500, 100, 620, 420)] if i >= 2 else [])) for i in range(8)]
    r2 = scripted(GateCore(GateConfig(**base, visit_window_s=10.0), (600, 800)), two)
    assert sum(len(r.tracks_sent) for r in r2) == 2


def test_core_reid_suppresses_only_similar():
    from gating.core import sig_distance
    a = np.concatenate([np.eye(1, 64, 3)[0], np.eye(1, 64, 5)[0]]).astype(np.float32)
    b = np.concatenate([np.eye(1, 64, 40)[0], np.eye(1, 64, 50)[0]]).astype(np.float32)
    assert sig_distance(a, a) < 1e-3 and sig_distance(a, b) > 0.9
    cfg = GateConfig(conf=0.5, min_hits=2, motion_thr=0.0, min_box_area=0.001, reid_thr=0.4, max_lost_s=1.0)
    def run(sig2):
        core, t, out = GateCore(cfg, (600, 800)), 0.0, []
        for i in range(4): out.append(core.step(i * 0.5, 0.1, lambda: [Det((300, 100, 420, 420), 0.9, a)]))
        for i in range(4): out.append(core.step(2 + i * 0.5, 0.0, lambda: []))
        for i in range(4): out.append(core.step(4 + i * 0.5, 0.1, lambda: [Det((300, 100, 420, 420), 0.9, sig2)]))
        return sum(r.passed for r in out)
    assert run(a) == 1 and run(b) == 2


def _synthetic():
    from make_synthetic import make
    stem = make(str(TMP / "syn"), write_frames=False)
    return str(stem.with_suffix(".mp4")), json.loads(stem.with_suffix(".gt.json").read_text())


def test_end_to_end_offline():
    mp4, gt = _synthetic()
    cache = off.build_cache(mp4, BlobDetector(), 4.0, verbose=False)
    plain = off.evaluate(cache, GateConfig(conf=0.5, min_box_area=0.01, motion_thr=0.003), gt)
    assert plain["recall"] == 1.0 and plain["missed"] == 0, plain
    assert plain["false_records"] == 0, plain                      # the lighting change did not trigger anything
    assert plain["duplicates"] == 1, plain                         # the repeat pass (2 s gap) is sent twice
    win = off.evaluate(cache, GateConfig(conf=0.5, min_box_area=0.01, motion_thr=0.003, visit_window_s=3.0), gt)
    assert win["recall"] == 1.0 and win["duplicates"] == 0 and win["invocations"] == 6, win
    assert win["trigger_delay_median_s"] <= 0.8, win               # sent at the 2nd detection, ~1 sampled frame late
    rows = off.sweep(cache, gt, GateConfig(min_box_area=0.01), {"conf": [0.2, 0.5, 0.95]}, verbose=False)
    assert rows[-1]["recall"] == 0.0 and rows[-1]["invocations"] == 0       # conf above every score: nothing passes
    off.plot_operating_curve(rows, "conf", TMP / "curve.png")
    assert (TMP / "curve.png").stat().st_size > 1000


def test_live_gate_and_crop():
    mp4, gt = _synthetic()
    from harness.sources import open_source
    gate = PersonGate(BlobDetector(), GateConfig(conf=0.5, min_box_area=0.01, visit_window_s=3.0), crop=True, res=128,
                      frame_shape=(240, 320), log_path=str(TMP / "gate_log.jsonl"))
    src, k, passed, shapes = open_source(mp4), 0, [], []
    while True:
        got = src.read(k / 4.0)
        if got is None:
            break
        f = Frame(k, got[1], 0.0, got[0])
        if gate(f):
            passed.append(got[1]); shapes.append(f.image.shape[:2])
        k += 1
    gate.close()
    assert len(passed) == 6, passed
    assert all(max(s) <= 128 and min(s) > 20 for s in shapes), shapes          # crops, not full frames
    st = gate.stats()
    # NOT asserted: how often the detector ran. The synthetic video has a changing timestamp, and how much of it MOG2
    # calls foreground differs between OpenCV versions. The power-saving behaviour is tested on a clean video below.
    assert st["detector_ran_frac"] > 0 and st["mean_total_ms"] < 50, st
    assert (TMP / "gate_log.jsonl").exists()


def test_crops_extraction():
    mp4, gt = _synthetic()
    from gating.crops import extract_crops
    cache = off.build_cache(mp4, BlobDetector(), 4.0, verbose=False)
    idx = extract_crops(cache, gt, GateConfig(conf=0.5, min_box_area=0.01), mp4, TMP / "crops", per_track=2)
    subs = {(i["subject_id"], i["portal"]) for i in idx if i["subject_id"]}
    assert subs == {("0001", "P1"), ("0002", "P1"), ("0003", "P1"), ("0004", "P1"), ("0005", "P1")}, subs
    assert (TMP / "crops" / "0001_P1_0.jpg").exists() and not any(i["subject_id"] is None for i in idx)


def test_time_window_trade_off():
    """A time window cannot tell 'same person again' from 'different person soon after'; re-id can."""
    mp4, gt = _synthetic()
    cache = off.build_cache(mp4, BlobDetector(), 4.0, verbose=False)
    wide = off.evaluate(cache, GateConfig(conf=0.5, min_box_area=0.01, visit_window_s=4.5), gt)
    assert wide["duplicates"] == 0 and wide["missed"] >= 1, wide       # too wide: a new person (4 s later) is swallowed
    ok = off.evaluate(cache, GateConfig(conf=0.5, min_box_area=0.01, visit_window_s=3.0), gt)
    assert ok["duplicates"] == 0 and ok["missed"] == 0, ok


def _clean_video(path, secs=24, fps=30, w=320, h=240):
    """Flat grey background, no text. One block crosses at 4-7 s and another at 14-17 s; nothing else happens."""
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(secs * fps):
        t, img = i / fps, np.full((h, w, 3), 90, np.uint8)
        for a, b in ((4, 7), (14, 17)):
            if a <= t <= b:
                x = int((t - a) / (b - a) * (w - 60)); cv2.rectangle(img, (x, 40), (x + 50, 200), (40, 40, 220), -1)
        vw.write(img)
    vw.release()
    return str(path)


def test_motion_gate_saves_detector_runs():
    """Quiet scene -> the detector must not run. Only about 6 of the 24 seconds contain a person."""
    from harness.sources import open_source
    gate = PersonGate(BlobDetector(), GateConfig(conf=0.5, min_box_area=0.01), frame_shape=(240, 320))
    src, k = open_source(_clean_video(TMP / "clean.mp4")), 0
    while (got := src.read(k / 4.0)) is not None:
        gate(Frame(k, got[1], 0.0, got[0])); k += 1
    st = gate.stats()
    assert st["passed"] == 2 and 0 < st["detector_ran_frac"] < 0.6, st


def test_make_gate_factory_and_bbox():
    """gating.chain:make_gate is what P3's --gate-spec loads. It must return (passed, {"bbox": ...}) in pixels."""
    import os
    from gating.chain import make_gate
    os.environ["GATE_DETECTOR_SPEC"] = "test_gating:BlobDetector"
    os.environ["GATE_MIN_AREA"] = "0.01"
    try:
        gate = make_gate(threshold=0.5)
    finally:
        del os.environ["GATE_DETECTOR_SPEC"]; del os.environ["GATE_MIN_AREA"]
    from harness.sources import open_source
    src, k, hits = open_source(_clean_video(TMP / "clean2.mp4")), 0, []
    while (got := src.read(k / 4.0)) is not None:
        f = Frame(k, got[1], 0.0, got[0]); out = gate(f)
        assert isinstance(out, tuple) and len(out) == 2, out
        if out[0]:
            hits.append(out[1])
        k += 1
    assert len(hits) == 2, hits
    for h in hits:
        x0, y0, x1, y1 = h["bbox"]
        assert 0 <= x0 < x1 <= 320 and 0 <= y0 < y1 <= 240 and (y1 - y0) > 100, h     # the block is 160 px tall


def test_inside_the_harness_with_scorer():
    """The real gate (harness mode) plugged into QueuedVLMPipeline, replayed by P3's harness, scored by P3's scorer."""
    mp4, gt = _synthetic()
    from harness import EventLog, StubVLM, open_source, read_log, run_replay, score
    gp = TMP / "gt.json"; gp.write_text(json.dumps(gt))
    gate = PersonGate(BlobDetector(), GateConfig(conf=0.5, min_box_area=0.01, visit_window_s=3.0), frame_shape=(240, 320),
                      return_info=True)
    def oracle(ts):
        return [{"upper_color": "unknown"} for e in gt["entries"] if e["start_s"] <= ts <= e["end_s"]]
    pipe = StubVLM(service_s=0.3, oracle=oracle, capacity=None, gate=gate)
    out = TMP / "run_gate"; out.mkdir()
    log = EventLog(out / "events.jsonl"); src = open_source(mp4)
    run_replay(src, pipe, log, sample_fps=4, speed=4, drain_timeout_s=60); log.close(); src.close()
    ev = read_log(out / "events.jsonl")
    m = score(ev, gt, None)
    assert m["entries"]["entry_recall"] == 1.0 and m["records"]["duplicates"] == 0 and m["records"]["false_records"] == 0, m["records"]
    assert m["vlm"]["calls"] == 6, m["vlm"]                                # 7 passes, the repeat pass merged: one call per visit
    assert m["gate"]["checked"] == m["frames"]["offered"], m["gate"]          # P3's harness logs one "gate" event per frame
    assert any(e.get("bbox") for e in ev if e["ev"] == "gate" and e.get("passed")), "passed frames must carry a bbox"
    assert m["frames"]["late_frames"] == 0, m["frames"]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    ok = 0
    for t in tests:
        try:
            t(); print("PASS", t.__name__); ok += 1
        except Exception as e:
            import traceback; traceback.print_exc(); print("FAIL", t.__name__, repr(e))
    print(f"{ok}/{len(tests)} passed")
    sys.exit(0 if ok == len(tests) else 1)
