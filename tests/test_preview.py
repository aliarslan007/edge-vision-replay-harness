"""Dashboard live preview tests (laptop, stub VLM, no model).   Run:  python tests/test_preview.py"""
import json
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from harness import PreviewBuffer, read_log
from harness.preview import gate_text
from make_synthetic import make
import run_replay as cli

TMP = Path(tempfile.mkdtemp(prefix="a2prev_"))
STREAM = make(str(TMP / "synthetic"), duration=60.0)
MP4, GTP, LABP = str(STREAM.with_suffix(".mp4")), str(STREAM.with_suffix(".gt.json")), str(STREAM.with_suffix(".labels.json"))
BASE = ["--source", MP4, "--gt", GTP, "--labels", LABP, "--pipeline", "stub", "--service-s", "0.2", "--capacity", "2",
        "--drop-policy", "drop_oldest", "--oracle-gate", "--sample-fps", "4", "--speed", "4"]


def _frame(fid, t, w=640, h=480, color=(30, 30, 30)):
    return SimpleNamespace(frame_id=fid, media_ts=t, image=np.full((h, w, 3), color, np.uint8))


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _decode(b):
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)


def test_jpeg_is_downscaled_and_labelled():
    pv = PreviewBuffer()
    assert pv.jpeg() is None                                    # nothing offered yet
    pv.offer(_frame(0, 1.5, 1920, 1080))
    img = _decode(pv.jpeg())
    assert img.shape[1] == 400 and img.shape[0] == 225, img.shape
    assert img[:18].max() > 100                                  # the label bar has bright text on black


def test_trigger_frame_is_held_with_green_box_then_live_resumes():
    pv = PreviewBuffer(hold_s=0.3)
    f = _frame(7, 12.0)
    pv.offer(f)
    pv.gate(f, True, {"reason": "new_track", "bbox": [200, 100, 400, 400]})
    img = _decode(pv.jpeg())
    x0, x1, ymid = int(200 * 400 / 640), int(400 * 400 / 640), int(250 * 400 / 640)
    px = img[ymid, x0 - 1:x0 + 3].reshape(-1, 3)                 # a pixel on the left edge of the box is green
    assert any(p[1] > 180 and p[0] < 120 and p[2] < 120 for p in px), px
    f2 = _frame(8, 12.25)
    pv.offer(f2); pv.gate(f2, False, {"reason": "tracking"})
    assert _decode(pv.jpeg()).tobytes() == img.tobytes()         # still the held trigger frame
    time.sleep(0.35)
    live = _decode(pv.jpeg())
    assert live[ymid, x0 - 1:x0 + 3].max() < 100                 # box gone: back to the plain live frame
    assert gate_text(False, "suppressed_same_visit") == "repeat visit, not sent" and gate_text(True, "x") == "SENT TO VLM"


def test_harness_thread_cost_is_a_pointer_assignment():
    pv = PreviewBuffer()
    f = _frame(0, 0.0, 1920, 1080)
    n = 20000
    t = time.perf_counter()
    for i in range(n):
        pv.offer(f); pv.gate(f, False, {"reason": "no_motion"})
    us = (time.perf_counter() - t) / n * 1e6
    print(f"offer+gate: {us:.2f} us per frame")
    assert us < 20, us
    pv.offer(f)
    for w, h in ((640, 480), (1920, 1080)):
        pv2 = PreviewBuffer(min_interval_s=0); pv2.offer(_frame(1, 0.0, w, h))
        pv2.jpeg(); t = time.perf_counter()
        for k in range(20):
            pv2._cache = (0.0, None, None); pv2.jpeg()
        print(f"encode {w}x{h} -> 400 px JPEG: {(time.perf_counter() - t) / 20 * 1000:.1f} ms (web thread, only while a browser is open)")


def _poll(port, stop, got):
    while not stop.is_set():
        try:
            r = urllib.request.urlopen(f"http://127.0.0.1:{port}/preview.jpg", timeout=3)
            got.append((r.status, r.read()))
        except Exception:
            pass
        time.sleep(0.5)


def _run(tag, extra):
    out = TMP / tag
    port = _free_port()
    stop, got = threading.Event(), []
    th = threading.Thread(target=_poll, args=(port, stop, got), daemon=True); th.start()
    cli.main([*BASE, "--out", str(out), "--sink", f"dashboard:{port}", *extra])
    stop.set(); th.join(2)
    m = json.loads((out / "metrics.json").read_text())
    return out, m, got


def test_dashboard_serves_preview_and_does_not_change_the_run():
    out_on, m_on, got = _run("run_on", [])
    jpgs = [b for s, b in got if s == 200 and b]
    assert len(jpgs) >= 5, len(got)
    im = _decode(jpgs[len(jpgs) // 2])
    assert im is not None and im.shape[1] == 320 and im.shape[0] == 240      # synthetic frames are 320 wide: not upscaled
    out_off, m_off, got_off = _run("run_off", ["--no-preview"])
    assert all(s == 204 for s, _ in got_off) and got_off                       # preview off: 204, no picture
    ev = lambda o: read_log(o / "events.jsonl")
    for o in (out_on, out_off):
        e = ev(o)
        end = [x for x in e if x["ev"] == "stream_end"][0]
        assert end["n_late"] == 0, end                                         # the preview adds no late frames
    n = lambda o, name: sum(1 for x in ev(o) if x["ev"] == name)
    assert n(out_on, "record") == n(out_off, "record") and n(out_on, "frame") == n(out_off, "frame")
    assert n(out_on, "drop") == n(out_off, "drop")


def test_state_reports_preview_flag():
    from harness import SinkHub
    hub = SinkHub(["dashboard:0"])
    hub2 = SinkHub(["dashboard:0"], preview=False)
    hub3 = SinkHub([])
    try:
        assert hub.state.snapshot()["preview"] is True and hub.preview is not None
        assert hub2.state.snapshot()["preview"] is False and hub2.preview is None
        assert hub3.preview is None                                            # no dashboard, no preview, no cost
        html = urllib.request.urlopen(f"http://127.0.0.1:{hub.sinks[0].port}/", timeout=5).read().decode()
        assert 'id="pv"' in html and "/preview.jpg" in html
    finally:
        hub.close(); hub2.close()


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    ok = 0
    for t in tests:
        t(); print("PASS", t.__name__); ok += 1
    print(f"\n{ok}/{len(tests)} passed   (artifacts in {TMP})")
