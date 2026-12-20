"""Start / Stop / restart buttons and per-record pictures (laptop, stub VLM, no model).   Run:  python tests/test_control.py

Each test starts the real command line (run_replay.py --control) as a subprocess and drives it through HTTP exactly like
the dashboard buttons do.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from harness import read_log
from make_synthetic import make

TMP = Path(tempfile.mkdtemp(prefix="a2ctl_"))
STREAM = make(str(TMP / "synthetic"), duration=60.0)
MP4, GTP, LABP = str(STREAM.with_suffix(".mp4")), str(STREAM.with_suffix(".gt.json")), str(STREAM.with_suffix(".labels.json"))
EMPTY = TMP / "no_videos"; EMPTY.mkdir()
VIDEO_ID = "video:" + Path(MP4).name
BASE = ["--live-source", "camera:99", "--video-dir", str(EMPTY), "--source", MP4, "--gt", GTP, "--labels", LABP, "--pipeline", "stub", "--service-s", "0.2", "--capacity", "2",
        "--drop-policy", "drop_oldest", "--oracle-gate", "--sample-fps", "4", "--speed", "4", "--res", "224"]


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class App:
    """run_replay.py --control in a subprocess + small HTTP helpers."""

    def __init__(self, extra_args, out):
        self.port = _free_port()
        self.out = Path(out)
        self.p = subprocess.Popen([sys.executable, str(ROOT / "run_replay.py"), *extra_args, "--control",
                                   "--sink", f"dashboard:{self.port}", "--out", str(self.out)],
                                  cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  env={**os.environ, "GATE_ONNX": str(TMP / "no_such_model.onnx")})
        self.url = f"http://127.0.0.1:{self.port}"
        t0 = time.time()
        while time.time() - t0 < 20:
            try:
                self.state(); return
            except Exception:
                if self.p.poll() is not None:
                    raise RuntimeError("process exited early:\n" + self.p.stdout.read())
                time.sleep(0.1)
        raise RuntimeError("dashboard did not come up")

    def state(self):
        return json.loads(urllib.request.urlopen(self.url + "/api/state", timeout=5).read())

    def post(self, path, header=True, body=None):
        hdr = {"X-A2": "1"} if header else {}
        if body is not None:
            hdr["Content-Type"] = "application/json"
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode() if body is not None else b"", method="POST", headers=hdr)
        try:
            r = urllib.request.urlopen(req, timeout=5)
            return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, e.read()

    def get(self, path):
        try:
            r = urllib.request.urlopen(self.url + path, timeout=5)
            return r.status, r.read(), r.headers.get("Content-Type")
        except urllib.error.HTTPError as e:
            return e.code, e.read(), None

    def wait_state(self, want, timeout=30):
        t0 = time.time()
        while time.time() - t0 < timeout:
            st = self.state()
            if st["control"]["state"] in want:
                return st
            time.sleep(0.15)
        raise AssertionError(f"state never became {want}; last = {self.state()['control']}")

    def wait_records(self, n, timeout=30):
        t0 = time.time()
        while time.time() - t0 < timeout:
            st = self.state()
            if st["counters"]["records"] >= n:
                return st
            time.sleep(0.15)
        raise AssertionError(f"fewer than {n} records; last = {self.state()['counters']}")

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(10)
            except subprocess.TimeoutExpired:
                self.p.kill()


def test_buttons_start_stop_restart_and_pictures():
    app = App(BASE, TMP / "runs_a")
    try:
        st = app.state()
        c = st["control"]
        assert (c["state"], c["run_no"], c["error"]) == ("ready", 0, ""), c
        assert [x["id"] for x in c["sources"]] == ["live", VIDEO_ID] and c["source_id"] == "live", c   # live camera is the default
        assert app.post("/api/start", body={"source": "../../etc/passwd"})[0] == 409, "only listed sources can be started"
        assert app.state()["control"]["state"] == "ready"
        assert st["counters"]["records"] == 0 and st["counters"]["frames"] == 0       # nothing runs before Start

        code, _ = app.post("/api/start", header=False)
        assert code == 403, "a request without the X-A2 header (another web page) must be refused"
        assert app.state()["control"]["state"] == "ready"
        code, body = app.post("/api/stop")
        assert code == 409, "Stop with nothing running is refused"

        code, body = app.post("/api/start")                               # default source = the live camera (camera:99 does not exist)
        assert code == 200 and body["run_no"] == 1, body
        st = app.wait_state({"error"}, timeout=15)
        assert "cannot open camera" in st["control"]["error"], st["control"]
        assert st["counters"]["records"] == 0

        code, body = app.post("/api/start", body={"source": VIDEO_ID})     # the recorded video chosen on the page
        assert code == 200 and body["state"] == "running" and body["run_no"] == 2 and body["source_id"] == VIDEO_ID, body
        code, body = app.post("/api/start", body={"source": VIDEO_ID})
        assert code == 409, "a second Start while running is refused"

        st = app.wait_records(2)
        recs = st["records"]
        assert all(r["call_id"] is not None for r in recs)
        # every record has its own picture, and it is a real JPEG
        for r in recs:
            code, data, ctype = app.get(f"/crop/2/{r['call_id']}.jpg")
            assert code == 200 and ctype == "image/jpeg", (code, ctype)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            assert img is not None and max(img.shape[:2]) <= 224
        assert app.get("/crop/1/0.jpg")[0] == 404, "a picture of a run that is not the current one is not served"
        assert app.get("/crop/2/99999.jpg")[0] == 404
        assert app.get("/preview.jpg")[0] == 200

        t_stop = time.time()
        code, body = app.post("/api/stop")
        assert code == 200 and body["state"] == "stopping", body
        st = app.wait_state({"stopped"}, timeout=10)
        assert time.time() - t_stop < 6, "Stop must end the run within a few seconds, not wait for the whole video"
        n1 = st["counters"]["records"]
        assert n1 >= 2
        ev1 = read_log(app.out / "run_002" / "events.jsonl")
        assert ev1[-1]["ev"] == "run_end" and ev1[-1]["stopped"] is True
        assert (app.out / "run_002" / "crops").is_dir() and len(list((app.out / "run_002" / "crops").glob("call_*.jpg"))) >= n1
        time.sleep(0.8)
        assert app.state()["counters"]["records"] == n1, "nothing may be posted after Stop"

        # restart: a fresh run, empty table, new folder, old pictures gone
        code, body = app.post("/api/start", body={"source": VIDEO_ID})
        assert code == 200 and body["run_no"] == 3, body
        st = app.state()
        assert st["control"]["state"] == "running" and st["counters"]["records"] <= 1, st["counters"]
        assert app.get("/crop/2/0.jpg")[0] == 404
        st = app.wait_state({"finished"}, timeout=40)                   # let the video play to its end
        assert st["counters"]["records"] >= 5
        assert min(r["record_id"] for r in st["records"]) == 0, "record numbers restart with the new run"
        ev2 = read_log(app.out / "run_003" / "events.jsonl")
        assert ev2[-1]["ev"] == "run_end" and ev2[-1]["stopped"] is False
        sn = [e for e in ev2 if e["ev"] == "stream_end"][0]
        assert sn["n_late"] == 0, "the buttons, pictures and preview must not make the harness late"
        assert (app.out / "run_003" / "metrics.json").exists()
        # and Start works again after a finished run
        code, body = app.post("/api/start", body={"source": VIDEO_ID})
        assert code == 200 and body["run_no"] == 4
        app.post("/api/stop"); app.wait_state({"stopped"}, timeout=10)
    finally:
        app.close()


def test_start_error_is_shown_and_start_can_be_retried():
    # P1's gate without its ONNX model: Start must report it on the page instead of dying
    args = [a for a in BASE if a != "--oracle-gate"] + ["--gate", "on", "--gate-spec", "gating.chain:make_gate", "--crop", "on"]
    app = App(args, TMP / "runs_b")
    try:
        code, _ = app.post("/api/start", body={"source": VIDEO_ID})
        assert code == 200
        st = app.wait_state({"error"}, timeout=15)
        assert "detector not found" in st["control"]["error"], st["control"]
        assert app.state()["counters"]["records"] == 0
        code, body = app.post("/api/start", body={"source": VIDEO_ID})
        assert code == 200 and body["run_no"] == 2                         # the button works again
        app.wait_state({"error"}, timeout=15)
    finally:
        app.close()


def test_control_needs_a_dashboard():
    r = subprocess.run([sys.executable, str(ROOT / "run_replay.py"), *BASE, "--control", "--out", str(TMP / "runs_c")],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    assert r.returncode != 0 and "--control needs a dashboard sink" in r.stderr


def test_without_control_nothing_changes():
    # the old one-shot behaviour: runs at once, same --out folder, pictures saved next to events.jsonl, no buttons
    out = TMP / "oneshot"
    port = _free_port()
    r = subprocess.run([sys.executable, str(ROOT / "run_replay.py"), *BASE, "--sink", f"dashboard:{port}", "--out", str(out)],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    ev = read_log(out / "events.jsonl")
    assert ev[-1]["ev"] == "run_end" and ev[-1]["stopped"] is False
    assert any(out.joinpath("crops").glob("call_*.jpg"))
    assert [e for e in ev if e["ev"] == "stream_end"][0]["n_late"] == 0


if __name__ == "__main__":
    fails = 0
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        try:
            fn(); print("PASS", name)
        except Exception as e:
            fails += 1; print("FAIL", name, "->", repr(e))
    print(f"\n{len(tests) - fails}/{len(tests)} passed   (artifacts in {TMP})")
    sys.exit(1 if fails else 0)
