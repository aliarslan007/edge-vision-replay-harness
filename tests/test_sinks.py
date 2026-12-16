"""Record sink tests (laptop, stub VLM, no model).   Run:  python tests/test_sinks.py"""
import http.server
import json
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from harness import SinkHub, read_log
from make_synthetic import make
import run_replay as cli

TMP = Path(tempfile.mkdtemp(prefix="a2sink_"))
STREAM = make(str(TMP / "synthetic"), duration=60.0)
MP4, GTP, LABP = str(STREAM.with_suffix(".mp4")), str(STREAM.with_suffix(".gt.json")), str(STREAM.with_suffix(".labels.json"))
BASE = ["--source", MP4, "--gt", GTP, "--labels", LABP, "--pipeline", "stub", "--service-s", "0.2", "--capacity", "2",
        "--drop-policy", "drop_oldest", "--oracle-gate", "--sample-fps", "4", "--speed", "4"]


class _Hook(http.server.BaseHTTPRequestHandler):
    bodies: list = []

    def do_POST(self):
        _Hook.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


def _records(path):
    return [e for e in read_log(path) if e["ev"] == "record"]


def test_jsonl_and_webhook_match_event_log():
    _Hook.bodies = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Hook)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    out = TMP / "run_a"
    try:
        cli.main([*BASE, "--out", str(out), "--sink", f"jsonl:{out}/records.jsonl",
                  "--sink", f"webhook:http://127.0.0.1:{srv.server_address[1]}/records"])
    finally:
        srv.shutdown()
    recs = _records(out / "events.jsonl")
    assert len(recs) >= 5, len(recs)
    lines = [json.loads(l) for l in open(out / "records.jsonl")]
    assert [r["record_id"] for r in lines] == [r["record_id"] for r in recs]          # every record posted, in order
    assert sorted(b["record_id"] for b in _Hook.bodies) == sorted(r["record_id"] for r in recs)
    r0, e0 = lines[0], recs[0]
    assert r0["person"] == e0["person"] and r0["speed"] == 4.0 and r0["parse_ok"] is True
    assert r0["latency_since_frame_s"] is not None and r0["latency_since_frame_s"] >= 0.2 - 0.02   # service time 0.2 s
    assert r0["posted_at_utc"].endswith("+00:00")


def test_dashboard_state_from_events():
    """Feed a finished run's events through the hub and read what the web page would read."""
    out = TMP / "run_b"
    cli.main([*BASE, "--out", str(out)])
    hub = SinkHub(["dashboard:0"])
    try:
        for e in read_log(out / "events.jsonl"):
            hub.on_event(e)
        port = hub.sinks[0].port
        j = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5).read())
        recs = _records(out / "events.jsonl")
        assert j["finished"] is True and j["speed"] == 4.0
        assert j["counters"]["records"] == len(recs) and j["counters"]["invalid"] == 0
        assert len(j["records"]) == len(recs) and j["records"][0]["record_id"] == recs[-1]["record_id"]   # newest first
        assert j["records"][0]["stages"] and j["records"][0]["stages"]["queue_wait_s"] >= 0            # stage breakdown merged
        assert j["counters"]["frames"] == sum(1 for e in read_log(out / "events.jsonl") if e["ev"] == "frame")
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode()
        assert "live records" in html and "/api/state" in html
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/nope", timeout=5)
        except urllib.error.HTTPError as e:
            assert e.code == 404
        else:
            raise AssertionError("unknown path must 404")
    finally:
        hub.close()


def test_dashboard_during_live_run():
    """A real run with the dashboard on a free port: the run completes and scores exactly as without a sink."""
    out0, out1 = TMP / "plain", TMP / "with_dash"
    cli.main([*BASE, "--out", str(out0)])
    cli.main([*BASE, "--out", str(out1), "--sink", "dashboard:0"])
    m0, m1 = (json.loads((o / "metrics.json").read_text()) for o in (out0, out1))
    assert m0["records"]["n_records"] == m1["records"]["n_records"]
    assert m0["entries"]["entry_recall"] == m1["entries"]["entry_recall"]


def test_broken_webhook_does_not_break_run():
    out = TMP / "run_c"
    cli.main([*BASE, "--out", str(out), "--sink", "webhook:http://127.0.0.1:9/never"])      # nothing listens on port 9
    m = json.loads((out / "metrics.json").read_text())
    assert m["records"]["n_records"] >= 5 and m["vlm"]["failed_calls"] == 0


def test_bad_sink_spec_refused():
    try:
        cli.main([*BASE, "--out", str(TMP / "bad"), "--sink", "carrier_pigeon:1"])
    except SystemExit as e:
        assert e.code != 0
    else:
        raise AssertionError("bad --sink must be refused")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t(); print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1; print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed   (artifacts in {TMP})")
    sys.exit(1 if failed else 0)
