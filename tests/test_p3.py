"""P3 tests (laptop, stub VLM / fake llama-server): bounded queue, persistent client + prompt layout,
gate / crop / res flags, per-call stage breakdown.   Run:  python tests/test_p3.py"""
import http.server
import json
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from harness import EventLog, StubVLM, open_source, read_log, run_replay, score
from make_synthetic import make
import run_replay as cli

TMP = Path(tempfile.mkdtemp(prefix="a2p3_"))
STREAM = make(str(TMP / "synthetic"), duration=60.0)
MP4, GTP, LABP = str(STREAM.with_suffix(".mp4")), str(STREAM.with_suffix(".gt.json")), str(STREAM.with_suffix(".labels.json"))
GT = json.loads(Path(GTP).read_text()); LABELS = json.loads(Path(LABP).read_text())


def run(name, *args):
    cli.main(["--source", MP4, "--gt", GTP, "--labels", LABP, "--out", str(TMP / name), *args])
    return read_log(TMP / name / "events.jsonl"), json.loads((TMP / name / "metrics.json").read_text())


def test_bounded_queue_drop_oldest():
    """Overload (arrivals 4/s, service 2 s at 4x -> 0.5 s of stream time... still slower than arrivals):
    the queue must never exceed its capacity, every eviction is logged, and every frame is accounted for."""
    for cap in (1, 2):
        ev, m = run(f"q{cap}", "--pipeline", "stub", "--service-s", "1.0", "--capacity", str(cap),
                    "--drop-policy", "drop_oldest", "--sample-fps", "4", "--speed", "4", "--max-duration", "30")
        qs = [e["length"] for e in ev if e["ev"] == "queue"]
        assert max(qs) <= cap, (cap, max(qs))
        frames = [e for e in ev if e["ev"] == "frame"]
        drops = [e for e in ev if e["ev"] == "drop"]
        calls = [e for e in ev if e["ev"] == "vlm_start"]
        assert len(drops) > 0 and all(d["reason"] == "evicted_oldest" for d in drops)
        assert len(calls) + len(drops) == len(frames), (len(calls), len(drops), len(frames))   # nothing lost
        assert m["queue"]["max_length"] <= cap and m["frames"]["drops_by_reason"] == {"evicted_oldest": len(drops)}
        # drop-oldest keeps the NEWEST frames: the last offered frame is described
        assert max(c["frame_id"] for c in calls) == max(f["frame_id"] for f in frames)
        # an evicted frame is never also described
        assert not ({d["frame_id"] for d in drops} & {c["frame_id"] for c in calls})


def test_stage_breakdown():
    ev, m = run("stages", "--pipeline", "stub", "--service-s", "0.5", "--capacity", "2", "--drop-policy", "drop_oldest",
                "--gate", "on", "--sample-fps", "4", "--speed", "4")
    st = [e for e in ev if e["ev"] == "stages"]
    assert st and len(st) == m["vlm"]["calls"]
    for e in st:
        assert e["queue_wait_s"] >= 0 and e["post_s"] >= 0 and e["gate_ms"] >= 0 and e["prep_ms"] is not None
        # total = gate + queue wait + call + post (call >= service time 0.5 s)
        assert e["total_s"] >= e["queue_wait_s"] + 0.5 - 0.02, e
    s = m["stages"]
    assert {"gate_ms", "queue_wait_s", "total_s", "post_s"} <= set(s) and s["total_s"]["median"] >= 0.5
    assert m["gate"]["checked"] == m["frames"]["offered"]


def test_gate_and_crop_res():
    ev0, m0 = run("gate_off", "--pipeline", "stub", "--service-s", "0.1", "--capacity", "none", "--gate", "off",
                  "--sample-fps", "2", "--speed", "8")
    assert not [e for e in ev0 if e["ev"] == "gate"] and m0["vlm"]["calls"] == 120
    ev, m = run("gate_on", "--pipeline", "stub", "--service-s", "0.1", "--capacity", "none", "--gate", "on",
                "--sample-fps", "2", "--speed", "8")
    g = [e for e in ev if e["ev"] == "gate"]
    assert len(g) == 120 and 0 < m["vlm"]["calls"] < 30, m["vlm"]          # gate cuts the VLM load a lot
    assert m["entries"]["entry_recall"] >= 0.8, m["entries"]               # MOG2 stand-in finds most entries
    assert all("bbox" in e for e in g if e["passed"])
    assert "global_change" in {e.get("reason") for e in g}                 # the lighting hard negative is blocked
    # crop + res: image actually sent is smaller than the 320x240 frame
    evc, mc = run("crop_res", "--pipeline", "stub", "--service-s", "0.1", "--capacity", "none", "--gate", "on",
                  "--crop", "on", "--res", "64", "--sample-fps", "2", "--speed", "8")
    ends = [e for e in evc if e["ev"] == "vlm_end"]
    assert ends and all(max(e["image_hw"]) <= 64 and e["crop_applied"] for e in ends), ends[:2]
    evr, _ = run("res_only", "--pipeline", "stub", "--service-s", "0.1", "--capacity", "none", "--res", "160",
                 "--interval-s", "10", "--speed", "8")
    assert all(e["image_hw"] == [120, 160] and not e["crop_applied"] for e in evr if e["ev"] == "vlm_end")


def test_crop_needs_gate():
    try:
        cli.main(["--source", MP4, "--pipeline", "stub", "--sample-fps", "1", "--crop", "on", "--out", str(TMP / "bad")])
    except SystemExit as e:
        assert e.code != 0
    else:
        raise AssertionError("--crop on without --gate on must be refused")


class _Fake(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"                       # keep-alive like llama-server
    seen, conns = [], set()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Fake.seen.append(body); _Fake.conns.add(self.client_address)
        first = len(_Fake.seen) == 1
        out = json.dumps({"choices": [{"message": {"content": '{"persons": [{"upper_color": "red"}]}'}, "finish_reason": "stop"}],
                          "timings": {"prompt_n": 30 if not first else 400, "cache_n": 0 if first else 370,
                                      "prompt_ms": 200.0, "predicted_n": 20, "predicted_ms": 900.0}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):
        pass


def _serve():
    _Fake.seen, _Fake.conns = [], set()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_persistent_client_and_layout():
    srv, url = _serve()
    try:
        ev, m = run("llama_sys", "--pipeline", "llama", "--llama-url", url, "--interval-s", "10", "--capacity", "none",
                    "--speed", "8", "--thinking", "off", "--gate", "on", "--crop", "on", "--res", "96")
    finally:
        srv.shutdown()
    n = len(_Fake.seen)
    assert n >= 2 and m["vlm"]["calls"] == n
    assert len(_Fake.conns) == 1, f"{len(_Fake.conns)} connections for {n} calls: keep-alive not working"
    b = _Fake.seen[0]
    assert b["cache_prompt"] is True and b["temperature"] == 0 and b["chat_template_kwargs"] == {"enable_thinking": False}
    assert [x["role"] for x in b["messages"]] == ["system", "user"]
    assert "JSON only" in b["messages"][0]["content"]
    u = b["messages"][1]["content"]
    assert [p["type"] for p in u] == ["image_url", "text"] and u[1]["text"] == "Return the JSON."
    nc = [e["new_connection"] for e in ev if e["ev"] == "vlm_end"]
    assert nc[0] == 1 and sum(nc[1:]) == 0
    assert m["vlm"]["per_call_means"]["cache_n"] > 0
    st = m["stages"]; assert abs(st["encode_prefill_ms"]["median"] - 200.0) < 1 and abs(st["decode_ms"]["median"] - 900.0) < 1


def test_layout_user_and_cache_off():
    srv, url = _serve()
    try:
        run("llama_user", "--pipeline", "llama", "--llama-url", url, "--interval-s", "20", "--capacity", "none", "--speed", "8",
            "--layout", "user", "--cache-prompt", "off")
    finally:
        srv.shutdown()
    b = _Fake.seen[0]
    assert [x["role"] for x in b["messages"]] == ["user"] and b["cache_prompt"] is False and "chat_template_kwargs" not in b
    assert b["messages"][0]["content"][1]["text"].startswith("You describe")


def test_llama_drop_oldest_prompt_file_extra_breakdown():
    """--pipeline llama with a SLOW server + capacity/drop_oldest; --prompt-file; thinking off through --extra;
    metrics has max queue / drops / duty cycle; breakdown.csv has per-record stages."""
    import time

    class Slow(_Fake):
        def do_POST(self):
            time.sleep(0.4); super().do_POST()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Fake.seen, _Fake.conns = [], set()
    pf = TMP / "prompt_v2.txt"; pf.write_text("MY CUSTOM PROMPT v2. JSON only.\n")
    try:
        ev, m = run("llama_q", "--pipeline", "llama", "--llama-url", f"http://127.0.0.1:{srv.server_address[1]}",
                    "--prompt-file", str(pf), "--extra", '{"chat_template_kwargs":{"enable_thinking":false}}',
                    "--sample-fps", "2", "--speed", "4", "--max-duration", "20", "--capacity", "1", "--drop-policy", "drop_oldest",
                    "--gate", "on", "--gate-threshold", "0.02", "--crop", "on", "--crop-pad", "0.1", "--res", "128")
    finally:
        srv.shutdown()
    b = _Fake.seen[0]
    assert b["messages"][0] == {"role": "system", "content": "MY CUSTOM PROMPT v2. JSON only."}
    assert b["messages"][1]["content"][1]["text"] == "Return the JSON." and b["cache_prompt"] is True
    assert b["chat_template_kwargs"] == {"enable_thinking": False}
    assert m["queue"]["max_length"] <= 1 and m["vlm"]["duty_cycle"] is not None and "dropped" in m["frames"]
    assert (TMP / "llama_q" / "breakdown.csv").exists()
    row = open(TMP / "llama_q" / "breakdown.csv").read().splitlines()
    assert "queue_wait_s" in row[0] and "decode_ms" in row[0] and len(row) >= 2


def test_reconnect_after_server_closes():
    class Closer(_Fake):
        def do_POST(self):
            super().do_POST(); self.close_connection = True      # server hangs up after every reply
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Closer)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    _Fake.seen, _Fake.conns = [], set()
    try:
        _, m = run("llama_close", "--pipeline", "llama", "--llama-url", f"http://127.0.0.1:{srv.server_address[1]}",
                   "--interval-s", "20", "--capacity", "none", "--speed", "8")
    finally:
        srv.shutdown()
    assert m["vlm"]["failed_calls"] == 0 and m["vlm"]["calls"] == len(_Fake.seen) >= 2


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
