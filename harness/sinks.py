"""Record sinks: where a posted record goes (the "log sink" of the A2 spec).

A sink never touches the pipeline. It subscribes to the harness event log (`EventLog.add_listener`)
and receives the same events that are written to events.jsonl, so every record that is scored is also
posted, and a slow or broken sink can never slow down or crash the VLM worker.

Three sinks, chosen on the command line with `--sink SPEC` (repeatable):

  jsonl:PATH      one JSON record per line, appended as records arrive
  webhook:URL     HTTP POST of each record as JSON (background thread, 1 retry, failures are counted)
  dashboard:PORT  live web page (and /api/state JSON) at http://<host>:PORT/ showing records as they arrive,
                  with the per-record stage breakdown, queue length, drops and the replay speed-up

Posted record (jsonl lines and webhook bodies):
  {"record_id", "call_id", "frame_id", "stream_time_s" (frame position in the stream),
   "posted_at_stream_s", "posted_at_utc", "latency_since_frame_s" (frame offered -> posted, wall seconds),
   "parse_ok", "person": {upper_color, lower_color, outerwear, bag, glasses} | null (invalid output),
   "speed" (replay speed-up), "tag"}
"""
from __future__ import annotations

import atexit
import json
import queue
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

_KEEP_EVENTS = {"run_start", "frame", "drop", "queue", "vlm_start", "vlm_end", "record", "stages", "stream_end", "run_end"}


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class HubState:
    """Everything the sinks need, built from the event stream."""

    def __init__(self):
        self.lock = threading.Lock()
        self.run: dict = {}
        self.speed = 1.0
        self.tag = ""
        self.records: list[dict] = []
        self.stages: dict[int, dict] = {}
        self.n_frames = self.n_drops = self.n_invalid = 0
        self.queue_len = 0
        self.vlm_busy = False
        self.finished = False
        self.started_at = time.time()
        self.finished_at: Optional[float] = None

    def to_record(self, e: dict) -> dict:
        p = e.get("person")
        return {"record_id": e["record_id"], "call_id": e.get("call_id"), "frame_id": e.get("frame_id"),
                "stream_time_s": round(e.get("frame_media_ts", 0.0), 3),
                "posted_at_stream_s": round(e.get("post_media_ts", 0.0), 3),
                "posted_at_utc": _utc_iso(),
                "latency_since_frame_s": round(e["post_wall_ts"] - e["frame_wall_ts"], 3)
                if e.get("post_wall_ts") is not None and e.get("frame_wall_ts") is not None else None,
                "parse_ok": bool(e.get("parse_ok")), "person": p if isinstance(p, dict) else None,
                "speed": self.speed, "tag": self.tag}

    def update(self, e: dict) -> Optional[dict]:
        """Apply one event; returns the new posted record for 'record' events, else None."""
        ev = e.get("ev")
        out = None
        with self.lock:
            if ev == "run_start":
                self.run = {"source": e.get("source"), "pipeline": e.get("pipeline"), "host": e.get("host"),
                            "sample_fps": e.get("sample_fps")}
                self.speed = e.get("speed", 1.0)
                self.tag = (e.get("meta") or {}).get("tag", "")
            elif ev == "frame":
                self.n_frames += 1
            elif ev == "drop":
                self.n_drops += 1
            elif ev == "queue":
                self.queue_len = e.get("length", 0)
            elif ev == "vlm_start":
                self.vlm_busy = True
            elif ev == "vlm_end":
                self.vlm_busy = False
            elif ev == "stages":
                self.stages[e["call_id"]] = {k: e.get(k) for k in
                                             ("gate_ms", "queue_wait_s", "prep_ms", "http_s", "encode_prefill_ms",
                                              "decode_ms", "post_s", "total_s")}
            elif ev == "record":
                out = self.to_record(e)
                if not out["parse_ok"]:
                    self.n_invalid += 1
                self.records.append(out)
            elif ev in ("stream_end", "run_end"):
                if ev == "run_end":
                    self.finished, self.finished_at = True, time.time()
        return out

    def snapshot(self, last: int = 300) -> dict:
        with self.lock:
            recs = []
            for r in self.records[-last:]:
                r = dict(r)
                r["stages"] = self.stages.get(r["call_id"])
                recs.append(r)
            return {"run": self.run, "speed": self.speed, "tag": self.tag, "finished": self.finished,
                    "counters": {"records": len(self.records), "invalid": self.n_invalid, "frames": self.n_frames,
                                 "dropped": self.n_drops, "queue_len": self.queue_len, "vlm_busy": self.vlm_busy},
                    "uptime_s": round((self.finished_at or time.time()) - self.started_at, 1), "records": recs[::-1]}


class JsonlSink:
    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(self.path, "w")
        self._lock = threading.Lock()
        self.sent = 0

    def handle_record(self, rec: dict):
        with self._lock:
            self._f.write(json.dumps(rec) + "\n")
            self._f.flush()
            self.sent += 1

    def close(self):
        with self._lock:
            if not self._f.closed:
                self._f.close()

    def describe(self):
        return f"jsonl:{self.path}"


class WebhookSink:
    """POSTs each record as JSON from a background thread so a slow endpoint cannot hold up the VLM."""

    def __init__(self, url: str, timeout: float = 5.0, max_queue: int = 1000):
        self.url, self.timeout = url, timeout
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self.sent = self.failed = self.overflowed = 0
        self._warned = False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def handle_record(self, rec: dict):
        try:
            self._q.put_nowait(rec)
        except queue.Full:
            self.overflowed += 1

    def _post(self, rec: dict) -> bool:
        req = urllib.request.Request(self.url, data=json.dumps(rec).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return 200 <= r.status < 300

    def _run(self):
        while True:
            rec = self._q.get()
            if rec is None:
                return
            ok = False
            for _ in range(2):                                  # one retry
                try:
                    ok = self._post(rec)
                except Exception as exc:
                    if not self._warned:
                        print(f"[sink] webhook {self.url} failed: {type(exc).__name__}: {exc}")
                        self._warned = True
                if ok:
                    break
            self.sent += ok
            self.failed += (not ok)

    def close(self):
        self._q.put(None)
        self._t.join(timeout=self.timeout * 2 + 1)

    def describe(self):
        return f"webhook:{self.url}"


class DashboardSink:
    """Live page: http://<host>:PORT/   JSON: http://<host>:PORT/api/state"""

    def __init__(self, port: int, state: HubState, host: str = "0.0.0.0"):
        self.state = state
        sink = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body: bytes, ctype: str):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path in ("/", "/index.html"):
                    self._send(200, _PAGE.encode(), "text/html; charset=utf-8")
                elif path == "/api/state":
                    self._send(200, json.dumps(sink.state.snapshot()).encode(), "application/json")
                else:
                    self._send(404, b"not found", "text/plain")

        self.srv = ThreadingHTTPServer((host, port), H)
        self.port = self.srv.server_address[1]
        self._t = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self._t.start()

    def handle_record(self, rec: dict):          # the page reads HubState directly
        pass

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()

    def describe(self):
        return f"dashboard:http://localhost:{self.port}/"


class SinkHub:
    """Owns the sinks, listens to an EventLog, and fans events out. Safe to use with no sinks."""

    def __init__(self, specs: list[str]):
        self.state = HubState()
        self.sinks = []
        self._closed = False
        for s in specs or []:
            self.sinks.append(make_sink(s, self.state))
        atexit.register(self.close)

    def attach(self, log):
        log.add_listener(self.on_event)

    def on_event(self, e: dict):
        if e.get("ev") not in _KEEP_EVENTS:
            return
        rec = self.state.update(e)
        if rec is not None:
            for s in self.sinks:
                try:
                    s.handle_record(rec)
                except Exception as exc:                          # a sink must never break the run
                    print(f"[sink] {s.describe()} error: {type(exc).__name__}: {exc}")

    def describe(self) -> list[str]:
        return [s.describe() for s in self.sinks]

    def stats(self) -> dict:
        return {s.describe(): {k: getattr(s, k) for k in ("sent", "failed", "overflowed") if hasattr(s, k)}
                for s in self.sinks}

    def finish(self, linger_s: float = 0.0):
        """Call after the run: keep the dashboard up for linger_s seconds so people can look at it."""
        if linger_s > 0 and any(isinstance(s, DashboardSink) for s in self.sinks):
            print(f"[sink] run finished; dashboard stays up {linger_s:.0f} s ({', '.join(self.describe())})")
            time.sleep(linger_s)
        self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        for s in self.sinks:
            try:
                s.close()
            except Exception:
                pass


def make_sink(spec: str, state: HubState):
    kind, _, arg = spec.partition(":")                      # split on the FIRST colon only (URLs contain more)
    kind = kind.strip().lower()
    if kind == "jsonl" and arg:
        return JsonlSink(arg)
    if kind == "webhook" and arg:
        return WebhookSink(arg)
    if kind == "dashboard":
        return DashboardSink(int(arg) if arg else 8000, state)
    raise ValueError(f"bad --sink {spec!r}: use jsonl:PATH, webhook:URL or dashboard:PORT")


_PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>A2 live record log</title>
<style>
body{font-family:system-ui,sans-serif;background:#0f1419;color:#e6e6e6;margin:0;padding:18px}
h1{font-size:20px;margin:0 0 4px} .sub{color:#8b98a5;font-size:13px;margin-bottom:14px}
.cards{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:16px}
.card{background:#1a2129;border-radius:8px;padding:10px 14px;min-width:110px}
.card b{display:block;font-size:22px} .card span{color:#8b98a5;font-size:12px}
.speed b{color:#ffd166} .busy b{color:#ef476f} .idle b{color:#06d6a0}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid #26303a;padding:6px 8px;text-align:left;white-space:nowrap}
th{color:#8b98a5;font-weight:600} tr.new td{background:#1d2b1d} tr.bad td{background:#3a1d1d}
.chip{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;border:1px solid #444}
.stg{color:#9fb3c8;font-size:12px}
</style></head><body>
<h1>Event-triggered VLM logging &mdash; live records</h1>
<div class="sub" id="sub">connecting...</div>
<div class="cards" id="cards"></div>
<table><thead><tr><th>#</th><th>stream time (s)</th><th>posted (stream s)</th><th>latency (s)</th>
<th>upper</th><th>lower</th><th>outerwear</th><th>bag</th><th>glasses</th><th>stages (frame &rarr; post)</th></tr></thead>
<tbody id="rows"></tbody></table>
<script>
const COL={black:"#222",white:"#eee",grey:"#888",red:"#c33",orange:"#e80",yellow:"#dd3",green:"#3a3",blue:"#36c",purple:"#83c",pink:"#e8a",brown:"#853"};
let seen=new Set();
function chip(v){const s=document.createElement("span");s.className="chip";s.textContent=v??"-";
 if(COL[v]){s.style.background=COL[v];s.style.color=(v==="white"||v==="yellow")?"#000":"#fff";}return s;}
function srcName(s){if(!s)return "-";const p=(s.path||s.url||"").split("/").pop();return (s.type||"")+(p?" "+p:"");}
function fmt(x,d=1){return (x===null||x===undefined)?"-":Number(x).toFixed(d);}
function stg(s){if(!s)return "-";const p=[];
 if(s.gate_ms!=null)p.push("gate "+fmt(s.gate_ms,0)+" ms");
 p.push("queue "+fmt(s.queue_wait_s)+" s");
 if(s.encode_prefill_ms!=null)p.push("encoder+prefill "+fmt(s.encode_prefill_ms/1000)+" s");
 if(s.decode_ms!=null)p.push("decode "+fmt(s.decode_ms/1000)+" s");
 p.push("post "+fmt(s.post_s,3)+" s");return p.join(" | ");}
function card(label,val,cls){const d=document.createElement("div");d.className="card "+(cls||"");
 d.innerHTML="<b></b><span></span>";d.firstChild.textContent=val;d.lastChild.textContent=label;return d;}
async function tick(){
 try{const r=await fetch("/api/state",{cache:"no-store"});const j=await r.json();
  const c=j.counters,run=j.run||{};
  document.getElementById("sub").textContent=(j.finished?"FINISHED":"RUNNING")+"  |  "+(j.tag||"")+"  |  source: "+srcName(run.source)+"  |  run time "+j.uptime_s+" s";
  const cs=document.getElementById("cards");cs.innerHTML="";
  cs.append(card("replay speed-up",j.speed+"x","speed"),card("records posted",c.records),card("invalid outputs",c.invalid),
   card("frames offered",c.frames),card("frames dropped",c.dropped),card("queue length",c.queue_len),
   card("VLM",c.vlm_busy?"BUSY":"idle",c.vlm_busy?"busy":"idle"));
  const tb=document.getElementById("rows");tb.innerHTML="";
  for(const r of j.records){const tr=document.createElement("tr");
   if(!r.parse_ok)tr.className="bad";else if(!seen.has(r.record_id))tr.className="new";
   const cells=[r.record_id,fmt(r.stream_time_s),fmt(r.posted_at_stream_s),fmt(r.latency_since_frame_s)];
   for(const x of cells){const td=document.createElement("td");td.textContent=x;tr.append(td);}
   const p=r.person;
   for(const a of ["upper_color","lower_color","outerwear","bag","glasses"]){
     const td=document.createElement("td");
     if(!p){td.textContent=(a==="upper_color")?"invalid output":"";}else td.append(chip(p[a]));tr.append(td);}
   const td=document.createElement("td");td.className="stg";td.textContent=stg(r.stages);tr.append(td);
   tb.append(tr);}
  j.records.forEach(r=>seen.add(r.record_id));
 }catch(e){document.getElementById("sub").textContent="waiting for the run... ("+e+")";}
}
tick();setInterval(tick,1000);
</script></body></html>
"""
