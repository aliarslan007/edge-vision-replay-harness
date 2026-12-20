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

from .preview import CropStore, PreviewBuffer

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
        self.preview_on = False
        self.control = None                 # RunController when the page has Start / Stop buttons (--control)
        self.started_at = time.time()
        self.finished_at: Optional[float] = None

    def reset(self):
        """A new run starts: empty table and counters (the Start button)."""
        with self.lock:
            self.run, self.records, self.stages = {}, [], {}
            self.n_frames = self.n_drops = self.n_invalid = self.queue_len = 0
            self.vlm_busy = self.finished = False
            self.started_at, self.finished_at = time.time(), None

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
            ctl = self.control.status() if self.control is not None else None
            return {"run": self.run, "speed": self.speed, "tag": self.tag, "finished": self.finished, "preview": self.preview_on,
                    "control": ctl,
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

    def __init__(self, port: int, state: HubState, host: str = "0.0.0.0", preview: Optional[PreviewBuffer] = None,
                 crops: Optional[CropStore] = None):
        self.state = state
        self.preview = preview
        self.crops = crops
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
                elif path == "/preview.jpg":
                    jpg = sink.preview.jpeg() if sink.preview is not None else None
                    if jpg:
                        self._send(200, jpg, "image/jpeg")
                    else:
                        self._send(204, b"", "text/plain")             # no frame yet (or preview off)
                elif path.startswith("/crop/") and path.endswith(".jpg"):
                    # /crop/<run_no>/<call_id>.jpg : the picture the VLM saw for that call (stable within a run)
                    try:
                        _, _, run_no, name = path.split("/")
                        run_no, cid = int(run_no), int(name[:-4])
                    except ValueError:
                        return self._send(404, b"not found", "text/plain")
                    ctl = sink.state.control
                    cur = ctl.status()["run_no"] if ctl is not None else 0
                    jpg = sink.crops.get(cid) if sink.crops is not None and run_no == cur else None
                    if jpg:
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(jpg)))
                        self.send_header("Cache-Control", "max-age=3600")       # immutable for this run number
                        self.end_headers()
                        self.wfile.write(jpg)
                    else:
                        self._send(404, b"no picture", "text/plain")
                else:
                    self._send(404, b"not found", "text/plain")

            def do_POST(self):
                path = self.path.split("?")[0]
                ctl = sink.state.control
                if ctl is None or path not in ("/api/start", "/api/stop"):
                    return self._send(404, b"not found", "text/plain")
                if self.headers.get("X-A2") != "1":          # a web page on another site cannot set this header
                    return self._send(403, b"forbidden", "text/plain")
                src = None
                if path == "/api/start":
                    try:
                        n = int(self.headers.get("Content-Length") or 0)
                        src = (json.loads(self.rfile.read(n) or b"{}") or {}).get("source") if n else None
                    except (ValueError, AttributeError):
                        return self._send(400, b"bad request", "text/plain")
                ok, msg = ctl.start(src) if path == "/api/start" else ctl.stop()
                body = json.dumps({"ok": ok, "message": msg, **ctl.status()}).encode()
                self._send(200 if ok else 409, body, "application/json")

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

    def __init__(self, specs: list[str], preview: bool = True):
        self.state = HubState()
        self.sinks = []
        self._closed = False
        # the live preview only exists when there is a dashboard to show it
        has_dash = any(str(x).strip().lower().startswith("dashboard") for x in specs or [])
        self.preview = PreviewBuffer() if preview and has_dash else None
        self.crops = CropStore() if has_dash else None          # the picture of each record (what the VLM saw)
        self.state.preview_on = self.preview is not None
        for s in specs or []:
            self.sinks.append(make_sink(s, self.state, self.preview, self.crops))
        atexit.register(self.close)

    def attach(self, log):
        log.add_listener(self.on_event)

    def reset_views(self):
        """Start button: empty table, preview and pictures of the previous run."""
        self.state.reset()
        if self.preview is not None:
            self.preview.reset()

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


def make_sink(spec: str, state: HubState, preview: Optional[PreviewBuffer] = None, crops: Optional[CropStore] = None):
    kind, _, arg = spec.partition(":")                      # split on the FIRST colon only (URLs contain more)
    kind = kind.strip().lower()
    if kind == "jsonl" and arg:
        return JsonlSink(arg)
    if kind == "webhook" and arg:
        return WebhookSink(arg)
    if kind == "dashboard":
        return DashboardSink(int(arg) if arg else 8000, state, preview=preview, crops=crops)
    raise ValueError(f"bad --sink {spec!r}: use jsonl:PATH, webhook:URL or dashboard:PORT")


_PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>A2 live record log</title>
<style>
body{font-family:system-ui,sans-serif;background:#0f1419;color:#e6e6e6;margin:0;padding:18px}
h1{font-size:20px;margin:0 0 4px} .sub{color:#8b98a5;font-size:13px;margin-bottom:14px}
#top{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:6px}
#ctl{display:none;align-items:center;gap:8px}
button{font:600 14px system-ui,sans-serif;border:0;border-radius:8px;padding:9px 22px;cursor:pointer;color:#fff}
button:disabled{opacity:.35;cursor:default}
#srcsel{background:#1a2129;color:#e6e6e6;border:1px solid #33404d;border-radius:8px;padding:8px 10px;font:14px system-ui,sans-serif;max-width:260px}
#srcsel:disabled{opacity:.5}
#bstart{background:#1f9d62} #bstop{background:#c8433f}
#pill{font-size:12px;font-weight:700;letter-spacing:.5px;padding:4px 10px;border-radius:12px;background:#26303a;color:#9fb3c8}
#pill.running{background:#173d2b;color:#06d6a0} #pill.stopping{background:#4a3a14;color:#ffd166} #pill.error{background:#4a1d1d;color:#ef476f}
#err{color:#ef476f;font-size:13px;margin:4px 0 10px;display:none}
.cards{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:16px}
.card{background:#1a2129;border-radius:8px;padding:10px 14px;min-width:110px}
.card b{display:block;font-size:22px} .card span{color:#8b98a5;font-size:12px}
.speed b{color:#ffd166} .busy b{color:#ef476f} .idle b{color:#06d6a0}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{border-bottom:1px solid #26303a;padding:6px 8px;text-align:left;white-space:nowrap;vertical-align:middle}
th{color:#8b98a5;font-weight:600} tr.new td{background:#1d2b1d} tr.bad td{background:#3a1d1d}
.chip{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;border:1px solid #444}
.stg{color:#9fb3c8;font-size:12px}
.th{width:84px;height:112px;object-fit:contain;background:#000;border-radius:4px;display:block}
.nopic{width:84px;height:112px;display:flex;align-items:center;justify-content:center;background:#151b22;border-radius:4px;color:#5b6773;font-size:11px}
#empty{color:#8b98a5;padding:24px 8px;font-size:14px}
#wrap{display:flex;gap:16px;align-items:flex-start} #main{flex:1;min-width:0;overflow-x:auto}
#pvbox{width:416px;flex:none;background:#1a2129;border-radius:8px;padding:8px;position:sticky;top:12px}
#pv{width:400px;display:block;border-radius:4px;background:#000;min-height:150px} #pv:not([src]){display:none}
#pvph{width:400px;height:225px;display:flex;align-items:center;justify-content:center;border-radius:4px;background:#000;color:#5b6773;font-size:13px;text-align:center}
.pvnote{color:#8b98a5;font-size:12px;margin-top:6px}
</style></head><body>
<div id="top"><h1>Event-triggered VLM logging &mdash; live records</h1>
<div id="ctl"><select id="srcsel" title="what to run on the next Start"></select><button id="bstart">&#9654; Start</button><button id="bstop">&#9632; Stop</button><span id="pill">READY</span></div></div>
<div class="sub" id="sub">connecting...</div>
<div id="err"></div>
<div id="wrap">
<div id="pvbox"><div id="pvph">camera preview appears here when you press Start</div><img id="pv" alt=""><div class="pvnote" id="pvnote">live preview: the latest frame offered to the pipeline, about 2 per second. Green box = this person was sent to the VLM.</div></div>
<div id="main">
<div class="cards" id="cards"></div>
<table><thead><tr><th>picture</th><th>#</th><th>stream time (s)</th><th>posted (stream s)</th><th>latency (s)</th>
<th>upper</th><th>lower</th><th>outerwear</th><th>bag</th><th>glasses</th><th>stages (frame &rarr; post)</th></tr></thead>
<tbody id="rows"></tbody></table>
<div id="empty"></div>
</div></div>
<script>
const COL={black:"#222",white:"#eee",grey:"#888",red:"#c33",orange:"#e80",yellow:"#dd3",green:"#3a3",blue:"#36c",purple:"#83c",pink:"#e8a",brown:"#853"};
const $=id=>document.getElementById(id);
const pv=$("pv");let seen=new Set(),lastKey="",lastRun=null,ctl=null;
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
async function act(path,body){try{const r=await fetch(path,{method:"POST",headers:{"X-A2":"1","Content-Type":"application/json"},body:body?JSON.stringify(body):undefined});await r.json();}catch(e){}tick();}
$("bstart").onclick=()=>act("/api/start",{source:$("srcsel").value}); $("bstop").onclick=()=>act("/api/stop");
function buildRows(j,runNo){
 const tb=$("rows");tb.innerHTML="";
 for(const r of j.records){const tr=document.createElement("tr");
  if(!r.parse_ok)tr.className="bad";else if(!seen.has(r.record_id))tr.className="new";
  const pc=document.createElement("td");
  if(r.call_id!=null){const u="/crop/"+runNo+"/"+r.call_id+".jpg";const a=document.createElement("a");a.href=u;a.target="_blank";
   const im=document.createElement("img");im.className="th";im.src=u;im.alt="";im.onerror=()=>{pc.innerHTML='<div class="nopic">no picture</div>';};a.append(im);pc.append(a);}
  else pc.innerHTML='<div class="nopic">no picture</div>';
  tr.append(pc);
  const cells=[r.record_id,fmt(r.stream_time_s),fmt(r.posted_at_stream_s),fmt(r.latency_since_frame_s)];
  for(const x of cells){const td=document.createElement("td");td.textContent=x;tr.append(td);}
  const p=r.person;
  for(const a of ["upper_color","lower_color","outerwear","bag","glasses"]){
    const td=document.createElement("td");
    if(!p){td.textContent=(a==="upper_color")?"invalid output":"";}else td.append(chip(p[a]));tr.append(td);}
  const td=document.createElement("td");td.className="stg";td.textContent=stg(r.stages);tr.append(td);
  tb.append(tr);}
 j.records.forEach(r=>seen.add(r.record_id));
}
async function tick(){
 try{const r=await fetch("/api/state",{cache:"no-store"});const j=await r.json();
  const c=j.counters,run=j.run||{};ctl=j.control;const runNo=ctl?ctl.run_no:0;
  let phase=j.finished?"FINISHED":"RUNNING";
  if(ctl){
   $("ctl").style.display="flex";const st=ctl.state;
   $("pill").textContent=st.toUpperCase();$("pill").className=st;
   const sel=$("srcsel"),busy=(st==="running"||st==="stopping"),ids=(ctl.sources||[]).map(x=>x.id).join("|");
   if(sel.dataset.ids!==ids){sel.dataset.ids=ids;sel.innerHTML="";for(const x of ctl.sources||[]){const o=document.createElement("option");o.value=x.id;o.textContent=x.label;sel.append(o);}sel.value=ctl.source_id;}
   sel.disabled=busy||!(ctl.sources&&ctl.sources.length>1);if(!busy&&ctl.source_id&&sel.dataset.set!==String(runNo)){sel.value=ctl.source_id;sel.dataset.set=String(runNo);}
   $("bstart").disabled=busy;$("bstop").disabled=(st!=="running");
   const e=$("err");e.style.display=ctl.error?"block":"none";e.textContent=ctl.error?("Could not run: "+ctl.error):"";
   phase=({ready:"READY - press Start",running:"RUNNING",stopping:"STOPPING - finishing the call in progress",stopped:"STOPPED",finished:"FINISHED (end of video)",error:"ERROR"})[st]||st;
   if(runNo!==lastRun){seen=new Set();lastKey="";if(lastRun!==null||st==="running"){pv.removeAttribute("src");}lastRun=runNo;}
  }
  $("sub").textContent=phase+"  |  "+(ctl&&runNo?("run "+runNo+"  |  "):"")+(j.tag?j.tag+"  |  ":"")+"source: "+srcName(run.source)+(ctl&&ctl.state==="ready"?"":"  |  run time "+j.uptime_s+" s");
  const cs=$("cards");cs.innerHTML="";
  cs.append(card("replay speed-up",j.speed+"x","speed"),card("records posted",c.records),card("invalid outputs",c.invalid),
   card("frames offered",c.frames),card("frames dropped",c.dropped),card("queue length",c.queue_len),
   card("VLM",c.vlm_busy?"BUSY":"idle",c.vlm_busy?"busy":"idle"));
  // rebuild the table only when something changed, so the pictures do not reload every second
  const key=runNo+":"+j.records.length+":"+(j.records[0]?j.records[0].record_id:"-")+":"+(j.records[0]&&j.records[0].stages?1:0);
  if(key!==lastKey){lastKey=key;buildRows(j,runNo);}
  $("pvph").style.display=pv.getAttribute("src")?"none":"flex";
  $("empty").textContent=j.records.length?"":(ctl&&ctl.state==="ready"?"Press Start. Each person the gate sends to the VLM will appear here with a picture and details.":"No records yet.");
 }catch(e){$("sub").textContent="waiting for the run... ("+e+")";}
}
tick();setInterval(tick,1000);
let pvOn=true;
function pvTick(){if(!pvOn)return;const i=new Image();
 i.onload=()=>{pv.src=i.src;setTimeout(pvTick,500);};
 i.onerror=()=>setTimeout(pvTick,1000);            // 204 (no frame yet) lands here: just try again
 i.src="/preview.jpg?"+Date.now();}
fetch("/api/state",{cache:"no-store"}).then(r=>r.json()).then(j=>{
 if(j.preview===false){pvOn=false;$("pvbox").style.display="none";}else pvTick();
}).catch(()=>pvTick());
</script></body></html>
"""
