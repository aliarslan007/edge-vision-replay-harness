#!/usr/bin/env python3
"""Replay a stream (or the live camera) through a pipeline and log everything.

Examples
  # stub VLM (no model) on a composed test stream, 4x speed, 2 fps sampling, no queue
  python run_replay.py --source streams/test_01.mp4 --gt streams/test_01.gt.json --labels labels.json \
      --pipeline stub --service-s 3 --capacity 0 --sample-fps 2 --speed 4 --out runs/stub_cap0
  # baseline: llama-server VLM, one full frame every 30 s, unbounded queue, no gating, real time
  python run_replay.py --source streams/test_01.mp4 --gt streams/test_01.gt.json --labels labels.json \
      --pipeline llama --llama-url http://127.0.0.1:8080 --interval-s 30 --capacity none --speed 1 \
      --max-tokens 2048 --extra '{"cache_prompt": false}' --out runs/baseline
  # live camera (USB index 0, or an RTSP / MJPEG URL)
  python run_replay.py --source camera:0 --pipeline llama --sample-fps 1 --max-duration 60 --out runs/live
"""
import argparse, json, sys, threading, time, urllib.request
from pathlib import Path

from harness import RunController, SinkHub, load_gate, EventLog, open_source, run_replay, StubVLM, LlamaServerVLM, read_log, score, summary_line, build_visits
from harness.schema import ATTRS
from harness.plots import plot_queue, plot_ttp


def oracle_from_gt(gt, labels):
    """Stub helper: the persons truly visible at media_ts, with their labelled attributes."""
    def visible(ts):
        out = []
        for e in gt["entries"]:
            if e["start_s"] <= ts <= e["end_s"]:
                lab = (labels or {}).get(f"{e['subject_id']}_{e.get('portal')}", {})
                out.append({a: lab.get(a, "unknown") for a in ATTRS})
        return out
    return visible


def oracle_gate(gt):
    """Stub helper: a perfect detector + tracker; passes only the first sampled frame of each visit."""
    visits, seen = build_visits(gt["entries"]), set()
    def gate(frame):
        for v in visits:
            if v["start_s"] <= frame.media_ts <= v["end_s"]:
                if v["visit_id"] in seen:
                    return False
                seen.add(v["visit_id"]); return True
        return False
    return gate


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=None, help="video file, image folder, frame-list .txt, camera:N, rtsp://, http://  "
                    "(required, except with --control where the page offers the live camera and recorded videos)")
    ap.add_argument("--live-source", default="camera:0", help="--control: the live camera offered on the page (camera:N or an rtsp:// URL)")
    ap.add_argument("--video-dir", action="append", default=None, metavar="DIR",
                    help="--control: folder(s) whose .mp4/.mov/.avi/.mkv files are offered on the page as recorded videos (default: streams)")
    ap.add_argument("--native-fps", type=float, default=None, help="override the source frame rate (image folders default to 30)")
    rate = ap.add_mutually_exclusive_group(required=True)
    rate.add_argument("--sample-fps", type=float, help="frames per STREAM second handed to the pipeline (e.g. 2)")
    rate.add_argument("--interval-s", type=float, help="one frame every N stream seconds (baseline: 30)")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed-up (1, 2, 4); camera must be 1")
    ap.add_argument("--max-duration", type=float, default=None, help="stop after this many stream seconds")
    ap.add_argument("--drain-timeout", default="inf",
                    help="after the stream ends, wait this many WALL seconds for queued frames to be described "
                         "('inf' = wait until the queue is empty; frames still queued after the timeout are "
                         "logged as dropped 'unfinished_at_end' and their entries count as missed)")
    ap.add_argument("--pipeline", choices=["stub", "llama"], default="stub")
    ap.add_argument("--capacity", default="0", help="queue capacity: 'none' (unbounded), 0 (no queue) or N")
    ap.add_argument("--drop-policy", choices=["reject_new", "drop_oldest"], default="reject_new")
    ap.add_argument("--service-s", type=float, default=2.0, help="stub: wall seconds per VLM call")
    ap.add_argument("--gate", choices=["off", "on"], default="off",
                    help="on = frames must pass a gate before reaching the queue (default: built-in MOG2 change gate)")
    ap.add_argument("--gate-spec", default=None, help="module:factory returning P1's gate callable (see harness/gates.py)")
    ap.add_argument("--gate-threshold", type=float, default=None,
                    help="gate sensitivity, passed to the gate factory as threshold= (built-in MOG2: min foreground fraction, default 0.01)")
    ap.add_argument("--crop-pad", type=float, default=0.15, help="padding added around the gate's bbox when cropping (fraction of box size)")
    ap.add_argument("--prompt-file", default=None, help="llama: text file with the instructions (system message); default = built-in prompt")
    ap.add_argument("--timeout", type=float, default=3600, help="llama: HTTP timeout per call in seconds")
    ap.add_argument("--crop", choices=["off", "on"], default="off", help="on = crop to the gate's bbox before the VLM")
    ap.add_argument("--res", type=int, default=None, help="resize long side of the image sent to the VLM to N px (after crop)")
    ap.add_argument("--layout", choices=["system", "user"], default="system",
                    help="llama: system = instructions in the SYSTEM message, user = image + 'Return the JSON.' (cacheable); user = old single message")
    ap.add_argument("--cache-prompt", choices=["on", "off"], default="on", help="llama: send cache_prompt")
    ap.add_argument("--thinking", choices=["default", "on", "off"], default="default",
                    help="llama: off sends chat_template_kwargs.enable_thinking=false")
    ap.add_argument("--oracle-gate", action="store_true", help="stub: perfect gating (one VLM call per visit)")
    ap.add_argument("--llama-url", default="http://127.0.0.1:8080")
    ap.add_argument("--resize", type=int, default=None, help="deprecated alias of --res")
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="llama: output token limit; must cover thinking + JSON (thinking reached ~570 tokens on the Pi)")
    ap.add_argument("--extra", default=None,
                    help='llama: JSON object merged into every request, e.g. \'{"cache_prompt": false}\'')
    ap.add_argument("--gt", default=None, help="stream ground truth (needed for scoring and for the stub oracle)")
    ap.add_argument("--labels", default=None, help="attribute labels from P4")
    ap.add_argument("--sink", action="append", default=[], metavar="SPEC",
                    help="where posted records go (repeatable): jsonl:PATH | webhook:URL | dashboard:PORT (live page at http://<host>:PORT/)")
    ap.add_argument("--control", action="store_true",
                    help="dashboard gets Start / Stop buttons: nothing runs until Start is pressed; Stop ends the run, Start again "
                         "begins a new one (--out becomes a folder with run_001, run_002, ...). Needs --sink dashboard:PORT")
    ap.add_argument("--no-preview", action="store_true",
                    help="dashboard: do not keep the latest frame for the live preview panel (default: preview on)")
    ap.add_argument("--sink-linger", type=float, default=0.0,
                    help="seconds to keep the dashboard up after the run ends (for the demo)")
    ap.add_argument("--out", required=True, help="run folder (events.jsonl, metrics.json, plots)")
    ap.add_argument("--tag", default="", help="free text stored with the run, e.g. 'baseline' or lineage step name")
    a = ap.parse_args(argv)

    cap = None if a.capacity.lower() == "none" else int(a.capacity)
    sample_fps = a.sample_fps if a.sample_fps else 1.0 / a.interval_s
    drain = float(a.drain_timeout)
    extra = None
    if a.extra:
        try:
            extra = json.loads(a.extra)
        except json.JSONDecodeError as e:
            ap.error(f"--extra is not valid JSON: {e.msg}")
        if not isinstance(extra, dict):
            ap.error("--extra must be a JSON object, e.g. '{\"cache_prompt\": false}'")
    gt = json.loads(Path(a.gt).read_text()) if a.gt else None
    labels = json.loads(Path(a.labels).read_text()) if a.labels else None
    res = a.res if a.res else a.resize
    if a.crop == "on" and a.gate == "off":
        ap.error("--crop on needs --gate on (the gate supplies the bbox); without a bbox the full frame is sent")
    if a.control and not any(x.strip().lower().startswith("dashboard") for x in a.sink):
        ap.error("--control needs a dashboard sink, e.g. --sink dashboard:8000")
    if not a.control and not a.source:
        ap.error("--source is required (or use --control to pick the camera or a video on the dashboard)")

    def is_live(spec):
        return spec.startswith(("camera:", "rtsp://", "http://", "https://"))

    def source_options():
        """What the dashboard offers for the next Start. First = default = the live camera."""
        opts = [{"id": "live", "label": "Live camera", "spec": a.live_source}]
        seen = {a.live_source}
        files = []
        if a.source and a.source not in seen:
            files.append(Path(a.source))
        for d in (a.video_dir or ["streams"]):
            if Path(d).is_dir():
                files += sorted(f for f in Path(d).iterdir() if f.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".m4v"))
        for f in files:
            sp = str(f)
            if sp in seen:
                continue
            seen.add(sp)
            opts.append({"id": "video:" + f.name, "label": "Video: " + f.name, "spec": sp})
        return opts

    def make_pipeline(use_gt=True):
        """A fresh gate + queue + VLM client for ONE run (so a restart never inherits tracker or queue state)."""
        gate = load_gate(a.gate_spec, a.gate_threshold) if a.gate == "on" else (oracle_gate(gt) if (a.oracle_gate and gt and use_gt) else None)
        common = dict(capacity=cap, drop_policy=a.drop_policy, gate=gate, crop=(a.crop == "on"), res=res, crop_margin=a.crop_pad)
        if a.pipeline == "stub":
            return StubVLM(service_s=a.service_s, oracle=oracle_from_gt(gt, labels) if (gt and use_gt) else None, **common)
        prompt = Path(a.prompt_file).read_text().strip() if a.prompt_file else None
        return LlamaServerVLM(url=a.llama_url, prompt=prompt, timeout_s=a.timeout, max_tokens=a.max_tokens, extra=extra, layout=a.layout,
                              cache_prompt=(a.cache_prompt == "on"),
                              thinking={"default": None, "on": True, "off": False}[a.thinking], **common)

    try:
        hub = SinkHub(a.sink, preview=not a.no_preview)
    except ValueError as e:
        ap.error(str(e))
    for d in hub.describe():
        print("sink:", d)

    def execute(out: Path, stop_event=None, spec=None):
        """One complete run: open source, build pipeline, replay, score, close. Returns the run_replay summary."""
        spec = spec or a.source
        live = is_live(spec)
        speed = 1.0 if live else a.speed                     # a live camera always runs in real time
        use_gt = bool(gt) and not live and spec == a.source   # ground truth belongs to the --source video only
        if a.control and a.pipeline == "llama":              # say "server not reachable" on the page, not 200 failed calls
            try:
                urllib.request.urlopen(a.llama_url.rstrip("/") + "/health", timeout=3).read()
            except Exception as exc:
                raise RuntimeError(f"llama-server not reachable at {a.llama_url} ({type(exc).__name__}). Start it first.")
        pipe = make_pipeline(use_gt)
        out.mkdir(parents=True, exist_ok=True)
        src = open_source(spec, a.native_fps)
        log = EventLog(out / "events.jsonl")
        hub.attach(log)
        pipe.preview = hub.preview                            # None unless a dashboard sink is on
        pipe.crops = hub.crops
        if hub.crops is not None:
            hub.crops.reset(out / "crops")                    # picture of each call, also saved next to events.jsonl
        try:
            info = run_replay(src, pipe, log, sample_fps=sample_fps, speed=speed, max_duration_s=a.max_duration,
                              drain_timeout_s=drain, stop_event=stop_event,
                              meta={"tag": a.tag, "argv": sys.argv[1:], "gt": a.gt if use_gt else None, "labels": a.labels if use_gt else None, "source_spec": spec,
                                    "interval_s": a.interval_s, "drain_timeout_s": a.drain_timeout,
                                    "max_tokens": a.max_tokens, "extra": extra})
        finally:
            log.close(); src.close()
        print("replay finished:", info)
        if use_gt:
            res_ = score(read_log(out / "events.jsonl"), gt, labels)
            (out / "metrics.json").write_text(json.dumps({k: v for k, v in res_.items() if k != "_detail"}, indent=2))
            plot_queue(res_, out / "queue_length.png"); plot_ttp(res_, out / "time_to_post.png")
            import csv
            rows = res_["_detail"]["ttp"]
            if rows:
                with open(out / "breakdown.csv", "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
            print(summary_line(res_))
        return info

    out = Path(a.out)
    if a.control:
        opts = source_options()
        ctrl = RunController(lambda n, ev, chosen: execute(out / f"run_{n:03d}", ev, chosen.get("spec")),
                             on_reset=lambda n: hub.reset_views(), sources=opts)
        print("[control] sources on the page:", ", ".join(f"{o['label']} ({o['spec']})" for o in opts))
        hub.state.control = ctrl
        print("[control] open the dashboard and press Start. Ctrl-C quits.")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            ctrl.stop(); ctrl.join(90)
        hub.close()
        return 0

    execute(out)
    if a.sink:
        print("sink stats:", hub.stats())
    hub.finish(a.sink_linger)
    return 0


if __name__ == "__main__":
    sys.exit(main())
