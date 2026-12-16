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
import argparse, json, sys
from pathlib import Path

from harness import SinkHub, load_gate, EventLog, open_source, run_replay, StubVLM, LlamaServerVLM, read_log, score, summary_line, build_visits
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
    ap.add_argument("--source", required=True, help="video file, image folder, frame-list .txt, camera:N, rtsp://, http://")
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
    gate = load_gate(a.gate_spec, a.gate_threshold) if a.gate == "on" else (oracle_gate(gt) if (a.oracle_gate and gt) else None)
    common = dict(capacity=cap, drop_policy=a.drop_policy, gate=gate, crop=(a.crop == "on"), res=res, crop_margin=a.crop_pad)
    if a.pipeline == "stub":
        pipe = StubVLM(service_s=a.service_s, oracle=oracle_from_gt(gt, labels) if gt else None, **common)
    else:
        prompt = Path(a.prompt_file).read_text().strip() if a.prompt_file else None
        pipe = LlamaServerVLM(url=a.llama_url, prompt=prompt, timeout_s=a.timeout, max_tokens=a.max_tokens, extra=extra, layout=a.layout,
                              cache_prompt=(a.cache_prompt == "on"),
                              thinking={"default": None, "on": True, "off": False}[a.thinking], **common)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    src = open_source(a.source, a.native_fps)
    log = EventLog(out / "events.jsonl")
    try:
        hub = SinkHub(a.sink)
    except ValueError as e:
        ap.error(str(e))
    hub.attach(log)
    for d in hub.describe():
        print("sink:", d)
    try:
        info = run_replay(src, pipe, log, sample_fps=sample_fps, speed=a.speed, max_duration_s=a.max_duration,
                          drain_timeout_s=drain,
                          meta={"tag": a.tag, "argv": sys.argv[1:], "gt": a.gt, "labels": a.labels,
                                "interval_s": a.interval_s, "drain_timeout_s": a.drain_timeout,
                                "max_tokens": a.max_tokens, "extra": extra})
    finally:
        log.close(); src.close()
    print("replay finished:", info)
    if gt:
        res = score(read_log(out / "events.jsonl"), gt, labels)
        (out / "metrics.json").write_text(json.dumps({k: v for k, v in res.items() if k != "_detail"}, indent=2))
        plot_queue(res, out / "queue_length.png"); plot_ttp(res, out / "time_to_post.png")
        import csv
        rows = res["_detail"]["ttp"]
        if rows:
            with open(out / "breakdown.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        print(summary_line(res))
    if a.sink:
        print("sink stats:", hub.stats())
    hub.finish(a.sink_linger)
    return 0


if __name__ == "__main__":
    sys.exit(main())
