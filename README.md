# A2 replay harness (P3)

Serves recorded streams through the same interface as the live camera, paces them by wall clock at the sampled
rate without waiting for the pipeline, drops and logs frames that arrive while it is busy, timestamps every frame and
record, and scores a run against ground truth and attribute labels. Interfaces: [INTERFACES.md](INTERFACES.md).

## Layout
```
harness/
  schema.py     attribute vocabulary, Frame, VLM-output parser
  sources.py    VideoFileSource, ImageSequenceSource (folder / frame list), CameraSource (USB, RTSP, MJPEG)
  replay.py     wall-clock pacer, speed-up, PipelineContext (what pipelines report through)
  pipelines.py  QueuedVLMPipeline (queue + drop policy + gate), StubVLM (no model), LlamaServerVLM
  events.py     JSONL event log
  scoring.py    all per-change metrics
  plots.py      queue length and time-to-post plots
run_replay.py   run a stream or camera through a pipeline (scores it if --gt is given)
score_run.py    re-score an existing run
tests/          synthetic stream generator + end-to-end tests with known answers
```

## Setup (Pi 5 or laptop)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # opencv-python-headless, numpy, matplotlib (Python 3.9+)
python tests/test_harness.py         # 11 tests, about 2 min; must print 11/11 passed
```

## Typical runs
```bash
# 1. Harness only, no model: synthetic or composed stream, stub VLM taking 3 s per call
python run_replay.py --source streams/test_01.frames.txt --gt streams/test_01.gt.json --labels labels.json \
    --pipeline stub --service-s 3 --capacity 0 --sample-fps 2 --speed 1 --out runs/stub_1x

# 2. Baseline (P2): llama-server running Qwen3.5-2B (BF16 decoder, F16 mmproj), one full frame every 30 s,
#    unbounded queue, no gating, real time, wait for the queue to empty at the end
python run_replay.py --source streams/test_01.frames.txt --gt streams/test_01.gt.json --labels labels.json \
    --pipeline llama --llama-url http://127.0.0.1:8080 --interval-s 30 --capacity none --speed 1 \
    --max-tokens 2048 --extra '{"cache_prompt": false}' --drain-timeout inf --tag baseline --out runs/baseline_1x

# 3. Live camera through the same interface (P4)
python run_replay.py --source camera:0 --pipeline llama --sample-fps 1 --capacity 0 --max-duration 120 --out runs/live

# Re-score a run (e.g. after a scoring fix) without re-running it
python score_run.py --log runs/baseline_1x/events.jsonl --gt streams/test_01.gt.json --labels labels.json
```
Each run folder gets `events.jsonl` (everything that happened), `metrics.json`, `queue_length.png`, `time_to_post.png`.

## Record sink and live dashboard (the spec's "log sink")

Every record the VLM pipeline posts can also be sent somewhere while the run is going. Sinks only listen to the event
log, so a slow or broken sink cannot slow the VLM or crash the run (`harness/sinks.py`, tests in `tests/test_sinks.py`).

| `--sink` | what it does |
|---|---|
| `jsonl:PATH` | one JSON record per line, written as records arrive |
| `webhook:URL` | HTTP POST of each record as JSON (background thread, 1 retry, failures counted in "sink stats") |
| `dashboard:PORT` | live page at `http://<pi-or-laptop>:PORT/` (JSON at `/api/state`): records as they arrive with attributes, latency, per-record stages (gate, queue wait, encoder+prefill, decode, post), queue length, drops, the replay speed-up |

`--sink` can be repeated. `--sink-linger 60` keeps the dashboard up for 60 s after the run ends (demo). Example:

```bash
python run_replay.py --source streams/demo.frames.txt --gt streams/demo.gt.json --labels streams/labels.json \
    --pipeline llama --sample-fps 4 --speed 1 --gate on --gate-spec gating.chain:make_gate --crop on --res 224 \
    --sink dashboard:8000 --sink jsonl:runs/demo/records.jsonl --sink-linger 60 --out runs/demo
# on a laptop in the same network: open http://<pi-ip>:8000/
```
Posted record: `record_id, call_id, frame_id, stream_time_s, posted_at_stream_s, posted_at_utc, latency_since_frame_s,
parse_ok, person{upper_color, lower_color, outerwear, bag, glasses} | null, speed, tag`.

## Settings that matter

| Flag | Meaning |
|---|---|
| `--interval-s 30` or `--sample-fps 2` | how often a frame is handed to the pipeline (stream time) |
| `--capacity none / 0 / N` | queue: unbounded (baseline) / no queue (drop while busy) / bounded |
| `--drop-policy reject_new / drop_oldest` | what a full bounded queue does |
| `--speed 1 / 2 / 4` | replay speed-up; time-to-post and drops must come from 1x |
| `--drain-timeout inf / N` | end-of-stream behaviour (below) |
| `--max-tokens 2048` | llama: output limit (default 2048); must cover thinking + JSON. Calls that hit it are logged with `truncated: true` and counted in `metrics.json` → `vlm.truncated_calls` |
| `--extra '{"cache_prompt": false}'` | llama: JSON merged into every request. `cache_prompt: false` stops llama-server reusing the previous prompt's KV cache, so every call pays its full prefill cost (fair per-record cost measurement) |

## How it calls the VLM (`--pipeline llama`)

`harness/pipelines.py: LlamaServerVLM` sends each frame to a running llama.cpp `llama-server`
(started with the model GGUF and `--mmproj`) through its OpenAI-compatible endpoint:

```
POST http://127.0.0.1:8080/v1/chat/completions
{"messages": [{"role": "user", "content": [
     {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<frame as JPEG>"}},
     {"type": "text", "text": "<record prompt>"}]}],
 "max_tokens": 2048, "temperature": 0, <fields from --extra>}
```

- The frame is sent at native resolution unless `--resize N` is given (long side in pixels).
- It returns the model's text (any `reasoning_content`, i.e. thinking, is kept inside `<think>` tags for logging)
  plus llama-server's timings (`prompt_n`, `prompt_ms`, `predicted_n`, `predicted_ms`) and the HTTP round trip,
  which are logged with every call.
- Calls run one at a time on a worker thread behind the queue. Chat-template options (e.g. turning thinking off)
  go in the `extra` request fields, or are set when llama-server is started.
- A different VLM runner plugs in by subclassing `QueuedVLMPipeline` and implementing
  `describe_frame(frame) -> raw_text` (INTERFACES.md §6).

**Parsing** (`harness/schema.py: parse_vlm_output`): drops `<think>…</think>`, then finds the first `[...]` block
that is valid JSON and looks like a list of persons (so a sentence before the JSON, or stray brackets such as
"[image 1]", are skipped), falling back to a `{...}` object. Output with no usable JSON is logged as one
*invalid record* and counted, never silently dropped.

## End of the stream

When the last frame has been served, the harness stops offering frames and waits for the pipeline to finish:

- `--drain-timeout inf` (default): waits until the queue is empty and the last call has finished. Every queued frame is
  described; records posted after the stream ended are counted (`end_of_stream.records_posted_after_stream_end`) and
  keep their full time-to-post. Use this for the baseline, so a slow pipeline shows up as long time-to-post rather
  than as missed entries.
- `--drain-timeout N`: waits at most N wall seconds. Frames still queued are logged as dropped
  (`unfinished_at_end`), and any entry that never got a record counts as **missed** in entry recall.

Either way, an entry with no posted record by the end of the run is a missed entry; `metrics.json` reports how
many frames were left unfinished and how long the drain took.

## Notes for the Pi
- The harness decodes video and competes for CPU with the VLM. Pin it away from the VLM's cores, e.g.
  `taskset -c 0 python run_replay.py ...` with llama-server on cores 1–3, and record the pinning with the run (`--tag`).
- `late_frames` in metrics.json counts frames the harness itself served late; it should be 0. If not, the harness is
  starved of CPU and the run's drop and time-to-post numbers are not trustworthy.
- Report time-to-post and dropped frames from **1×** runs (INTERFACES.md §9).
