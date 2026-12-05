# Gating chain (P1)

MOG2 change gate -> YOLO person detector (onnxruntime) -> IoU tracker -> each new person goes to the VLM once.
Pure Python + OpenCV + onnxruntime. Same code runs live in the harness and offline over cached detections.

## Install (P3's harness already has --gate / --gate-spec / --crop / --res, so there is no patch any more)
```bash
cp -r gating <repo>/  &&  cp tests/test_gating.py <repo>/tests/        # gating/ next to harness/
pip install onnxruntime onnx                                           # laptop; on the Pi only onnxruntime is needed
python tests/test_gating.py                                            # 11/11 passed
```
Detector (laptop, once): `pip install ultralytics` then `yolo export model=yolo11n.pt format=onnx imgsz=320 opset=12 simplify=True`, rename to `models/yolo11n_320.onnx`, copy to the Pi.

## Run it (P3's flags; my settings come in as environment variables)
```bash
GATE_ONNX=models/yolo11n_320.onnx GATE_MIN_HITS=2 GATE_VISIT_WINDOW=3 GATE_LOG=runs/L2/gate_log.jsonl \
python run_replay.py --source streams/test_01.mp4 --gt streams/test_01.gt.json --labels labels.json \
   --pipeline llama --capacity 1 --drop-policy drop_oldest --sample-fps 4 --speed 1 \
   --gate on --gate-spec gating.chain:make_gate --gate-threshold 0.35 --crop on --res 224 --out runs/L2 --tag L2_gate
```
`--gate-threshold` = detector confidence (the operating-curve knob). The harness crops to the bbox the gate returns.
Environment variables (all optional): GATE_ONNX, GATE_MOTION (0.003), GATE_MIN_HITS (2), GATE_VISIT_WINDOW (0 = off),
GATE_REID (off), GATE_MIN_AREA (0.01), GATE_SETTLE (0), GATE_THREADS (1), GATE_LOG (per-frame gate log, written at exit).
Pin the Pi: detector on its own core (`GATE_THREADS=1`, harness `taskset -c 0`, llama-server on cores 1-3).

## How it decides (per sampled frame)
1. Change gate: MOG2 on a 320x240 copy. The detector runs only if foreground >= `motion_thr`, or a track is still alive.
2. Detector: person boxes with score >= `conf` and area >= `min_box_area` of the frame.
3. Tracker: greedy IoU match; at low frame rates a centre-distance fallback keeps fast walkers on one track.
4. Send: a track with >= `min_hits` detections and age >= `settle_s` goes to the VLM exactly once.
5. Same visit: a new track starting 0..`visit_window_s` after a sent track ended is suppressed. With `--gate-reid` it is
   suppressed only if its HSV upper/lower-body signature is close (distance <= thr) to the earlier person. Overlapping
   tracks are never the same visit (two people on screen at once are two people).
6. `--crop on`: the frame sent is the padded best crop so far (quality = score x sqrt(area) x edge penalty).

## Parameters
| Setting (env var, except the threshold) | Default | Effect |
|---|---|---|
| `--gate-threshold` (flag) | 0.35 | main operating-curve knob: lower = more invocations and false triggers, higher = missed entries |
| `GATE_MOTION` | 0.003 | foreground fraction that wakes the detector (power saving) |
| `GATE_MIN_HITS` | 2 | detections before a person counts; 1 = fastest but noisier |
| `GATE_VISIT_WINDOW` | 0 | seconds; suppresses repeat passes, but also swallows a DIFFERENT person who arrives that soon |
| `GATE_REID` | off | appearance check that makes the window safe; try 0.3 |
| `GATE_SETTLE` | 0 | wait for a better crop; adds this much to time-to-post |
| `GATE_MIN_AREA` | 0.01 | smallest person box (fraction of frame); 0.01 ~ the 2% foreground the ground truth uses for "entry" |

## Offline sweep (no Pi, no VLM)
```bash
python -m gating.sweep --source streams/test_01.mp4 --gt streams/test_01.gt.json --onnx models/yolo11n_320.onnx \
    --sample-fps 4 --out runs/gate_sweep
```
Caches detections once, then evaluates every setting in seconds with the harness's own scorer, as if a perfect VLM
sat behind the gate. Writes `curve_conf.csv`, `operating_curve_*.png`, `grid.csv`, `best.json`, and `power_runs.json`
(three settings for the Pi: permissive, balanced, strict; each has an `env` part and a `flags` part). The Pi supplies the power axis.
`python -m gating.crops` is a function (`gating.crops.extract_crops`): best 3 crops per track named `<subject>_<portal>_<n>.jpg`.

## Known limits
- The gate runs inside `offer()` on the harness thread. At 4 fps and 4x speed the budget is 62 ms; check `late_frames` in `metrics.json` (must be 0).
- MOG2 absorbs a person who stands still; that is why the detector keeps running while any track is alive.
- A time-only visit window trades duplicates for missed entries (see `test_time_window_trade_off`); re-id removes most of that cost.
- Far-away people (small boxes) are ignored below `min_box_area`; the ground truth's entry time is when the person is already large.
- The detector INT8 step (required by the spec) is not done here yet.
