# A2: Event-triggered VLM logging on a Raspberry Pi 5 
Contents: [Layout](#repository-layout) · [Versions](#versions-and-hardware) · [Setup](#setup) ·
[Run](#running-final-system) · [Results](#results) · [Reference](#reference-flags-and-settings) ·
[Data and models (Drive)](#data-and-models-google-drive) · [Data notes](#data-availability)

---

## Repository layout

```
harness/        replay harness: sources (video, frame list, camera, MJPEG), wall-clock pacer, queue + drop policy,
                llama-server client, answer parser, scoring, plots, sinks (jsonl / webhook / dashboard)
gating/         gate: MOG2 change gate, YOLO ONNX detector, IoU tracker, re-ID (colour histogram or OSNet),
                crop choice, offline sweep (gating.sweep), crop extraction (gating.crops)
run_replay.py   run a stream or camera through a pipeline; scores it if --gt is given
score_run.py    re-score an existing run from its events.jsonl
demo/           run_demo.sh: one-command demo on the Pi (server + gate + VLM + dashboard)
prompts/        prompt_v2.txt (final) and the answer-format variants tried in M3
tools/m2/       Pi step runner (pi_step.sh: power + memory logging), lineage row, host resolution sweep
tools/m3/       42-crop evaluator, grammars, LoRA merge, mixed-precision builder, duplicate diagnostics,
                jitter test, Kaggle grid + LoRA notebook; tools/m3/reid/ = OSNet export + calibration;
                tools/m3/patches/ = the code patches as applied on the Pi (already part of this code)
tests/          synthetic-stream end-to-end tests with known answers (harness, gating, sinks, control, preview)
results/        m2/ (M2 lineage + host sweep), m3/ (Pi runs, L18–L21 summary), m3_kaggle_patched/ (host grid + LoRA),
                p4/ (first LoRA attempt); every run folder is explained in results/README.md
figures/        architecture diagram script, stage latency and queue plots
A2_dataset.ipynb, a2_dataset_tools.zip   dataset pipeline: download, review, ground truth, compose test streams
INTERFACES.md   harness contract: clocks, events, metric definitions
```

## Versions and hardware

| Item | Value |
|---|---|
| Board | Raspberry Pi 5, 8 GB (4× Cortex-A76), 27 W supply, active cooler |
| llama.cpp (Pi) | commit `239242322dc24e8c15a458b1beae5064e3358cf8`, `CMAKE_BUILD_TYPE=Release`, default CPU flags |
| llama.cpp (host sweeps, M2) | commit `c3e91d61a262592ee475a3f8fd4c48253a0e4432` (MacBook, Metal) |
| ONNX Runtime | 1.32.0 (detector and OSNet, CPU, 1 thread) |
| Python packages | `requirements.txt` (OpenCV headless ≥ 4.8, NumPy ≥ 1.24, Matplotlib ≥ 3.7, ONNX Runtime ≥ 1.17, openpyxl) |
| VLM | Qwen3.5-2B (`Qwen/Qwen3.5-2B`), GGUF converted at the Pi commit |
| LoRA teacher | Qwen3.5-9B Q4_K_M (`unsloth/Qwen3.5-9B-GGUF`), Kaggle T4 |
| Detector | YOLO11n, ONNX opset 12, 320 px, INT8 (static PTQ, QDQ) |
| Re-ID | OSNet x0.25 trained on MSMT17 (from torchreid 0.2.5, MIT), ONNX, 512-d embedding, FP32 |
| CPU pinning | harness + gate on core 0 (`taskset -c 0`), llama-server on cores 1–3 (`taskset -c 1-3 … -t 3`) |

## Setup

### 1. Harness (Pi or laptop)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_harness.py        
python tests/test_gating.py         
```

### 2. llama.cpp on the Pi
```bash
git clone https://github.com/ggml-org/llama.cpp ~/a2/llama.cpp && cd ~/a2/llama.cpp
git checkout 239242322dc24e8c15a458b1beae5064e3358cf8
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 4
```

### 3. Models (`~/a2/models/`)
Every GGUF is built from the Hugging Face weights with `convert_hf_to_gguf.py` at the Pi commit, so the Pi build can load it.
```bash
L=~/a2/llama.cpp; M=~/a2/models
huggingface-cli download Qwen/Qwen3.5-2B --local-dir $M/qwen3.5-2b-hf
python3 $L/convert_hf_to_gguf.py $M/qwen3.5-2b-hf --outfile $M/qwen3.5-2b-bf16.gguf --outtype bf16      # M2 decoder
python3 $L/convert_hf_to_gguf.py $M/qwen3.5-2b-hf --outfile $M/qwen3.5-2b-q8_0.gguf --outtype q8_0      # L7–L13 decoder
python3 $L/convert_hf_to_gguf.py $M/qwen3.5-2b-hf --mmproj --outfile $M/mmproj-qwen3.5-2b-f16.gguf --outtype f16
python3 $L/convert_hf_to_gguf.py $M/qwen3.5-2b-hf --mmproj --outfile $M/mmproj-qwen3.5-2b-q8_0.gguf --outtype q8_0   # final encoder
```
Other decoder types: convert with `--outtype f16`, then `$L/build/bin/llama-quantize <f16.gguf> <out.gguf> Q6_K|Q4_K_M`.

**LoRA model:** Run `tools/m3/kaggle_p4_grid_lora.ipynb` on Kaggle (GPU T4, Internet on, ~2–3.5 h). It labels
train-split crops with the 9B teacher, trains LoRA r16 / alpha 32 on the 2B decoder's projections (186 layers, 0.75 % of
weights; fp32, 3 epochs, lr 1e-4, loss on answer tokens only) and saves the adapter. On the Pi, merge it into the
full-precision weights, then convert and quantize:
```bash
python3 tools/m3/merge_lora_pi.py --base $M/qwen3.5-2b-hf --adapter ~/a2/lora_adapter --out $M/qwen3.5-2b-lora-hf
bash tools/m3/mixprec.sh   # LoRA F16 GGUF -> Q8_0 / Q6_K / Q4_K_M / mix_ffn8 / mix_mixer8; bench + 42-crop score each
```
The final decoder `mix_mixer8` is Q4_K_M with every token-mixer matrix (6 full-attention + 18 linear-attention layers) kept at Q8_0:
```bash
$L/build/bin/llama-quantize --tensor-type attn_q=q8_0 --tensor-type attn_k=q8_0 --tensor-type attn_v=q8_0 \
  --tensor-type attn_output=q8_0 --tensor-type attn_qkv=q8_0 --tensor-type attn_gate=q8_0 --tensor-type ssm_out=q8_0 \
  $M/qwen3.5-2b-lora-f16.gguf $M/qwen3.5-2b-lora-mix_mixer8.gguf Q4_K_M
```

**Detector (laptop, once):**
```bash
pip install ultralytics onnx
yolo export model=yolo11n.pt format=onnx imgsz=320 opset=12 simplify=True     # rename to models/yolo11n_320.onnx
```
INT8: ONNX Runtime static post-training quantization (QDQ) of `yolo11n_320.onnx`, calibrated on frames from the dev
streams → `models/yolo11n_320_int8.onnx`. Copy both to `models/` on the Pi.

**Re-ID model (once; needs torch + onnx).** From the repo root:
```bash
python3 tools/m3/reid/export_osnet.py     # downloads OSNet x0.25 MSMT17 weights, writes models/osnet_x0_25_msmt17.onnx
```

### 4. Streams
`A2_dataset.ipynb` (tools in `a2_dataset_tools.zip`) downloads the source footage, builds the reviewed ground truth and
composes the streams into `streams/`: `test_01`, `test_02`, `test_03`, `demo_01`, `crowded_01/02` and low-light `g2–g4`,
each as `.frames.txt`/`.mp4` with `.gt.json`; attribute labels in `streams/labels.json`. `streams/` is not committed (size);
the finished streams can be downloaded from the [Drive folder](#data-and-models-google-drive) instead.

## Running final system

**Server (Pi):**
```bash
taskset -c 1-3 ~/a2/llama.cpp/build/bin/llama-server -m ~/a2/models/qwen3.5-2b-lora-mix_mixer8.gguf \
  --mmproj ~/a2/models/mmproj-qwen3.5-2b-q8_0.gguf -t 3 -np 1 -c 4096 --no-repack --port 8080
```
`-np 1 -c 4096` replaces the defaults (4 slots, ~242k context), which reserved ~2.8 GB of unused KV cache. `--no-repack` avoids keeping a second, repacked copy of the weights.

**Final config on a recorded stream, scored:**
```bash
export GATE_ONNX=models/yolo11n_320_int8.onnx GATE_THREADS=1 GATE_MIN_HITS=2 GATE_VISIT_WINDOW=3 GATE_MIN_AREA=0.034 \
       GATE_REID_MODEL=models/osnet_x0_25_msmt17.onnx GATE_REID=0.17 PER_TRACK=1 STUB_RECORDS=1
taskset -c 0 python3 run_replay.py --source streams/test_01.frames.txt --gt streams/test_01.gt.json \
  --labels streams/labels.json --pipeline llama --llama-url http://127.0.0.1:8080 --speed 1 \
  --prompt-file prompts/prompt_v2.txt --layout system --cache-prompt on --thinking off \
  --extra "$(cat tools/m3/grammar_extra2.json)" --capacity 1 --drop-policy drop_oldest \
  --sample-fps 4 --gate on --gate-spec gating.chain:make_gate --gate-threshold 0.25 --crop on --res 224 \
  --out runs/L21 --tag L21_osnet
```

**Live demo** (dashboard with Start/Stop, live camera or a recorded video):
```bash
MODEL=~/a2/models/qwen3.5-2b-lora-mix_mixer8.gguf GATE_REID_MODEL=models/osnet_x0_25_msmt17.onnx GATE_REID=0.17 \
GATE_ONNX=models/yolo11n_320_int8.onnx CAM=http://<laptop-ip>:8090/cam.mjpg bash demo/run_demo.sh control
```
Open the printed URL from a laptop on the same network. Other modes: `bash demo/run_demo.sh replay <frames.txt> [gt.json]`,
`camera` (`camera:0`); `DRY=1` prints the commands only. A Mac webcam can be served as MJPEG with
`ffmpeg -f avfoundation -framerate 30 -video_size 1280x720 -i "0" -vf "crop=960:720,scale=800:600,fps=10" -q:v 5 -f mpjpeg -listen 1 http://0.0.0.0:8090/cam.mjpg`.

Each run folder gets `events.jsonl` (everything that happened), `metrics.json`, `breakdown.csv`, `queue_length.png` and
`time_to_post.png`. Re-score without re-running: `python score_run.py --log runs/X/events.jsonl --gt … --labels …`
(prefix `SCORE_MATCH=one_to_one` for one-to-one matching).

Each lineage step adds one change on top of the last kept step, on `test_01` at 1× (time-to-post and drops are only valid
at 1×). `tools/m2/pi_step.sh <step> <command>` runs a step with the power logger and memory poller and prints its lineage
row (`tools/m2/step_summary.py`). Shared parts:
```bash
S="--source streams/test_01.frames.txt --gt streams/test_01.gt.json --labels streams/labels.json --pipeline llama --speed 1 \
   --prompt-file prompts/prompt_v2.txt --layout system --cache-prompt on --thinking off --capacity 1 --drop-policy drop_oldest"
G="--sample-fps 4 --gate on --gate-spec gating.chain:make_gate"
export GATE_THREADS=1 GATE_MIN_HITS=2 GATE_VISIT_WINDOW=3
tools/m2/pi_step.sh L4 taskset -c 0 python3 run_replay.py $S $G --gate-threshold 0.35 --crop on --res 224 --out runs/L4 --tag L4_res_224
```

| Step | Server model (decoder / encoder) | Harness change |
|---|---|---|
| Base | BF16 / F16, server defaults | full frame every 30 s, unbounded queue, thinking on: `--interval-s 30 --capacity none --max-tokens 2048 --extra '{"cache_prompt": false}' --drain-timeout inf` |
| L1 | BF16 / F16, `-np 1 -c 4096` | `$S --interval-s 30` |
| L2, L3, L4 | BF16 / F16 | `GATE_ONNX=models/yolo11n_320.onnx`, `$G --gate-threshold 0.35`; then `+ --crop on`; then `+ --res 224` |
| L5, L6 | BF16 / F16 | `GATE_REID=0.4`; L6 adds `--extra "$(cat tools/m2/schema_extra.json)"` (alt: `--res 384`) |
| L7, L7b | Q8_0 / F16 (L7b `--no-repack`) | L6 command |
| L8, L9 | Q4_K_M / F16; Q8_0 / Q8_0 | L6 command |
| L10, L10b | Q8_0 / Q8_0 | `--extra "$(cat tools/m3/grammar_extra.json)"`, then `grammar_extra2.json` (≥ 1 person) |
| L11 | Q8_0 / Q8_0 | `GATE_ONNX=models/yolo11n_320_int8.onnx` |
| L12 | Q6_K / Q8_0 | L11 command |
| L13, L13b, L13c | Q8_0 / Q8_0 | answer formats: `prompt_v3_kv.txt` + `grammar_kv.json`; `prompt_v3b_kv.txt` + `grammar_kv2.json`; `prompt_v3c_obj.txt` + `grammar_obj.json` |
| L14 | LoRA Q8_0 / Q8_0 | L11 command with `--gate-threshold 0.25` |
| L15, L16 | LoRA Q8_0 / Q8_0 | `GATE_VISIT_WINDOW=0 GATE_REID=0.3`; L16 adds `PER_TRACK=1 STUB_RECORDS=1` (crowd mode) |
| L17 | LoRA Q8_0 / Q8_0 | `GATE_VISIT_WINDOW=3 GATE_REID=0.4 GATE_MIN_AREA=0.034 PER_TRACK=1 STUB_RECORDS=1` |
| L18 | LoRA mix_mixer8 / Q8_0 | L17 command |
| L19, L20 | LoRA mix_mixer8 / Q8_0 | L17 with `GATE_REID=0.35 GATE_REID_WINDOW=60`; then `GATE_REID=0.3` |
| **L21** | LoRA mix_mixer8 / Q8_0 | the [final config](#running-final-system) |

Other experiments:
- **42 held-out crops** (accuracy, hallucination, decode time per model or answer format; 7 labelled test-split people,
  192 scored answers), with the server running:
  `python3 tools/m3/crop_eval.py --tag NAME --prompt prompts/prompt_v2.txt --grammar tools/m3/grammar_extra2.json`
- **Host accuracy grid** (BF16 / Q8_0 / Q4_K_M decoder × F16 / Q8_0 encoder) and LoRA: `tools/m3/kaggle_p4_grid_lora.ipynb` → `results/m3_kaggle_patched/`
- **Gate operating curve** (no Pi, no VLM): `python -m gating.sweep --source streams/test_01.mp4 --gt streams/test_01.gt.json --onnx models/yolo11n_320.onnx --sample-fps 4 --out runs/gate_sweep`
- **Gate power** (stub VLM): `run_replay.py … --pipeline stub --service-s 0.01 … --gate-threshold 0.25|0.35|0.5` → `results/m2/pi_runs/G_*`
- **Host resolution sweep**: `tools/m2/sweep.sh` + `score_sweep.py` → `results/m2/host_sweep/`
- **Answer noise floor**: `python3 tools/m3/jitter_test.py --run runs/L11` (a 2 px box shift changes some answer in 44 % of crops)
- **Re-ID calibration**: `python3 tools/m3/reid/calib_reid.py streams/test_01.mp4 streams/test_01.gt.json`
- **Duplicates / false records**: `python3 tools/m3/dupdiag.py runs/X`
- **Other streams**: the final command with `--source streams/{test_02,test_03,demo_01,crowded_01,…}`

## Results

**Final system (L21) on the Pi 5, 1×:**

| Metric | Value |
|---|---|
| Doorway, test_01 | 12/12 visits, 0 duplicates, 0 false records |
| Attribute accuracy / hallucination (42 crops) | 0.885 / 0.029 (base model: 0.771 / 0.181) |
| Time-to-post, median (same model, L18) | 6.4 s (baseline 1639 s) |
| Decode per record | 3.75 s, ~29 tokens |
| llama-server peak memory | 2.06 GB (baseline 7.24 GB) |
| Energy per VLM call (L14–L17, same server setup) | ~0.05 kJ (baseline 3.09 kJ per record) |
| Thermal | no throttling in any logged run (max 66 °C) |

**Lineage** (test_01, visits out of 12; accuracy/hallucination from the stream unless marked "crops"):

| Step | Change | Visits | TTP (s) | Acc / halluc | Memory (GB) | Decision |
|---|---|---|---|---|---|---|
| Base | Full frame / 30 s, BF16, thinking on | 1 | 1639 | – | 7.24 | – |
| L1 | 1 slot + 4k ctx, cached prompt, thinking off, queue 1 | 0 | – | – | 4.83 | Kept |
| L2 | + gate | 2 | 823 | 0.89 / 0.17 | 4.99 | Kept |
| L3 | + crop | 3 | 270 | 0.85 / 0.25 | 5.17 | Kept |
| L4 | + 224 px | 3 | 139 | 0.93 / 0.00 | 5.22 | Kept |
| L5 | + re-ID 0.4 | 3 | 139 | 0.93 / 0.00 | 5.22 | Kept |
| L6 | + JSON schema | 4 | 133 | 0.83 / 0.11 | 5.24 | Kept |
| L7, L7b | decoder Q8_0; + no-repack | 11 | 15.9, 16.6 | 0.84 / 0.15 | 4.86, 2.91 | Kept (L7b) |
| L8 | decoder Q4_K_M | 11 | 12.5 | 0.80 / 0.15 | 2.20 | Dropped |
| L9 | encoder Q8_0 | 11 | 14.6 | 0.84 / 0.15 | 2.61 | Kept |
| L10b | compact grammar, ≥ 1 person | 11 | 10.8 | 0.86 / 0.15 | 2.61 | Kept |
| L11 | detector INT8 | 11 | 10.4 | 0.78 / 0.30 | 2.61 | Kept |
| L12 | decoder Q6_K | – | 9.7 | – | 2.17 | Superseded |
| L13c | bare-object answer format | – | 9.0 | 0.82 (crops) | – | Superseded |
| L14 | LoRA (Q8_0) | 11 | 7.7 | 0.94 / 0.00 | 2.59 | Kept |
| L15, L16 | crowd gate; + per-track + stubs | 12 | 7.8, 7.7 | 0.95 / 0.00 | 2.59 | Crowd mode |
| L17 | doorway gate (3 s window, re-ID 0.4, min box) | 11 | 7.7 | 0.94 / 0.00 | 2.59 | Kept |
| L18 | mixed precision mix_mixer8 | 11 | 6.4 | 0.885 / 0.029 (crops) | 2.05 | Kept |
| L19 | histogram re-ID 0.35, 60 s window | 8 | – | – | – | Dropped |
| L20 | histogram re-ID 0.3 | 48/48 on 4 streams, 13 dup | – | – | – | Alternative |
| **L21** | **OSNet re-ID 0.17** | **12** (47/48 on 4 streams) | – | 0.885 / 0.029 (crops) | 2.06 | **Final** |

Other conditions: low light (LoRA + L16 gate) g2 12/12 (0.89 / 0.03), g3 12/12 (0.78 / 0.00), g4 10/12 (0.77 / 0.00).
Crowded stream (50 people): 40/50 in crowd mode with one-to-one scoring (`results/m3/pi_runs/FINAL16_crowded_o2o`); the
doorway config, tuned for one person at a time, gets 8/50.
Per-run metrics: `results/m2/A2_M2_lineage.xlsx`, `results/m*/pi_runs/<step>/` (`lineage_row.json`, `metrics.json`),
`results/m3/pi_runs/L1x.log`, `results/m3/L18_L21_summary.md`.

## Reference: flags and settings

**run_replay.py**

| Flag | Meaning |
|---|---|
| `--source` | `.mp4`, `.frames.txt`, image folder, `camera:N`, RTSP or MJPEG URL |
| `--interval-s 30` / `--sample-fps 4` | how often a frame is offered (stream time) |
| `--capacity none/0/N`, `--drop-policy reject_new/drop_oldest` | unbounded / no queue / bounded queue, and what a full queue does |
| `--speed 1/2/4` | replay speed-up (report time-to-post and drops from 1×) |
| `--gate on --gate-spec gating.chain:make_gate --gate-threshold T` | gate chain; threshold = detector confidence |
| `--crop on --res N` | crop to the gate's box (+15 %); resize the long side to N px |
| `--layout system`, `--cache-prompt on`, `--thinking off` | instructions in the system message, reuse its KV cache, no thinking |
| `--extra JSON` | merged into every request (grammar, `cache_prompt`, …) |
| `--max-tokens`, `--drain-timeout inf/N` | output limit; end-of-stream wait (frames still queued count as missed) |
| `--sink jsonl:PATH / webhook:URL / dashboard:PORT`, `--sink-linger S` | record sinks; dashboard at `http://<pi>:PORT/` |
| `--control --live-source URL --video-dir DIR` | dashboard Start/Stop mode (used by the demo) |

**Environment variables** (off / default unless set)

| Variable | Default | Effect |
|---|---|---|
| `GATE_ONNX` | – | detector model |
| `GATE_MOTION` | 0.003 | foreground fraction that wakes the detector |
| `GATE_MIN_HITS` | 2 | detections before a track counts as a person |
| `GATE_MIN_AREA` | 0.01 | smallest person box (fraction of frame) |
| `GATE_VISIT_WINDOW` | 0 | a new track 0..N s after a sent track ended may be the same visit |
| `GATE_REID` | off | appearance distance below which that new track is the same person (histogram: Bhattacharyya; OSNet: cosine) |
| `GATE_REID_WINDOW` | 30 | how far back (s) the re-ID check looks |
| `GATE_REID_MODEL` | off | ONNX re-ID model; replaces the colour-histogram signature with an OSNet embedding |
| `GATE_SETTLE`, `GATE_THREADS`, `GATE_LOG` | 0, 1, – | wait for a better crop; detector threads; per-frame gate log |
| `PER_TRACK` | 0 | several new people at once: describe the largest, stub the rest |
| `STUB_RECORDS` | 0 | a person whose frame was evicted from the queue still gets a record (attributes "unknown") |
| `SCORE_MATCH` | time | `one_to_one`: each record is credited to at most one person |
| `USER_TEXT` | "Return the JSON." | user text sent with the image |

**How the gate decides (per sampled frame):** MOG2 on a 320×240 copy wakes the detector (which keeps running while any
track is alive) → person boxes above the confidence and minimum area → greedy IoU tracker with a centre-distance fallback
→ a track with `MIN_HITS` detections is sent once, as its best crop so far (score × √area × edge penalty) → a new track
starting soon after a sent one is suppressed only if re-ID says it is the same person. Overlapping tracks are always
different people.

**Time-to-post breakdown** (`metrics.json` → `stages`): capture delay → `gate_ms` → `queue_wait_s` → `prep_ms` (crop,
resize, JPEG) → `encode_prefill_ms` + `decode_ms` (llama-server timings) → `post_s`. `late_frames` must be 0; otherwise
the harness was starved of CPU and that run's drop and time-to-post numbers are not valid. Definitions: `INTERFACES.md`.

## Data and models (Google Drive)

Files too large for the repo: https://drive.google.com/drive/folders/1h9MYBLaDuY48A48mP4FaL6ENeLyrtj3C

| Item | Contents |
|---|---|
| `streams/` | composed test streams (frames / video + `.gt.json` ground truth, `labels.json`); copy to `streams/` in the repo |
| `models/` | model files; copy to `models/` (detector, re-ID) or `~/a2/models/` (GGUFs) |
| `index/`, `split.json` | dataset index and the train / dev / test split of people |
| `review_results.csv`, `crowd_entries.csv` | manual review answers and crowd entry labels used to build the ground truth |
| `handoff/`, `p1_out/`, `gating/` | dataset hand-off package, P1's outputs and gating package |
| `a2_dataset_tools.zip` | the `a2data` dataset tools used by `A2_dataset.ipynb` |

## Data availability

- **Full run folders** (`events.jsonl`, `metrics.json`, plots): baseline to L11, gate power runs, crowd, low-light and demo_01 runs.
- **L12–L17**: the printed lineage row (`results/m3/pi_runs/L1x.log`) plus power and memory logs.
- **L18–L21**, the 4-stream doorway runs, the L21 crowd run and the mixed-precision crop scores: the raw run folders were
  kept only on the Raspberry Pi and were not copied off before the Pi was returned. Their summary results, recorded from
  each run's scoring output at the time, are in `results/m3/L18_L21_summary.md`. The code and commands to re-run them are complete.
- Model weights, LoRA adapter weights and streams are not committed (size); streams and models are on the Drive folder above. LoRA config and training details:
  `results/m3_kaggle_patched/`; model hashes: `results/m3_kaggle_patched/model_hashes.json`.
