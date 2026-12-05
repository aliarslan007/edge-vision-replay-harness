# Milestone 2: runtime, gating, input reduction (A2, group 06)

Everything needed to reproduce the Milestone 2 lineage on the Pi, plus the results.

## Setup recorded

| Item | Value |
|---|---|
| Board | Raspberry Pi 5, 8 GB, 27 W supply, active cooler |
| llama.cpp (Pi) | commit `239242322dc24e8c15a458b1beae5064e3358cf8`, `CMAKE_BUILD_TYPE=Release`, default CPU flags |
| llama.cpp (host sweeps) | commit `c3e91d61a262592ee475a3f8fd4c48253a0e4432` (MacBook, Metal) |
| Harness | this repo, commit `cecdde56dc6cdf7b42a399f0dcb8b516478fcd0b` |
| Detector | YOLO11n exported to ONNX (opset 12, imgsz 320), ONNX Runtime 1.32.0, FP32 |
| VLM | Qwen3.5-2B, decoder BF16 (`qwen3.5-2b-bf16.gguf`), vision encoder F16 (`mmproj-qwen3.5-2b-f16.gguf`) |
| Prompt | `prompts/prompt_v2.txt` (baseline prompt + the labelling guide's definitions of colour, outerwear and bag) |
| Test stream | `test_01` (273.8 s, 14 entries / 12 visits, 7 hard negatives), replayed at 1× from its JPEG frame list |

The host sweeps used different conversions of the same model (the vision files match; the decoder files differ). Both sweeps give the same curve.

## Server (Pi)

```bash
taskset -c 1-3 ~/a2/llama.cpp/build/bin/llama-server \
  -m ~/a2/models/qwen3.5-2b-bf16.gguf --mmproj ~/a2/models/mmproj-qwen3.5-2b-f16.gguf \
  -t 3 -np 1 -c 4096 --port 8080
```

`-np 1 -c 4096` replaces the defaults (4 slots, ~242k context), which reserved ~2.8 GB of unused KV cache.

## Lineage runs (Pi)

`tools/m2/pi_step.sh` runs one step with the power logger and a memory poller, then prints the lineage row
(`tools/m2/step_summary.py`). Run from the repo root with the venv active.

```bash
S="--source streams/test_01.frames.txt --gt streams/test_01.gt.json --labels streams/labels.json --pipeline llama --speed 1 --prompt-file prompts/prompt_v2.txt --layout system --cache-prompt on --thinking off --capacity 1 --drop-policy drop_oldest"
G="--sample-fps 4 --gate on --gate-spec gating.chain:make_gate --gate-threshold 0.35"
export GATE_ONNX=models/yolo11n_320.onnx GATE_THREADS=1 GATE_MIN_HITS=2 GATE_VISIT_WINDOW=3

tools/m2/pi_step.sh L1 taskset -c 0 python3 run_replay.py $S --interval-s 30 --out runs/L1 --tag L1_runtime_queue
GATE_LOG=runs/L2_gate_log.jsonl tools/m2/pi_step.sh L2 taskset -c 0 python3 run_replay.py $S $G --out runs/L2 --tag L2_gate
tools/m2/pi_step.sh L3 taskset -c 0 python3 run_replay.py $S $G --crop on --out runs/L3 --tag L3_crop
tools/m2/pi_step.sh L4 taskset -c 0 python3 run_replay.py $S $G --crop on --res 224 --out runs/L4 --tag L4_res_224
GATE_REID=0.4 tools/m2/pi_step.sh L5 taskset -c 0 python3 run_replay.py $S $G --crop on --res 224 --out runs/L5 --tag L5_reid
GATE_REID=0.4 tools/m2/pi_step.sh L6 taskset -c 0 python3 run_replay.py $S $G --crop on --res 224 --extra "$(cat tools/m2/schema_extra.json)" --out runs/L6 --tag L6_schema
GATE_REID=0.4 tools/m2/pi_step.sh L6_r384 taskset -c 0 python3 run_replay.py $S $G --crop on --res 384 --extra "$(cat tools/m2/schema_extra.json)" --out runs/L6_r384 --tag L6_res384
```

Gate power (gate only; a stub stands in for the VLM):

```bash
for T in 0.25 0.35 0.5; do
  tools/m2/pi_step.sh G_$T taskset -c 0 python3 run_replay.py --source streams/test_01.frames.txt --gt streams/test_01.gt.json \
    --labels streams/labels.json --pipeline stub --service-s 0.01 --speed 1 --capacity 1 --drop-policy drop_oldest \
    --sample-fps 4 --gate on --gate-spec gating.chain:make_gate --gate-threshold $T --out runs/G_$T --tag gate_power_$T
done
```

## Host checks and resolution sweep

Server on the host: same command without `taskset`. `tools/m2/vlm_test.py` sends images one at a time and prints
prompt tokens, cached tokens, prefill and decode. `tools/m2/sweep.sh` resizes `crops/` to each long side, runs them,
and calls `tools/m2/score_sweep.py` (table + plot).

## Results (Pi, 1×, test_01)

| Step | Change | Per call | Time-to-post | Energy / record | Visits | Peak RSS | Decision |
|---|---|---|---|---|---|---|---|
| Base | Full frame / 30 s, BF16, thinking on | 517 s | 1639 s | 3.09 kJ | 1/12 | 7.24 GB | — |
| L1 | 1 slot + 4k ctx, cached prompt v2, thinking off, queue 1 | 625 s | — | 2.91 kJ | 0/12 | 4.83 GB | Kept |
| L2 | + gate | 634 s | 823 s | 3.01 kJ | 2/12 | 4.99 GB | Kept |
| L3 | + crop | 215 s | 270 s | 1.07 kJ | 3/12 | 5.17 GB | Kept |
| L4 | + 224 px | 131 s | 139 s | 0.66 kJ | 3/12 | 5.22 GB | Kept |
| L5 | + re-ID 0.4 | 131 s | 139 s | 0.66 kJ | 3/12 | 5.22 GB | Kept |
| L6 | + JSON schema | 124.5 s | 133 s | 0.61 kJ | 4/12 | 5.24 GB | Kept |
| Alt | L6 at 384 px | 180 s | 195 s | 0.86 kJ | 3/12 | 5.24 GB | Discarded |

All runs: 0 false records, 0 invalid outputs, 0 late frames, throttled 0x0 (max 66 °C).
Full metric set: `results/m2/A2_M2_lineage.xlsx`. Per-run files: `results/m2/pi_runs/<step>/`.
