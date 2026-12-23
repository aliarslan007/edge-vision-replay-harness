# M3 runs L18–L21: summary results (raw logs not available)

**Note on these results.** The raw run folders for L18, L19, L20 and L21 (events.jsonl, metrics.json, per-frame
CSVs, plots, power and memory logs), the 4-stream doorway runs, the L21 crowd run and the mixed-precision crop scores were
stored only on the Raspberry Pi and were lost when the Pi was returned, before they had been copied off. The
figures below are the summary results recorded at the time from the scoring/console output of each run. They were
not re-generated. With the TA's agreement we report them here as they are. All runs up to L17, plus the crowd,
low-light and demo_01 runs, are in `results/m3/pi_runs/` with full raw logs.

Hardware and runtime are the same as L14–L17: Raspberry Pi 5, llama.cpp commit 2392423,
`taskset -c 1-3 llama-server -t 3 -np 1 -c 4096 --no-repack`, prompt v2, thinking off, `grammar_extra2.json`,
INT8 YOLO11n gate at conf 0.25, `GATE_VISIT_WINDOW=3 GATE_MIN_AREA=0.034 PER_TRACK=1 STUB_RECORDS=1`.

## Lineage

| Step | Change | Result | Decision |
|---|---|---|---|
| L18 | Mixed precision `mix_mixer8` (token mixers Q8_0, rest Q4_K_M) on the LoRA model | time to post 6.4 s, memory 2.05 GB; test_01 11/12, 0 duplicates; 42 crops 0.885 / halluc 0.029 | Kept |
| L19 | Histogram re-ID 0.35 + 60 s re-ID window | test_01 8/12 | Dropped (merged different people) |
| L20 | Histogram re-ID 0.3 | 4 streams 48/48, 13 duplicates | Alternative (recall-first) |
| L21 | OSNet x0.25 re-ID, cosine distance 0.17 | test_01 12/12, 0 duplicates; 4 streams 47/48, 6 duplicates | **Final** |

## Doorway streams (demo_01, test_01, test_02, test_03; 48 people, about 20 min)

| Config | Recall | Duplicates | False records | Late frames |
|---|---|---|---|---|
| L18 (histogram re-ID 0.4) | 44/48 | 5 | 0 | 0 |
| L20 (histogram re-ID 0.3) | 48/48 | 13 | 0 | 0 |
| L21 (OSNet 0.17) | 47/48 | 6 | 0 | 0 |

L21 per stream: test_01 12/12, 0 dup · demo_01 14/14, 2 dup · test_02 + test_03 21/22, 4 dup (test_02: 1, test_03: 3).

### L21 duplicates
All six are the same person making a second, separate pass through the doorway 14–42 s after their first record,
not the gate splitting one pass:

| Stream | Person | Time after first record |
|---|---|---|
| demo_01 | 0006 | 16 s |
| demo_01 | 0010 | 42 s (outside the 30 s re-ID window) |
| test_02 | 0006 | 24 s |
| test_03 | 0025 | 20 s and 23 s |
| test_03 | 0009 | 14 s |

## Crowd stream with the final (L21) config
8/50 people recorded (time-only scoring), 150 late frames. The doorway config is tuned for one person at a time; crowd
mode is the L16 per-track + stub config (40/50 with one-to-one scoring, `results/m3/pi_runs/FINAL16_crowded_o2o`).

## Mixed precision (LoRA model, 42 held-out crops, `tools/m3/mixprec.sh`)

| Model | Accuracy | Halluc | Decode | Memory |
|---|---|---|---|---|
| Q8_0 | 0.885 | 0.029 | 4.88 s | 2.58 GB |
| Q6_K | 0.880 | – | 3.90 s | 2.14 GB |
| Q4_K_M | 0.870 | – | 3.33 s | 1.91 GB |
| mix_ffn8 (MLP Q8_0) | 0.870 | – | 4.43 s | 2.28 GB |
| **mix_mixer8 (token mixers Q8_0)** | **0.885** | **0.029** | **3.75 s** | **2.06 GB** |

Build logs: `results/m3/pi_runs/mix_*.log`.

## Re-ID calibration (test_01, `tools/m3/reid/calib_reid.py`)

| Signature | Same person (repeat pass) | Different people within 30 s |
|---|---|---|
| Colour histogram (Bhattacharyya) | 0.11–0.19 | ≥ 0.28 |
| OSNet x0.25 (cosine) | 0.03–0.10 | ≥ 0.24 |

With histograms the gap is small. Person 0002 on test_01 was suppressed as a re-ID match at distance 0.299 from the
previous person, which is why L17/L18 miss one person. OSNet leaves a wide gap, so 0.17 sits safely between the two
groups. OSNet costs 10.6 ms per crop (FP32, one thread on the gate core).
