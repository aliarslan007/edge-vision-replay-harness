# Results index

Everything the report's numbers come from. Every Pi run used the server and harness settings in the main `README.md`;
`<run>_power.csv` and `<run>_mem.txt` next to a run folder are its power and memory logs (`tools/m2/pi_step.sh`).
A run folder holds `events.jsonl` (every frame, gate decision, VLM call and record), `metrics.json`, `lineage_row.json`
(the row in the lineage table), `breakdown.csv` (time-to-post stages) and the queue / time-to-post plots.

## `m2/`: Milestone 2 (runtime, gating, input reduction), test_01

| Path | What it is |
|---|---|
| `A2_M2_lineage.xlsx` | full M2 lineage table (all metrics) |
| `pi_runs/L1` … `L6`, `L6_r384` | lineage steps L1–L6 and the 384 px alternative |
| `pi_runs/G_0.25`, `G_0.35`, `G_0.5`, `G_reid0.4` | gate-only power runs (stub VLM) at three detector thresholds, and with re-ID |
| `pi_runs/L2_gate_log.jsonl` | per-frame gate log of L2 |
| `host_sweep/` | resolution sweep on the MacBook (`tools/m2/sweep.sh`) |

## `m3/`: final milestone

| Path | What it is |
|---|---|
| `pi_runs/L7`, `L7b`, `L8`, `L9`, `L10`, `L10b`, `L11` | lineage: decoder Q8_0 (+ no-repack), Q4_K_M, encoder Q8_0, compact grammar, INT8 detector (`L11/jitter.jsonl` = answer noise-floor test) |
| `pi_runs/L12/`, `L12_*` … `L17.log` | lineage L12 (Q6_K) to L17 (doorway gate): printed lineage row (`L1x.log`), power and memory logs |
| `pi_runs/L17_demo01.log`, `L17_crowd.log` | L17 config on demo_01 and the crowded stream |
| `pi_runs/FINAL_lowlight_g2..g4`, `FINAL_crowded` | L11 config (before LoRA) on the low-light and crowded streams |
| `pi_runs/FINAL_low_g2..g4`, `FINAL_demo01` | LoRA model + per-track gate on low light and demo_01 |
| `pi_runs/FINAL13_crowded`, `FINAL15_crowded`, `FINAL15_crowded_stub`, `FINAL16_crowded` | crowded stream with the L13 config, L15 gate, + stub records, + per-track records |
| `pi_runs/*_o2o` | the same run re-scored with one-to-one matching (`SCORE_MATCH=one_to_one score_run.py …`) |
| `pi_runs/GC_cur`, `GC_p1`, `GC_hits1`, `GC_fps8` | gate-only crowd runs: current gate, P1's settings, 1 hit, 8 fps |
| `pi_runs/server*.log`, `mix_*.log` | llama-server logs; mixed-precision convert / quantize logs |
| `L18_L21_summary.md` | L18–L21, 4-stream doorway, mixed-precision and re-ID calibration results (raw logs lost with the Pi) |

## `m3_kaggle_patched/`: host accuracy grid and final LoRA (Kaggle T4, `tools/m3/kaggle_p4_grid_lora.ipynb`)

`grid/` decoder BF16 / Q8_0 / Q4_K_M × encoder F16 / Q8_0 on the 42 held-out crops; `lora_score/` base vs LoRA and the
Pareto plot; `teacher_records.jsonl` 9B teacher answers; `sft_train.json` training targets; `adapter_config.json`,
`lora_train_info.json` LoRA settings; `model_hashes.json` hashes of the GGUFs built; `labels.json` crop labels.
The final adapter weights are not committed (size).

## `p4/`: first LoRA attempt (before the notebook was patched)

Same layout as above, plus that run's adapter (`lora_adapter/`). Superseded by `m3_kaggle_patched/`.
