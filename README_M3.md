# Final milestone 

All new harness behaviour is off by default, every earlier command gives the same result as before.

| Setting | Where | What it does |
|---|---|---|
| `STUB_RECORDS=1` | harness/pipelines.py | when the bounded queue evicts a person's frame, still post a record with every attribute "unknown" ("logged, not described") |
| `PER_TRACK=1` | harness/pipelines.py | several people confirmed in one frame: the VLM describes the largest person with its own box; every other new person gets a stub |
| `SCORE_MATCH=one_to_one` | harness/scoring.py | a record is credited to the most recently arrived person in view who has no record yet (default scoring is time-only) |
| `USER_TEXT=...` | harness/pipelines.py | user text sent with the image (default "Return the JSON.") |
| `GATE_REID_WINDOW` | gating/chain.py | how far back (s) the re-ID same-visit check looks (default 30) |
| key=value answers | harness/schema.py | the parser also accepts `upper=... lower=...` / `upper_color=...` one-line answers |

Prompts: `prompts/prompt_v3_kv.txt`, `prompt_v3b_kv.txt`, `prompt_v3c_obj.txt`; grammars in `tools/m3/`.

Tools (`tools/m3/`):
- `crop_eval.py`: score one answer format/model on the 42 held-out crops against the running llama-server (same request as the harness)
- `merge_lora_pi.py`: merge the LoRA adapter into the HF weights (W += B·A·alpha/r into the original safetensors), then convert with `convert_hf_to_gguf.py` at the Pi commit
- `kaggle_p4_grid_lora.ipynb`: host grid (BF16/Q8_0/Q4_K_M decoder, F16/Q8_0 encoder) + Task 8 (9B teacher records on train-split crops, LoRA r16 on the 2B decoder, merge, GGUF Q8_0, score); models rebuilt from HF weights at the Pi's llama.cpp commit 2392423
- `mixprec.sh`: LoRA model as Q8_0 / Q6_K / Q4_K_M and two mixed-precision Q4_K_M variants (MLP at Q8_0; token mixers at Q8_0), bench + 42-crop score each
- `dupdiag.py`: box size and timing of every duplicate / false record
- `patch_*.py`: the patches as applied on the Pi (already applied in this branch)

Results of the patched Kaggle run: `results/m3_kaggle_patched/` (adapter weights not committed; config in `adapter_config.json`).
Pi runs: `results/m3/pi_runs/` (L12 Q6_K, L13/L13b/L13c answer formats, L14 LoRA, L15 gate, L16 per-track, L17 doorway mode, low light, demo_01, crowd, GC_* gate-only).

> **Raw logs (L18–L21).** The raw run folders for L18 (mixed precision), L19, L20, L21 (OSNet re-ID, final),
> the 4-stream doorway runs, the L21 crowd run and the mixed-precision crop scores were kept only on the Raspberry Pi
> and were not copied to the repo when the Pi was returned. Their summary results, recorded from each run's scoring output at the
> time, are in results/m3/L18_L21_summary.md. Everything up to L17 has full raw logs.

Re-ID model (`GATE_REID_MODEL`, gating/gate.py + gating/core.py, off unless set): replaces the colour-histogram
signature with an OSNet x0.25 (MSMT17) embedding, 512-d, L2-normalised; `GATE_REID` becomes a cosine-distance
threshold. Set up once from the repo root: `python3 tools/m3/reid/export_osnet.py` (downloads the weights, writes
`models/osnet_x0_25_msmt17.onnx`, needs torch + onnx). Calibrate: `python3 tools/m3/reid/calib_reid.py streams/test_01.mp4 streams/test_01.gt.json`.
`tools/m3/reid/patch_osnet.py` is the patch as applied on the Pi (already applied here). `gating/osnet.py` is from torchreid 0.2.5 (MIT).

**Final config (L21):** LoRA decoder as mixed precision `mix_mixer8` (token mixers Q8_0, everything else Q4_K_M) + Q8_0 encoder,
INT8 detector, prompt v2 + `grammar_extra2.json`, `--gate-threshold 0.25`,
`GATE_VISIT_WINDOW=3 GATE_MIN_AREA=0.034 PER_TRACK=1 STUB_RECORDS=1 GATE_REID_MODEL=models/osnet_x0_25_msmt17.onnx GATE_REID=0.17`.
Live demo with the final config:
```
MODEL=~/a2/models/qwen3.5-2b-lora-mix_mixer8.gguf GATE_REID_MODEL=models/osnet_x0_25_msmt17.onnx GATE_REID=0.17 \
GATE_ONNX=models/yolo11n_320_int8.onnx CAM=http://<mac-ip>:8090/cam.mjpg bash demo/run_demo.sh control
```

Earlier config (doorway mode, L17): LoRA Q8_0 decoder + Q8_0 encoder, INT8 detector, prompt v2 + `grammar_extra2.json`,
`--gate-threshold 0.25`, `GATE_VISIT_WINDOW=3 GATE_REID=0.4 GATE_MIN_AREA=0.034 PER_TRACK=1 STUB_RECORDS=1`.
