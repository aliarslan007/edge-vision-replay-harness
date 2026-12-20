"""Merge the Kaggle LoRA adapter into the HF base weights on the Pi (same merge as the notebook):
W += (B @ A) * alpha / r, written into a copy of the original safetensors so tensor names stay the same.
  python3 merge_lora_pi.py --base ~/a2/models/qwen3.5-2b-hf --adapter ~/a2/lora_adapter --out ~/a2/models/qwen3.5-2b-lora-hf"""
import argparse, gc, json, shutil
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True); ap.add_argument("--adapter", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
base, adp, out = (Path(p).expanduser() for p in (a.base, a.adapter, a.out))
cfg = json.loads((adp / "adapter_config.json").read_text())
scale = cfg["lora_alpha"] / cfg["r"]
ad = load_file(str(adp / "adapter_model.safetensors"))
deltas = {}
for k in ad:
    if ".lora_A." in k:
        mod = k.split(".lora_A.")[0].replace("base_model.model.", "", 1)
        deltas[mod + ".weight"] = (k, k.replace(".lora_A.", ".lora_B."))
print("LoRA layers", len(deltas), "scale", scale)
out.mkdir(parents=True, exist_ok=True)
for f in base.iterdir():
    if f.is_file() and f.suffix != ".safetensors":
        shutil.copy(f, out / f.name)
used = set()
for f in sorted(base.glob("*.safetensors")):
    sd = load_file(str(f))
    for key in list(sd):
        for c in (key, key.replace("model.language_model.", "model.language_model.model.", 1),
                  "model." + key, key.replace("model.", "model.language_model.", 1)):
            if c in deltas:
                ka, kb = deltas[c]
                d = (ad[kb].float() @ ad[ka].float()) * scale
                sd[key] = (sd[key].float() + d).to(sd[key].dtype)
                used.add(c); del d
                break
    save_file(sd, str(out / f.name), metadata={"format": "pt"})
    print("wrote", f.name)
    del sd; gc.collect()
missing = set(deltas) - used
print("merged", len(used), "of", len(deltas), "missing", sorted(missing)[:5])
if missing:
    raise SystemExit("some LoRA layers did not match the base tensor names")
print("done")
