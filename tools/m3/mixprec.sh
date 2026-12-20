#!/usr/bin/env bash
# Task 7 "beyond basic llama.cpp": LoRA model in plain and mixed-precision formats, scored on the 42 crops.
# Run from ~/a2/m2 with the venv active, ideally inside tmux:   bash mixprec.sh
# Stops any running llama-server. Results: runs/mixprec_summary.txt
set -u
M=~/a2/models; LC=~/a2/llama.cpp; B=$LC/build/bin
ENC=$M/mmproj-qwen3.5-2b-q8_0.gguf
F16=$M/qwen3.5-2b-lora-f16.gguf
OUT=runs/mixprec_summary.txt
mkdir -p runs

echo "== disk"; df -h ~ | tail -1
[ -f "$F16" ] || python3 $LC/convert_hf_to_gguf.py $M/qwen3.5-2b-lora-hf --outfile "$F16" --outtype f16 > runs/mix_convert_f16.log 2>&1
[ -f "$F16" ] || { echo "F16 convert failed: see runs/mix_convert_f16.log"; exit 1; }

echo "== tensor names in one block (for the report)"
python3 - "$F16" "$LC" <<'PY'
import sys; sys.path.insert(0, sys.argv[2] + "/gguf-py")
from gguf import GGUFReader
r = GGUFReader(sys.argv[1])
names = sorted({t.name.split(".", 2)[2] for t in r.tensors if t.name.startswith("blk.")})
print(names)
full = sorted({int(t.name.split(".")[1]) for t in r.tensors if t.name.endswith("attn_q.weight")})
print("full-attention layers:", full)
PY
$B/llama-quantize --help 2>&1 | grep -i "tensor-type" | head -3 || echo "no --tensor-type in this build"

build() {  # name base_type [extra options]
  local name=$1 type=$2; shift 2
  local out=$M/qwen3.5-2b-lora-$name.gguf
  [ -f "$out" ] && return 0
  $B/llama-quantize "$@" "$F16" "$out" "$type" > runs/mix_quant_$name.log 2>&1 \
    && echo "built $name $(du -h "$out" | cut -f1)" || { echo "FAILED $name (runs/mix_quant_$name.log)"; rm -f "$out"; }
}
build q6_k   Q6_K
build q4_k_m Q4_K_M
# (a) every MLP matrix at Q8_0, the rest as Q4_K_M chooses
build mix_ffn8 Q4_K_M --tensor-type "ffn_up=q8_0" --tensor-type "ffn_gate=q8_0" --tensor-type "ffn_down=q8_0"
# (b) every token-mixer matrix at Q8_0: the 6 full-attention layers and the 18 linear-attention layers
build mix_mixer8 Q4_K_M --tensor-type "attn_q=q8_0" --tensor-type "attn_k=q8_0" --tensor-type "attn_v=q8_0" \
      --tensor-type "attn_output=q8_0" --tensor-type "attn_qkv=q8_0" --tensor-type "attn_gate=q8_0" --tensor-type "ssm_out=q8_0"

srv() {
  pkill -f llama-server; sleep 3
  taskset -c 1-3 $B/llama-server -m "$1" --mmproj $ENC -t 3 -np 1 -c 4096 --no-repack --port 8080 > runs/mix_server.log 2>&1 &
  for i in $(seq 180); do curl -sf localhost:8080/health > /dev/null && return 0; sleep 1; done
  echo "server did not start"; return 1
}
for v in q8_0 q6_k q4_k_m mix_ffn8 mix_mixer8; do
  f=$M/qwen3.5-2b-lora-$v.gguf
  [ -f "$f" ] || continue
  pkill -f llama-server; sleep 3
  echo "=== $v  file $(du -h "$f" | cut -f1)"
  taskset -c 1-3 $B/llama-bench -m "$f" -t 3 -p 64 -n 32 2>/dev/null | grep -E "pp64|tg32" | awk -F'|' '{print "   bench" $(NF-2) $(NF-1)}'
  srv "$f" || continue
  python3 crop_eval.py --tag lora_$v --prompt prompts/prompt_v2.txt --grammar grammar_extra2.json | tail -3
  echo "   server peak memory $(grep VmHWM /proc/$(pgrep -f llama-server | head -1)/status)"
done 2>&1 | tee $OUT
echo "done: $OUT"
