#!/usr/bin/env bash
# One-command demo on the Pi: llama-server + gate + VLM + live dashboard (+ jsonl log).
# FINAL configuration (M3 doorway mode, run L17): LoRA Q8_0 decoder + Q8_0 encoder, prompt v2 + grammar_extra2.json,
# detector threshold 0.25, visit window 3 s, re-ID 0.4, minimum box 0.034, PER_TRACK=1 STUB_RECORDS=1, queue 1, 4 fps, 224 px.
# The final config (L21: mix_mixer8 decoder + OSNet re-ID) is listed in README.md. Override any setting with env vars, e.g. the old model:
#   MODEL=~/a2/models/qwen3.5-2b-bf16.gguf MMPROJ=~/a2/models/mmproj-qwen3.5-2b-f16.gguf THRESH=0.35 demo/run_demo.sh control
#
#   demo/run_demo.sh replay streams/demo_01.frames.txt streams/demo_01.gt.json    # recorded stream, scored
#   demo/run_demo.sh replay streams/demo_01.frames.txt                            # recorded stream, no scoring
#   demo/run_demo.sh camera                                                       # live camera (consent of people in view!)
#   demo/run_demo.sh control                                                      # dashboard with Start / Stop buttons: live camera
#                                                                                 #   (default) or a recorded video chosen on the page
#   demo/run_demo.sh control streams/demo_01.frames.txt streams/demo_01.gt.json   # ... and also offer that stream (scored)
#   VIDEOS=/path/to/folder demo/run_demo.sh control                               # ... and offer every video in that folder
#
# Open the printed URL on a laptop on the same Wi-Fi. Records appear as they are posted.
# Settings can be overridden with env vars, e.g.  THRESH=0.5 RES=384 MAXDUR=120 demo/run_demo.sh camera
#   SERVER_EXTRA="--no-repack" (default) extra llama-server flags; SERVER_EXTRA="" if your llama-server build refuses it
#   DRY=1  print the commands and exit (use to check paths without starting anything)
set -u
MODE="${1:-replay}"; STREAM="${2:-}"; GT="${3:-}"
cd "$(dirname "$0")/.."                                   # repo root

MODEL="${MODEL:-$HOME/a2/models/qwen3.5-2b-lora-q8_0.gguf}"
MMPROJ="${MMPROJ:-$HOME/a2/models/mmproj-qwen3.5-2b-q8_0.gguf}"
LLAMA="${LLAMA:-$HOME/a2/llama.cpp/build/bin/llama-server}"
PORT_LLAMA="${PORT_LLAMA:-8080}"; PORT_DASH="${PORT_DASH:-8000}"
THRESH="${THRESH:-0.25}"; RES="${RES:-224}"; LINGER="${LINGER:-600}"
CAM="${CAM:-camera:0}"; MAXDUR="${MAXDUR:-0}"
GRAMMAR="${GRAMMAR:-tools/m3/grammar_extra2.json}"
SERVER_EXTRA="${SERVER_EXTRA---no-repack}"; VIDEOS="${VIDEOS:-}"
STAMP="$(date +%Y%m%d_%H%M%S)"; OUT="runs/demo_${MODE}_${STAMP}"
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }

case "$MODE" in
  replay) [ -n "$STREAM" ] || { echo "usage: $0 replay <frames.txt> [gt.json]"; exit 1; }
          SRC="$STREAM"; SPEED="--speed 1" ;;
  camera) SRC="$CAM"; SPEED="" ;;
  control) SRC="$STREAM"; SPEED="--speed 1" ;;           # optional stream (+ gt) is added to the page's dropdown
  *) echo "mode must be 'replay', 'camera' or 'control'"; exit 1 ;;
esac
[ "${DRY:-0}" = 1 ] || for f in "$MODEL" "$MMPROJ" "$LLAMA" prompts/prompt_v2.txt "$GRAMMAR"; do
  [ -e "$f" ] || { echo "missing: $f"; exit 1; }; done
[ "${DRY:-0}" = 1 ] || { [ "$MODE" = camera ] || [ "$MODE" = control -a -z "$STREAM" ] || [ -e "$STREAM" ] || { echo "missing stream: $STREAM"; exit 1; }; }

# --- 1. server (reuse one if it is already up; keeps the model warm between demo runs) ---------------------
STARTED_SERVER=0
if curl -fs "http://127.0.0.1:${PORT_LLAMA}/health" >/dev/null 2>&1; then
  echo "[demo] llama-server already running on :${PORT_LLAMA}"
else
  echo "[demo] starting llama-server (cores 1-3) ... first start takes about a minute"
  if [ "${DRY:-0}" = 1 ]; then
    echo "+ taskset -c 1-3 $LLAMA -m $MODEL --mmproj $MMPROJ -t 3 -np 1 -c 4096 $SERVER_EXTRA --port $PORT_LLAMA"
  else
    mkdir -p runs
    taskset -c 1-3 "$LLAMA" -m "$MODEL" --mmproj "$MMPROJ" -t 3 -np 1 -c 4096 $SERVER_EXTRA --port "$PORT_LLAMA" \
      > "runs/llama_server_${STAMP}.log" 2>&1 &
    SERVER_PID=$!; STARTED_SERVER=1
    for i in $(seq 1 120); do
      curl -fs "http://127.0.0.1:${PORT_LLAMA}/health" >/dev/null 2>&1 && break
      kill -0 "$SERVER_PID" 2>/dev/null || { echo "[demo] server died, see runs/llama_server_${STAMP}.log"; exit 1; }
      sleep 2
    done
    curl -fs "http://127.0.0.1:${PORT_LLAMA}/health" >/dev/null 2>&1 || { echo "[demo] server not ready after 4 min"; exit 1; }
    echo "[demo] server ready"
  fi
fi
cleanup() { [ "$STARTED_SERVER" = 1 ] && [ -n "${SERVER_PID:-}" ] && { echo "[demo] stopping server"; kill "$SERVER_PID" 2>/dev/null; }; }
[ "${KEEP_SERVER:-0}" = 1 ] || trap cleanup EXIT

# --- 2. gate settings (same as the lineage runs) -----------------------------------------------------------
export GATE_ONNX="${GATE_ONNX:-models/yolo11n_320.onnx}" GATE_THREADS=1 GATE_MIN_HITS=2 GATE_VISIT_WINDOW=3 GATE_REID="${GATE_REID:-0.4}"
export GATE_MIN_AREA="${GATE_MIN_AREA:-0.034}" PER_TRACK="${PER_TRACK:-1}" STUB_RECORDS="${STUB_RECORDS:-1}"

# --- 3. harness ---------------------------------------------------------------------------------------------
IP="$(hostname -I 2>/dev/null | awk '{print $1}')"; IP="${IP:-localhost}"
echo "[demo] DASHBOARD:  http://${IP}:${PORT_DASH}/     records -> ${OUT}/records.jsonl"
SCORING=""; [ -n "$GT" ] && SCORING="--gt $GT --labels ${LABELS:-streams/labels.json}"
MD=""; [ "$MAXDUR" != 0 ] && MD="--max-duration $MAXDUR"
SRCARG="--source $SRC"; CTRL=""
if [ "$MODE" = control ]; then
  CTRL="--control --live-source $CAM"
  [ -n "$SRC" ] || SRCARG=""                              # no stream given: the page offers the live camera (and VIDEOS, if set)
  [ -z "$VIDEOS" ] || CTRL="$CTRL --video-dir $VIDEOS"
  [ "$MAXDUR" = 0 ] || MD=""                              # a run on the page ends with the Stop button
fi
mkdir -p "$OUT"
run taskset -c 0 python3 run_replay.py $SRCARG $SCORING $SPEED $MD $CTRL \
  --pipeline llama --llama-url "http://127.0.0.1:${PORT_LLAMA}" \
  --prompt-file prompts/prompt_v2.txt --layout system --cache-prompt on --thinking off \
  --capacity 1 --drop-policy drop_oldest \
  --sample-fps 4 --gate on --gate-spec gating.chain:make_gate --gate-threshold "$THRESH" \
  --crop on --res "$RES" --extra "$(cat "$GRAMMAR")" \
  --sink "dashboard:${PORT_DASH}" --sink "jsonl:${OUT}/records.jsonl" --sink-linger "$LINGER" \
  --out "$OUT" --tag "demo_${MODE}"
echo "[demo] done. run folder: ${OUT}"
