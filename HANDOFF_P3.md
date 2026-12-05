# P3 hand-off (for Manal): replay harness, Pi runs

## New flags (run_replay.py)
| flag | meaning |
|---|---|
| `--capacity N --drop-policy drop_oldest` | bounded queue (use 1 or 2). Full queue evicts the OLDEST frame; every eviction is a `drop` event (`evicted_oldest`), queue length is logged on every change |
| `--gate off\|on` | `on` = frames must pass a gate before the queue. Default gate = built-in MOG2 change gate. P1's chain: `--gate-spec pkg.module:make_gate` (see `harness/gates.py` for the contract) |
| `--crop off\|on --res N` | `on` crops to the gate's bbox (+15 % margin) before the VLM (needs `--gate on`); `--res N` resizes the long side to N px (works without crop too) |
| `--layout system\|user` | `system` (default) = instructions in the SYSTEM message, user message = image + "Return the JSON." |
| `--cache-prompt on\|off` | sends `cache_prompt` (default on) |
| `--thinking default\|on\|off` | `off` sends `chat_template_kwargs: {enable_thinking: false}` |

The client keeps ONE HTTP connection to llama-server (reconnects if it drops). `vlm_end` logs `cache_n` (prompt tokens reused from cache) and `new_connection`.

## Example Pi commands
```
# server (Manal): taskset -c 0-2 llama-server ... -t 3 -np 1 -c 4096
# L0 baseline (old behaviour): full frame every 30 s, unbounded queue, instructions in user message
python run_replay.py --source streams/X.mp4 --gt streams/X.gt.json --labels labels.json --pipeline llama \
  --interval-s 30 --capacity none --layout user --cache-prompt off --speed 1 --out runs/L0 --tag L0
# L1: cached system prompt, bounded queue
python run_replay.py ... --sample-fps 1 --capacity 1 --drop-policy drop_oldest --layout system --out runs/L1 --tag L1
# L2: + gate;  L3: + crop + res 224, thinking off
python run_replay.py ... --gate on --gate-spec pkg.module:make_gate --crop on --res 224 --thinking off --out runs/L3
```
Report time-to-post / drops from `--speed 1` runs only.

## Time-to-post breakdown (metrics.json -> "stages", events.jsonl -> "stages")
capture (entry -> sampled frame, already in `time_to_post.median_capture_delay_s`) -> `gate_ms` -> `queue_wait_s` -> `prep_ms` (crop/resize/JPEG/base64) -> `http_s` = `encode_prefill_ms` (llama `prompt_ms`) + `decode_ms` (`predicted_ms`) + `server_other_ms` -> `post_s`; `total_s` = frame offered -> record posted.
Limit: llama-server reports encoder + prefill together as `prompt_ms`. If you measure encoder time separately (server log `image encoded in ... ms`), pass it as `encode_ms` and the split appears.
The gate runs on the replay thread inside `offer()`, so a slow gate delays frame pacing; `gate_ms` shows it.

## Tests
`python tests/test_harness.py` (11, old) and `python tests/test_p3.py` (7, new, no model needed).
