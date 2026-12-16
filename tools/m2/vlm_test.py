#!/usr/bin/env python3
"""Send images to a running llama-server one at a time and print what it cost.

Used tonight on the Mac for two checks:
  1. Prompt caching:  python3 vlm_test.py --images A.jpg A.jpg B.jpg --think off
     (request 3 is the real test: same instructions, a different picture)
  2. Thinking on vs off on crops:
     python3 vlm_test.py --images crops/*.jpg --think on  --out think_on.jsonl
     python3 vlm_test.py --images crops/*.jpg --think off --out think_off.jsonl

The instructions are read from prompt.txt (paste P3's harness prompt there).
They go in the system message, so every request starts with the same text
and the server can reuse it from its cache. Only the image changes.
"""
import argparse, base64, json, pathlib, time
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--images", nargs="+", required=True)
ap.add_argument("--think", choices=["on", "off"], default="off")
ap.add_argument("--prompt", default="prompt.txt")
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--out", default="vlm_test.jsonl")
args = ap.parse_args()

SYSTEM = pathlib.Path(args.prompt).read_text().strip()
MIME = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png"}

print(f"{'#':>2} {'image':28} {'prompt_n':>8} {'cache_n':>7} {'prefill_s':>9} "
      f"{'decode_n':>8} {'wall_s':>7}")
with open(args.out, "w") as out:
    for i, img in enumerate(args.images, 1):
        p = pathlib.Path(img)
        b64 = base64.b64encode(p.read_bytes()).decode()
        body = {
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/{MIME.get(p.suffix.lower(), 'jpeg')};base64,{b64}"}},
                    {"type": "text", "text": "Return the JSON."},
                ]},
            ],
            "temperature": 0,
            "max_tokens": 2048,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": args.think == "on"},
        }
        t0 = time.time()
        r = requests.post(args.url + "/v1/chat/completions", json=body, timeout=3600).json()
        wall = time.time() - t0
        tm = r.get("timings", {})
        usage = r.get("usage", {})
        text = r["choices"][0]["message"]["content"]
        print(f"{i:>2} {p.name[:28]:28} {tm.get('prompt_n', '?'):>8} {tm.get('cache_n', '?'):>7} "
              f"{tm.get('prompt_ms', 0) / 1000:>9.1f} {tm.get('predicted_n', '?'):>8} {wall:>7.1f}")
        print("   ", text.replace("\n", " ")[:300])
        out.write(json.dumps({"image": str(p), "think": args.think, "timings": tm,
                              "usage": usage, "wall_s": wall, "output": text}) + "\n")
print(f"\nSaved to {args.out}")
