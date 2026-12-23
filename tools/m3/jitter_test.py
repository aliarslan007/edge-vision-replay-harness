#!/usr/bin/env python3
"""Crop-jitter test: how much do the VLM's answers change when the crop box moves by a couple of pixels?

For every visit the run sent to the VLM, re-send the same frame with the crop box
  - unchanged (twice: checks that identical input gives identical output),
  - shifted 2 px left / right / up / down,
  - grown and shrunk by 2 px on every side,
and count how often each attribute differs from the unchanged answer.

Uses the same frame, crop margin (15 %), resize (224 px, INTER_AREA), JPEG quality (90), prompt layout,
thinking setting and grammar as the harness, against the llama-server that is running now.

  python3 jitter_test.py --run runs/L11            # ~8 calls per visit, ~15 min for 11 visits at ~11 s/call
"""
import argparse, base64, json, re, time, urllib.request
from collections import defaultdict
from pathlib import Path

import cv2

from harness.sources import ImageSequenceSource

ATTRS = ["upper_color", "lower_color", "outerwear", "bag", "glasses"]
VARIANTS = {"orig": (0, 0, 0), "orig_repeat": (0, 0, 0),
            "left2": (-2, 0, 0), "right2": (2, 0, 0), "up2": (0, -2, 0), "down2": (0, 2, 0),
            "grow2": (0, 0, 2), "shrink2": (0, 0, -2)}

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="run folder whose gate boxes to reuse, e.g. runs/L11")
ap.add_argument("--source", default="streams/test_01.frames.txt")
ap.add_argument("--prompt-file", default="prompts/prompt_v2.txt")
ap.add_argument("--grammar", default="grammar_extra2.json")
ap.add_argument("--res", type=int, default=224)
ap.add_argument("--margin", type=float, default=0.15)
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--out", default=None)
a = ap.parse_args()

# visits the run actually described: frame_id -> (media_ts, bbox as the harness stored it)
gate, described = {}, set()
for line in open(Path(a.run) / "events.jsonl"):
    e = json.loads(line)
    if e.get("ev") == "gate" and e.get("passed") and e.get("bbox"):
        gate[e["frame_id"]] = (e["media_ts"], [int(v) for v in e["bbox"]])
    if e.get("ev") == "vlm_output":
        described.add(e["frame_id"])
visits = sorted((f, *gate[f]) for f in described if f in gate)
print(f"{len(visits)} visits from {a.run}; {len(visits) * len(VARIANTS)} calls")

src = ImageSequenceSource(a.source).open()
prompt = Path(a.prompt_file).read_text().strip()
extra = json.load(open(a.grammar))


def crop(img, box):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    mx, my = (x1 - x0) * a.margin, (y1 - y0) * a.margin
    x0, y0 = max(0, int(x0 - mx)), max(0, int(y0 - my))
    x1, y1 = min(w, int(x1 + mx)), min(h, int(y1 + my))
    img = img[y0:y1, x0:x1]
    s = a.res / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return img


def ask(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    b64 = base64.b64encode(buf.tobytes()).decode()
    body = {"messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                                      {"type": "text", "text": "Return the JSON."}]}],
            "max_tokens": 2048, "temperature": 0, "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False}, **extra}
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        text = json.load(r)["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", text or "", re.S)
    persons = json.loads(m.group(0)).get("persons") if m else None
    return (persons or [{}])[0], text


results = []
out = open(a.out or Path(a.run) / "jitter.jsonl", "w")
t0 = time.time()
for f, ts, box in visits:
    img, _ = src.read(ts)
    answers = {}
    for name, (dx, dy, g) in VARIANTS.items():
        b = [box[0] + dx - g, box[1] + dy - g, box[2] + dx + g, box[3] + dy + g]
        p, raw = ask(crop(img, b))
        answers[name] = p
        out.write(json.dumps({"frame_id": f, "media_ts": ts, "variant": name, "box": b, "answer": p, "raw": raw}) + "\n")
        out.flush()
    results.append((f, answers))
    flips = [f"{v}:{k}" for v, p in answers.items() if v != "orig" for k in ATTRS if p.get(k) != answers["orig"].get(k)]
    print(f"f{f:<5} t={ts:6.1f}  {'/'.join(str(answers['orig'].get(k)) for k in ATTRS):35}  "
          f"{'stable' if not flips else 'flips: ' + ', '.join(flips)}   ({time.time() - t0:.0f} s)")

# summary
print("\nIdentical input twice (orig vs orig_repeat):",
      sum(all(ans["orig"].get(k) == ans["orig_repeat"].get(k) for k in ATTRS) for _, ans in results), "of", len(results), "visits identical")
shift_names = [v for v in VARIANTS if v not in ("orig", "orig_repeat")]
print(f"\nFlip rate per attribute over {len(results)} visits x {len(shift_names)} perturbations (2 px):")
to_yes = defaultdict(int)
for k in ATTRS:
    n = sum(1 for _, ans in results for v in shift_names)
    d = sum(1 for _, ans in results for v in shift_names if ans[v].get(k) != ans["orig"].get(k))
    if k in ("outerwear", "bag", "glasses"):
        to_yes[k] = sum(1 for _, ans in results for v in shift_names if ans["orig"].get(k) == "no" and ans[v].get(k) == "yes")
    print(f"  {k:12} {d:3} / {n}  = {100 * d / n:5.1f} %" + (f"   (no -> yes: {to_yes[k]})" if k in to_yes else ""))
any_flip = sum(1 for _, ans in results for v in shift_names if any(ans[v].get(k) != ans["orig"].get(k) for k in ATTRS))
print(f"  any attribute {any_flip:3} / {len(results) * len(shift_names)} perturbed crops changed at least one answer")
print(f"\nSaved to {out.name}")
