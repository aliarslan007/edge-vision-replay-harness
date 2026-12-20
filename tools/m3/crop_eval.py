"""Score one answer format on the 42 test crops against the running llama-server (same request as the harness).
  python3 crop_eval.py --tag json  --prompt prompts/prompt_v2.txt     --grammar grammar_extra2.json
  python3 crop_eval.py --tag kv    --prompt prompts/prompt_v3_kv.txt  --grammar grammar_kv.json --user-text "Return the answer line."
  python3 crop_eval.py --tag obj   --prompt prompts/prompt_v3c_obj.txt --grammar grammar_obj.json
Writes runs/crops_<tag>.jsonl and prints per-attribute accuracy, hallucinations, unknowns, decode."""
import argparse, base64, json, re, statistics, sys, time, urllib.request
from pathlib import Path
import cv2
sys.path.insert(0, ".")
from harness.schema import parse_vlm_output

LABELS = {
    "0002_P2": {"upper_color": "blue", "lower_color": "blue", "outerwear": "no", "bag": "no", "glasses": "no"},
    "0004_P2": {"upper_color": "blue", "lower_color": "blue", "outerwear": "no", "bag": "no", "glasses": None},
    "0006_P2": {"upper_color": "black", "lower_color": None, "outerwear": "yes", "bag": "no", "glasses": "no"},
    "0009_P2": {"upper_color": "black", "lower_color": "blue", "outerwear": "no", "bag": "no", "glasses": "no"},
    "0013_P2": {"upper_color": "white", "lower_color": None, "outerwear": "no", "bag": "no", "glasses": "no"},
    "0022_P2": {"upper_color": "pink", "lower_color": "black", "outerwear": "no", "bag": "no", "glasses": "no"},
    "0024_P2": {"upper_color": "black", "lower_color": "blue", "outerwear": "yes", "bag": "no", "glasses": "yes"},
}
ATTRS = ["upper_color", "lower_color", "outerwear", "bag", "glasses"]
PRES = ["outerwear", "bag", "glasses"]

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--prompt", required=True)
ap.add_argument("--grammar", required=True)
ap.add_argument("--user-text", default="Return the JSON.")
ap.add_argument("--crops", default="crops")
ap.add_argument("--res", type=int, default=224)
ap.add_argument("--url", default="http://127.0.0.1:8080")
a = ap.parse_args()
prompt = Path(a.prompt).read_text().strip()
extra = json.load(open(a.grammar))

def label(name):
    m = re.match(r"(\d{4}_P\d)", name)
    if m and m.group(1) in LABELS: return LABELS[m.group(1)]
    m = re.match(r"(\d{4})", name)
    return next((v for k, v in LABELS.items() if m and k.startswith(m.group(1))), None)

files = sorted(Path(a.crops).glob("*.jpg"))
print(len(files), "crops")
out = Path("runs") / f"crops_{a.tag}.jsonl"; out.parent.mkdir(exist_ok=True)
ok = n = hal = nabs = unk = 0
per = {x: [0, 0] for x in ATTRS}
dec, toks = [], []
with out.open("w") as f:
    for p in files:
        img = cv2.imread(str(p)); h, w = img.shape[:2]; s = a.res / max(h, w)
        if s < 1: img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        b64 = base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()).decode()
        body = {"messages": [{"role": "system", "content": prompt},
                             {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                                          {"type": "text", "text": a.user_text}]}],
                "max_tokens": 2048, "temperature": 0, "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False}, **extra}
        req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        j = json.load(urllib.request.urlopen(req, timeout=600))
        text = j["choices"][0]["message"].get("content") or ""
        tm = j.get("timings", {})
        persons, parse_ok, _ = parse_vlm_output(text)
        pred = persons[0] if persons else {}
        f.write(json.dumps({"image": p.name, "output": text, "pred": pred, "timings": tm}) + "\n")
        dec.append(tm.get("predicted_ms", 0) / 1000); toks.append(tm.get("predicted_n", 0))
        lab = label(p.name)
        if lab is None: continue
        for x in ATTRS:
            v = pred.get(x, "unknown"); unk += v == "unknown"
            if lab.get(x) is None: continue
            n += 1; per[x][1] += 1
            if v == lab[x]: ok += 1; per[x][0] += 1
        for x in PRES:
            if lab.get(x) == "no":
                nabs += 1; hal += pred.get(x) == "yes"
print(f"[{a.tag}] accuracy {ok}/{n} = {ok/n:.3f}  hallucination {hal}/{nabs} = {hal/nabs:.3f}  unknown answers {unk}")
print("  per attribute", {x: f"{c}/{t}" for x, (c, t) in per.items()})
print(f"  median output tokens {statistics.median(toks)}  median decode {statistics.median(dec):.2f} s")
