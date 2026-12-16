#!/usr/bin/env python3
"""Score the resolution sweep: image tokens vs attribute accuracy and hallucination rate.

  python3 score_sweep.py 512 384 256 224 192 128

Reads res_<N>.jsonl (from vlm_test.py) and labels.json. The subject id is the start of each crop's
file name (e.g. 0013_P2_1.jpg -> 0013). Scoring follows the harness: null labels are skipped,
an exact value match is correct, "unknown" or any other value is wrong; a hallucination is "yes"
for outerwear / bag / glasses where the label is "no".
Writes sweep_table.csv and sweep_pareto.png.
"""
import csv, json, re, statistics as st, sys
from pathlib import Path

ATTRS = ["upper_color", "lower_color", "outerwear", "bag", "glasses"]
PRESENCE = ["outerwear", "bag", "glasses"]
labels = json.loads(Path("labels.json").read_text())


def label_for(name):
    sid = re.match(r"(\d{4})", Path(name).name)
    if not sid:
        return None
    for k, v in labels.items():
        if k.startswith(sid.group(1)):
            return v
    return None


def parse(text):
    t = re.sub(r"```(json)?", "", text or "").strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    ps = (d or {}).get("persons") or []
    return ps[0] if ps else {}


rows = []
for N in map(int, sys.argv[1:]):
    p = Path(f"res_{N}.jsonl")
    if not p.exists():
        print(f"missing {p}"); continue
    recs = [json.loads(l) for l in p.open() if l.strip()]
    toks, ok, n, hal, nabs, invalid, nolabel = [], 0, 0, 0, 0, 0, 0
    for r in recs:
        tm = r.get("timings", {})
        if (tm.get("cache_n") or 0) >= 100:          # instructions came from cache -> prompt_n ~ image tokens
            toks.append(tm.get("prompt_n"))
        lab = label_for(r["image"])
        if lab is None:
            nolabel += 1; continue
        pred = parse(r["output"])
        if pred is None:
            invalid += 1; pred = {}
        for a in ATTRS:
            if lab.get(a) is None:
                continue
            n += 1
            ok += int(str(pred.get(a, "")).strip().lower() == str(lab[a]).lower())
        for a in PRESENCE:
            if lab.get(a) == "no":
                nabs += 1
                hal += int(str(pred.get(a, "")).strip().lower() == "yes")
    rows.append(dict(long_side_px=N, crops=len(recs),
                     image_tokens=round(st.median(toks)) if toks else "",
                     attr_accuracy=round(ok / n, 3) if n else "", attrs_scored=n,
                     hallucination_rate=round(hal / nabs, 3) if nabs else "",
                     invalid_outputs=invalid, crops_without_label=nolabel))

with open("sweep_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"\n{'px':>5} {'tokens':>7} {'accuracy':>9} {'halluc':>7} {'invalid':>8} {'crops':>6}")
for r in rows:
    print(f"{r['long_side_px']:>5} {r['image_tokens']:>7} {r['attr_accuracy']:>9} {r['hallucination_rate']:>7} "
          f"{r['invalid_outputs']:>8} {r['crops']:>6}")

good = [r for r in rows if r["attr_accuracy"] != ""]
if good:
    best = max(r["attr_accuracy"] for r in good)
    pick = min((r for r in good if r["attr_accuracy"] >= best - 0.05), key=lambda r: r["long_side_px"])
    print(f"\nsmallest size within 5 points of the best accuracy ({best:.2f}): {pick['long_side_px']} px")

try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = [r for r in good if r["image_tokens"] != ""]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot([r["image_tokens"] for r in pts], [r["attr_accuracy"] for r in pts], "o-", color="#2b55b8", label="attribute accuracy")
    ax.plot([r["image_tokens"] for r in pts], [r["hallucination_rate"] for r in pts], "s--", color="#e08a2c", label="hallucination rate")
    for r in pts:
        ax.annotate(f"{r['long_side_px']} px", (r["image_tokens"], r["attr_accuracy"]), textcoords="offset points", xytext=(4, 6), fontsize=8)
    ax.set_xlabel("image tokens per crop"); ax.set_ylabel("rate"); ax.set_ylim(0, 1.05)
    ax.set_title("Crop resolution: image tokens vs attribute accuracy (host, thinking off)")
    ax.grid(alpha=0.3); ax.legend(loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig("sweep_pareto.png", dpi=160)
    print("saved sweep_table.csv and sweep_pareto.png")
except ImportError:
    print("saved sweep_table.csv (pip install matplotlib for the plot)")
