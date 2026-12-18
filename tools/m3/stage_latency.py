#!/usr/bin/env python3
"""Latency per stage, stacked: where the time from a frame to its posted record goes.

  python3 tools/m3/stage_latency.py --runs L6=results/m2/pi_runs/L6 L7b=results/m3/pi_runs/L7b L9=results/m3/pi_runs/L9 \
      L10b=results/m3/pi_runs/L10b --out figures/stage_latency.png [--final L10b]

Reads breakdown.csv of each run folder (one row per posted record). Stages, in order:
  gate (detector + tracker), queue wait, prep (crop, resize, JPEG), encoder+prefill, decode, post (writing the record).
Left: mean per stage for every step. Right: every record of the --final step (default: the last one).
Capture/transport is not a separate stage on a replay: frames are read from disk, which sits inside prep.
For a live camera, capture time is not logged separately yet.
"""
import argparse, csv, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGES = [("gate", "gate_ms", 1e-3, "#E0A040"), ("queue wait", "queue_wait_s", 1, "#8E6BB0"), ("prep (crop, resize)", "prep_ms", 1e-3, "#B0B0B0"),
          ("encoder + prefill", "encode_prefill_ms", 1e-3, "#4C78A8"), ("decode", "decode_ms", 1e-3, "#4E9A5F"), ("post", "post_s", 1, "#C0392B")]
ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="LABEL=folder ...")
ap.add_argument("--out", required=True); ap.add_argument("--final")
a = ap.parse_args()


def load(folder):
    rows = list(csv.DictReader(open(Path(folder) / "breakdown.csv")))
    g = lambda r, k, m: (float(r[k]) * m) if r.get(k) not in (None, "") else 0.0
    return [[g(r, k, m) for _, k, m, _ in STAGES] + [float(r["start_s"])] for r in rows]


runs = [(p.split("=", 1)[0], load(p.split("=", 1)[1])) for p in a.runs]
final = a.final or runs[-1][0]
XMAX = max(sum(st.mean(r[j] for r in rows) for j in range(len(STAGES))) for _, rows in runs) * 1.25
fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
for i, (lab, rows) in enumerate(runs):
    left = 0; means = [st.mean(r[j] for r in rows) for j in range(len(STAGES))]
    for j, (name, _, _, col) in enumerate(STAGES):
        ax.barh(i, means[j], left=left, color=col, label=name if i == 0 else None, edgecolor="white")
        if means[j] > 0.045 * XMAX:
            ax.text(left + means[j] / 2, i, f"{means[j]:.1f}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        left += means[j]
    ax.text(left + 1, i, f"{left:.1f} s  (n={len(rows)})", va="center", fontsize=9)
ax.set_yticks(range(len(runs))); ax.set_yticklabels([l for l, _ in runs]); ax.invert_yaxis()
ax.set_xlabel("seconds from frame to posted record (mean per record)"); ax.set_title("Where the time goes, step by step", loc="left", fontsize=11)
ax.set_xlim(0, XMAX)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
rows = dict(runs)[final]
for i, r in enumerate(rows):
    bottom = 0
    for j, (_, _, _, col) in enumerate(STAGES):
        bx.bar(i, r[j], bottom=bottom, color=col, edgecolor="white"); bottom += r[j]
    bx.text(i, bottom + 0.15, f"{bottom:.1f}", ha="center", fontsize=8)
bx.set_xticks(range(len(rows))); bx.set_xticklabels([f"{r[-1]:.0f}s" for r in rows], fontsize=8)
bx.set_xlabel("entry time of each record in the stream"); bx.set_ylabel("seconds"); bx.set_title(f"Every record of the final step ({final})", loc="left", fontsize=11)
for sp in ("top", "right"): bx.spines[sp].set_visible(False)
fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=len(STAGES), frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1)); Path(a.out).parent.mkdir(parents=True, exist_ok=True); fig.savefig(a.out, dpi=150); print("saved", a.out)
