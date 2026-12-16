#!/usr/bin/env python3
"""Queue / scheduling comparison figure from harness event logs (any number of steps).

  python3 tools/m3/queue_compare.py --runs results/m2/pi_runs --steps L1 L2 L3 L4 --out figures/queue_compare.png

Left: for each step, a timeline in wall seconds since run start: VLM busy bars (vlm_start -> vlm_end),
queue length (step line), frame drops (x), and posts (triangles). Right: time-to-post per record
(post time minus the time the frame it came from was offered; the scored time-to-post in
metrics.json counts from the visit's entry, so its numbers can differ a little).
"""
import argparse, json, statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--runs", required=True); ap.add_argument("--steps", nargs="+", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

C_BUSY, C_Q, C_DROP, C_POST = "#4C78A8", "#444444", "#C0392B", "#2E8B57"
data = {}
for s in a.steps:
    ev = [json.loads(l) for l in open(Path(a.runs) / s / "events.jsonl") if l.strip()]
    t0 = next(e["wall_ts"] for e in ev if e["ev"] == "run_start")
    st = {e["call_id"]: e["wall_ts"] - t0 for e in ev if e["ev"] == "vlm_start"}
    busy = [(st[e["call_id"]], e["wall_ts"] - t0) for e in ev if e["ev"] == "vlm_end" and e["call_id"] in st]
    q = [(e["wall_ts"] - t0, e["length"]) for e in ev if e["ev"] == "queue"]
    drops = [e["wall_ts"] - t0 for e in ev if e["ev"] == "drop"]
    recs = [e for e in ev if e["ev"] == "record"]
    posts = sorted({round(e["post_wall_ts"] - t0, 3) for e in recs})
    ttp = [e["post_wall_ts"] - e["frame_wall_ts"] for e in recs]
    end = max([e["wall_ts"] for e in ev]) - t0
    data[s] = dict(busy=busy, q=q, drops=drops, posts=posts, ttp=ttp, end=end)

n = len(a.steps)
fig = plt.figure(figsize=(13, 1.9 * n + 1.8))
gs = fig.add_gridspec(n, 2, width_ratios=[2.6, 1])
xmax = max(d["end"] for d in data.values()) * 1.02
for i, s in enumerate(a.steps):
    d = data[s]; ax = fig.add_subplot(gs[i, 0])
    for b0, b1 in d["busy"]:
        ax.barh(0.5, b1 - b0, left=b0, height=0.5, color=C_BUSY, alpha=0.85, edgecolor="white", linewidth=2)
    if d["q"]:
        xs, ys = zip(*d["q"]); ax.step(xs, [0.1 + y * 0.8 for y in ys], where="post", color=C_Q, lw=1.2)
    ax.plot(d["drops"], [0.05] * len(d["drops"]), "x", color=C_DROP, ms=5)
    ax.plot(d["posts"], [0.95] * len(d["posts"]), "v", color=C_POST, ms=7)
    ax.set_xlim(0, xmax); ax.set_ylim(0, 1.1); ax.set_yticks([])
    ax.set_ylabel(s, rotation=0, ha="right", va="center", fontweight="bold")
    nrec = len(d["ttp"]); ax.set_title(f"{s}: {len(d['busy'])} VLM call(s), {nrec} record(s) posted, {len(d['drops'])} frame(s) dropped",
                                       loc="left", fontsize=9)
    if i < n - 1: ax.set_xticklabels([])
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.set_xlabel("wall-clock seconds since run start")
axr = fig.add_subplot(gs[:, 1])
for i, s in enumerate(a.steps):
    t = data[s]["ttp"]
    if t:
        m = statistics.median(t)
        axr.plot([i] * len(t), t, "o", color=C_BUSY, ms=7, alpha=0.8)
        axr.hlines(m, i - 0.3, i + 0.3, color="black", lw=2)
        axr.text(i + 0.35, m, f"median {m:.0f}s", va="center", fontsize=8)
    else:
        axr.text(i, 0, "no record", ha="center", va="bottom", fontsize=8, color=C_DROP)
axr.set_xlim(-0.6, n - 0.2)
axr.set_xticks(range(n)); axr.set_xticklabels(a.steps); axr.set_ylabel("frame offered -> post (s)   (dots = records, bar = median)")
axr.set_title("Delay from the frame to the post", fontsize=10)
for sp in ("top", "right"): axr.spines[sp].set_visible(False)
h = [plt.Rectangle((0, 0), 1, 1, color=C_BUSY, alpha=0.85), plt.Line2D([], [], color=C_Q), plt.Line2D([], [], marker="x", color=C_DROP, ls=""),
     plt.Line2D([], [], marker="v", color=C_POST, ls="")]
fig.legend(h, ["VLM busy", "queue length (0 or 1)", "frame dropped (oldest evicted)", "record posted"], loc="lower center", ncol=4, frameon=False)
fig.suptitle("Scheduling on the Pi: the VLM is the bottleneck, so each step shortens the busy bars", fontsize=12, y=0.995)
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=150)
print("saved", a.out)
