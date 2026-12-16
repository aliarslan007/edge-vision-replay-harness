#!/usr/bin/env python3
"""Draw the system architecture (for slides and report).  python3 tools/m3/architecture_diagram.py figures/architecture.png"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

out = sys.argv[1] if len(sys.argv) > 1 else "figures/architecture.png"
fig, ax = plt.subplots(figsize=(15, 8.2)); ax.set_xlim(0, 150); ax.set_ylim(0, 82); ax.axis("off")
INK = "#222222"; BL = "#DCE8F5"; GR = "#E3F1E6"; OR = "#FBE9D3"; GY = "#EEEEEE"; PU = "#EADFF3"


def box(x, y, w, h, title, sub="", fc=BL, ec="#4C78A8", fs=11):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec=ec, lw=1.5))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=fs, fontweight="bold", color=INK)
    if sub: ax.text(x + w / 2, y + h - 5.6, sub, ha="center", va="top", fontsize=8.6, color=INK, linespacing=1.35)


def arrow(x0, y0, x1, y1, label="", dash=False, ls_off=(0, 1.6)):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=15, lw=1.6, color=INK,
                                 linestyle="--" if dash else "-"))
    if label: ax.text((x0 + x1) / 2 + ls_off[0], (y0 + y1) / 2 + ls_off[1], label, ha="center", fontsize=8, color="#555555")


ax.text(75, 79.5, "Event-triggered VLM logging on a Raspberry Pi 5: system architecture", ha="center", fontsize=14, fontweight="bold")

# top row: the pipeline
ax.add_patch(FancyBboxPatch((1, 41), 148, 33, boxstyle="round,pad=0.3,rounding_size=2", fc="white", ec="#999999", lw=1, ls=":"))
ax.text(3, 72, "Pipeline under test (the thing we make fast)", fontsize=9, color="#777777", style="italic")
box(3, 46, 20, 22, "Frame source", "recorded stream\n(JPEG list / video)\nor live camera\n\nreplayed at 1x\nreal time", GY, "#888888")
box(27, 46, 25, 22, "Gate  (core 0)", "MOG2 motion\n-> YOLO11n person\n   detector (ONNX)\n-> IoU tracker + re-ID\n\none event per visit", OR, "#D98C2B")
box(56, 46, 21, 22, "Crop + resize", "crop to the detected\nperson, 224 px\n\n(smaller image =\nfewer tokens)", OR, "#D98C2B")
box(81, 46, 21, 22, "Bounded queue", "capacity 1\ndrop-oldest policy\n\nnever grows,\nnever blocks the\nreplay clock", PU, "#8E6BB0")
box(106, 46, 43, 22, "VLM server  (llama.cpp, cores 1-3)", "Qwen3.5-2B decoder + vision encoder (mmproj)\ncached system prompt, thinking off\nJSON-schema constrained output\n(upper/lower colour, outerwear, bag, glasses)\n\none call at a time (-np 1, 4096 ctx)", GR, "#4E9A5F")
for x0, x1 in [(23, 27), (52, 56), (77, 81), (102, 106)]:
    arrow(x0 + 0.3, 57, x1 - 0.3, 57)

# middle: records out
box(106, 24, 43, 13, "Record  (JSON, one per person entry)", "stream time, posted-at time, attributes, latency, call id", "#FFFFFF", "#4E9A5F", fs=10)
arrow(127.5, 45.5, 127.5, 37.6, "posted", ls_off=(5, 0))
box(63, 5, 24, 15, "Live dashboard", "records as they arrive,\nstage timing, queue,\ndrops, speed-up", BL, "#4C78A8", fs=10)
box(91, 5, 24, 15, "records.jsonl", "same records,\nwritten as they arrive", BL, "#4C78A8", fs=10)
box(119, 5, 30, 15, "Webhook (optional)", "HTTP POST to any URL;\na failing sink never\nstalls the VLM", BL, "#4C78A8", fs=10)
ax.text(62, 24.5, "sinks only listen to the event log,\nso they cannot slow or crash the run", ha="left", va="bottom", fontsize=8.5, color="#555555", style="italic")
arrow(118, 23.5, 78, 20.6); arrow(127.5, 23.5, 103, 20.6); arrow(138, 23.5, 138, 20.6)

# left bottom: measuring
box(3, 5, 26, 33, "Measurement", "event log (JSONL):\nframe, gate, drop, queue,\nvlm start/end, stages, record\n\npower logger (W, temp,\nthrottle flags)\nmemory poller (RSS)", GY, "#888888", fs=10)
box(33, 5, 26, 33, "Scoring + lineage", "entry recall, duplicates/h,\nfalse records/h, time-to-post,\nattribute accuracy,\nhallucination, duty cycle,\ndrops, energy per record\n\n-> one lineage row per change\n   (kept / discarded)", GY, "#888888", fs=10)
arrow(29.3, 21, 32.7, 21)
arrow(16, 45.5, 16, 38.6, "every stage logs an event", dash=True, ls_off=(10, 0))

fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white"); print("saved", out)
