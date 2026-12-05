"""Offline evaluation of the gate on a composed stream, no VLM and no Pi needed.

1. build_cache : decode the stream at the sampling rate once; for every sampled frame store the MOG2 motion
                 fraction and ALL person detections above a low confidence floor (with appearance signatures).
2. run_gate    : replay GateCore over the cache for any GateConfig (milliseconds per configuration).
3. evaluate    : pretend a perfect VLM posted one record per frame the gate passed and score it with the team's
                 own harness scorer (harness.scoring.score): entry recall, duplicates, false records, per type.
So the numbers mean "what the gate alone costs or gains"; the VLM's own errors come on top.
"""
from __future__ import annotations

import itertools
import json
import pickle
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .core import Det, GateConfig, GateCore
from .gate import MotionGate, signature


def build_cache(source_path: str, detector, sample_fps: float, conf_floor: float = 0.10, with_sig: bool = True,
                native_fps: Optional[float] = None, max_duration: Optional[float] = None, verbose: bool = True) -> dict:
    from harness.sources import open_source
    src = open_source(source_path, native_fps)
    motion, frames = MotionGate(), []
    k, shape, t0 = 0, None, time.time()
    while True:
        t = k / sample_fps
        if max_duration is not None and t >= max_duration:
            break
        got = src.read(t)
        if got is None:
            break
        img, mts = got
        shape = img.shape[:2]
        m = motion(img)
        raw = detector.detect(img, conf=conf_floor)
        dets = [(b[0], b[1], b[2], b[3], b[4], signature(img, b[:4]) if with_sig else None) for b in raw]
        frames.append({"t": float(mts), "motion": m, "dets": dets})
        k += 1
        if verbose and k % 200 == 0:
            print(f"  cached {k} frames ({time.time() - t0:.0f}s)", flush=True)
    src.close()
    return {"source": str(source_path), "sample_fps": sample_fps, "conf_floor": conf_floor, "shape": shape,
            "frames": frames, "detector": detector.describe() if hasattr(detector, "describe") else str(detector)}


def save_cache(cache, path):
    with open(path, "wb") as fh:
        pickle.dump(cache, fh)


def load_cache(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def run_gate(cache: dict, cfg: GateConfig):
    core = GateCore(cfg, cache["shape"])
    results = []
    for fr in cache["frames"]:
        dets = fr["dets"]
        results.append((fr["t"], core.step(fr["t"], fr["motion"],
                                           lambda dets=dets: [Det(d[:4], d[4], d[5]) for d in dets])))
    return core, results


def synthetic_events(cache: dict, results, duration_s: float) -> list[dict]:
    """The event log a perfect VLM behind this gate would have produced (speed 1, t0 = 0)."""
    ev = [{"ev": "run_start", "wall_ts": 0.0, "sample_fps": cache["sample_fps"], "speed": 1.0, "source": {},
           "pipeline": {}, "meta": {}}]
    rid = 0
    for i, (t, r) in enumerate(results):
        ev.append({"ev": "frame", "wall_ts": t, "frame_id": i, "media_ts": t, "accepted": True})
        if r.passed:
            common = dict(frame_id=i, frame_media_ts=t, frame_wall_ts=t, post_wall_ts=t, post_media_ts=t, call_id=i)
            ev.append({"ev": "vlm_output", "wall_ts": t, "n_persons": 1, "parse_ok": True, "error": "", "raw": "", **common})
            ev.append({"ev": "record", "wall_ts": t, "record_id": rid, "person_index": 0, "person": {},
                       "parse_ok": True, **common})
            rid += 1
    end = max(duration_s, cache["frames"][-1]["t"] if cache["frames"] else 0)
    ev.append({"ev": "stream_end", "wall_ts": end, "n_frames": len(results), "n_dropped": 0, "n_late": 0,
               "media_end": end, "stream_end_media_ts": end, "drain_timeout_s": 0})
    ev.append({"ev": "run_end", "wall_ts": end, "drained": True})
    return ev


def evaluate(cache: dict, cfg: GateConfig, gt: dict) -> dict:
    from harness.scoring import score
    core, results = run_gate(cache, cfg)
    ev = synthetic_events(cache, results, gt.get("duration_s", 0))
    m = score(ev, gt, None)
    n = len(results)
    ran = sum(1 for _, r in results if r.detector_ran)
    ttp = m["time_to_post"]
    return {
        **{k: getattr(cfg, k) for k in ("conf", "motion_thr", "min_box_area", "min_hits", "settle_s",
                                        "visit_window_s", "reid_thr", "max_lost_s")},
        "invocations": sum(1 for _, r in results if r.passed),
        "visits": m["entries"]["n_visits"],
        "recall": m["entries"]["entry_recall"],
        "missed": len(m["entries"]["missed_visits"]),
        "duplicates": m["records"]["duplicates"],
        "false_records": m["records"]["false_records"],
        "false_in_hard_negatives": m["records"]["false_in_hard_negatives"],
        "duplicates_per_hour": m["records"]["duplicates_per_hour"],
        "false_per_hour": m["records"]["false_per_hour"],
        "trigger_delay_median_s": ttp["median_capture_delay_s"],
        "trigger_delay_p90_s": (float(np.percentile([x["capture_delay_s"] for x in m["_detail"]["ttp"]], 90))
                                if m["_detail"]["ttp"] else None),
        "detector_calls": ran, "detector_frac": ran / n if n else None,
        "invocations_per_visit": (sum(1 for _, r in results if r.passed) / m["entries"]["n_visits"]
                                  if m["entries"]["n_visits"] else None),
        "_missed_ids": m["entries"]["missed_visits"],
    }


def sweep(cache: dict, gt: dict, base: GateConfig, grid: dict, verbose: bool = True) -> list[dict]:
    names = list(grid)
    rows = []
    for vals in itertools.product(*[grid[n] for n in names]):
        cfg = GateConfig(**{**base.to_dict(), **dict(zip(names, vals))})
        rows.append(evaluate(cache, cfg, gt))
    if verbose:
        print(f"{len(rows)} configurations evaluated")
    return rows


def to_csv(rows, path):
    import csv
    keys = [k for k in rows[0] if not k.startswith("_")]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(r[k]) if isinstance(r[k], dict) else r[k]) for k in keys})


def plot_operating_curve(rows: list[dict], x: str, path, title: str = "Gate operating curve", extra_power=None):
    """One-at-a-time curve: rows differ only in `x`. extra_power: {x_value: watts} adds a power panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = sorted(rows, key=lambda r: r[x])
    xs = [r[x] for r in rows]
    panels = [("VLM invocations", [r["invocations"] for r in rows], "tab:blue"),
              ("Missed entries", [r["missed"] for r in rows], "tab:red"),
              ("False records", [r["false_records"] for r in rows], "tab:orange"),
              ("Duplicates", [r["duplicates"] for r in rows], "tab:purple")]
    if extra_power:
        panels.append(("Power (W)", [extra_power.get(v) for v in xs], "tab:green"))
    fig, axs = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.2))
    for ax, (name, ys, col) in zip(axs, panels):
        ax.plot(xs, ys, "o-", color=col)
        ax.set_title(name, fontsize=10); ax.set_xlabel(x); ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
