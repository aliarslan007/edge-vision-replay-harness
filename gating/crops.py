"""Save the best crops of every track, named by the ground-truth subject they overlap (for P4's resolution sweep
and for Manal's crop timing). Quality = score x sqrt(area fraction) x edge penalty (boxes cut by the frame count
half) x sharpness/(sharpness+100), sharpness = variance of the Laplacian of the crop."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .core import GateConfig
from .gate import crop_box
from . import offline as off


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def extract_crops(cache: dict, gt: dict, cfg: GateConfig, source_path: str, out_dir, per_track: int = 3,
                  pad: float = 0.15, native_fps=None):
    from harness.sources import open_source
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    core, _ = off.run_gate(cache, cfg)
    H, W = cache["shape"]
    tracks = [t for t in core.closed + core.active if t.hits >= cfg.min_hits]
    entries = gt["entries"]

    def q(box, s):
        x1, y1, x2, y2 = box
        edge = 0.5 if (x1 <= 2 or x2 >= W - 3 or y1 <= 2 or y2 >= H - 3) else 1.0
        return s * ((x2 - x1) * (y2 - y1) / (H * W)) ** 0.5 * edge

    wanted = {}
    for tr in tracks:
        top = sorted(tr.history, key=lambda h: -q(h[1], h[2]))[: per_track * 3]
        for t, box, s in top:
            wanted.setdefault(round(t, 4), []).append((tr.tid, box, s))
    src = open_source(source_path, native_fps)
    got = {}
    for t in sorted(wanted):
        r = src.read(t)
        if r is None:
            continue
        img = r[0]
        for tid, box, s in wanted[t]:
            c = crop_box(img, box, pad)
            if c.size == 0:
                continue
            lap = float(cv2.Laplacian(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            got.setdefault(tid, []).append((q(box, s) * lap / (lap + 100.0), t, box, s, c))
    src.close()

    index, counts = [], {}
    for tr in tracks:
        ov = [(_overlap(tr.first_t, tr.last_t, e["start_s"], e["end_s"]), e) for e in entries]
        best_ov, e = max(ov, key=lambda x: x[0]) if ov else (0.0, None)
        if e is not None and best_ov >= 0.3:
            key = f"{e['subject_id']}_{e['portal']}"
            sub = out
        else:
            key, e, sub = f"falsetrack{tr.tid:03d}", None, out / "false_tracks"
            sub.mkdir(exist_ok=True)
        for rank, (sc, t, box, s, c) in enumerate(sorted(got.get(tr.tid, []), key=lambda x: -x[0])[:per_track]):
            n = counts.get(key, 0); counts[key] = n + 1
            fn = f"{key}_{n}.jpg"
            cv2.imwrite(str(sub / fn), c, [cv2.IMWRITE_JPEG_QUALITY, 95])
            index.append({"file": str((sub / fn).relative_to(out)), "track": tr.tid, "entry_id": e["entry_id"] if e else None,
                          "subject_id": e["subject_id"] if e else None, "portal": e["portal"] if e else None,
                          "media_ts": t, "box": [round(v, 1) for v in box], "det_score": round(s, 3),
                          "quality": round(sc, 4), "sent_to_vlm": tr.sent})
    (out / "index.json").write_text(json.dumps(index, indent=1))
    return index
