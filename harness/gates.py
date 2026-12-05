"""Gates: decide which sampled frames reach the VLM, and (optionally) where the person is.

Contract (what P1's chain must provide):
    gate(frame) -> bool                      pass / block
    gate(frame) -> (bool, {"bbox": [x0,y0,x1,y1], "score": 0.9, "reason": "..."})
bbox is in pixels of the ORIGINAL frame; --crop on uses it. Frames are offered in time order, so a
gate may keep state (background model, tracker). It runs on the harness thread: keep it fast.

Plug in P1's chain without touching the harness:
    --gate on --gate-spec mypackage.chain:make_gate     (make_gate() must return a gate callable)
Without --gate-spec, --gate on uses the built-in Mog2Gate below (a stand-in: change gate only).
"""
from __future__ import annotations

import importlib

import cv2
import numpy as np


class Mog2Gate:
    """Change gate: MOG2 background subtraction. Passes a frame when enough foreground appears, then stays
    quiet for `cooldown_s` of STREAM time so one person gives about one pass (a crude stand-in for a tracker).
    A frame that is almost entirely foreground (> max_frac) is a global change (lighting), not a person."""

    def __init__(self, min_frac: float = 0.01, max_frac: float = 0.6, cooldown_s: float = 4.0, scale: int = 160):
        self.min_frac, self.max_frac, self.cooldown_s, self.scale = min_frac, max_frac, cooldown_s, scale
        self.bg = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=25, detectShadows=False)
        self.last_pass = -1e9

    def __call__(self, frame):
        h, w = frame.image.shape[:2]
        s = self.scale / max(h, w)
        small = cv2.resize(frame.image, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else frame.image
        fg = self.bg.apply(small)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        frac = float((fg > 0).mean())
        if frac < self.min_frac:
            return False, {"score": frac, "reason": "no_change"}
        if frac > self.max_frac:
            return False, {"score": frac, "reason": "global_change"}
        if frame.media_ts - self.last_pass < self.cooldown_s:
            return False, {"score": frac, "reason": "cooldown"}
        ys, xs = np.nonzero(fg)
        k = 1 / (s if s < 1 else 1)
        bbox = [xs.min() * k, ys.min() * k, (xs.max() + 1) * k, (ys.max() + 1) * k]
        self.last_pass = frame.media_ts
        return True, {"score": frac, "bbox": bbox, "reason": "motion"}


def load_gate(spec: str | None, threshold: float | None = None):
    """spec 'package.module:factory' -> factory(threshold=X) (or factory() if it takes no argument);
    None -> the built-in Mog2Gate(min_frac=threshold)."""
    if not spec:
        return Mog2Gate(min_frac=threshold) if threshold is not None else Mog2Gate()
    mod, _, fn = spec.partition(":")
    factory = getattr(importlib.import_module(mod), fn or "make_gate")
    if threshold is None:
        return factory()
    try:
        return factory(threshold=threshold)
    except TypeError:
        return factory()
