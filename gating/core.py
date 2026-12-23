"""Gate logic as a pure function of (time, motion fraction, detections).

Because it never touches an image, the same code runs live inside the harness (PersonGate) and
offline over cached detections (sweep.py), so a threshold sweep takes seconds and the chosen
operating point behaves identically on the Pi.

Chain per sampled frame:
  1. change gate : the detector is woken only if motion >= motion_thr, or a track is still alive
  2. detector    : person boxes with score >= conf and area >= min_box_area
  3. tracker     : greedy IoU association (centre distance as a fallback at low frame rates)
  4. decision    : a track that has >= min_hits detections, is >= settle_s old and is not part of the
                   same visit as a recently sent track is sent to the VLM exactly once
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np


@dataclass
class GateConfig:
    conf: float = 0.35              # detector score threshold (the main operating-curve knob)
    motion_thr: float = 0.003       # foreground fraction that wakes the detector
    min_box_area: float = 0.01      # smallest person box, as a fraction of the frame area
    iou_match: float = 0.2          # minimum IoU to continue a track
    center_match: float = 0.75      # else: centre distance / max(box w, h) below this continues it
    min_hits: int = 2               # detections before a track counts as a real person
    max_lost_s: float = 1.5         # a track unseen for this long is closed
    settle_s: float = 0.0           # wait this long after a track starts before sending (better crop)
    visit_window_s: float = 0.0     # a new track within this gap after a sent track is the same visit (0 = off)
    reid_thr: Optional[float] = None    # appearance distance below which a returning person is the same visit
    reid_window_s: float = 30.0
    always_detect: bool = False     # ignore the change gate (baseline for the power comparison)

    def to_dict(self):
        return asdict(self)


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center_dist(a, b) -> float:
    """Distance between centres relative to the larger side of box a."""
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return math.hypot(ax - bx, ay - by) / max(a[2] - a[0], a[3] - a[1], 1.0)


@dataclass
class Det:
    box: tuple
    score: float
    sig: Optional[np.ndarray] = None


@dataclass
class Track:
    tid: int
    box: tuple
    first_t: float
    last_t: float
    hits: int = 1
    max_score: float = 0.0
    sig_sum: Optional[np.ndarray] = None
    sig_n: int = 0
    best_q: float = -1.0
    best_box: Optional[tuple] = None
    best_t: float = 0.0
    best_crop: Optional[np.ndarray] = field(default=None, repr=False)
    sent: bool = False
    suppressed: Optional[str] = None
    sent_t: Optional[float] = None
    history: list = field(default_factory=list)      # (t, box, score), kept for crop extraction

    @property
    def sig(self):
        return None if self.sig_sum is None else self.sig_sum / max(1, self.sig_n)


def sig_distance(a, b) -> float:
    """Bhattacharyya distance between two normalised histograms (0 = same, 1 = different)."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if a.shape[0] == 512:                          # cosine distance for re-ID embeddings
        return 1.0 - float(np.dot(a, b)) / max(1e-9, float(np.linalg.norm(a) * np.linalg.norm(b)))
    bc = float(np.sum(np.sqrt(np.clip(a, 0, None) * np.clip(b, 0, None))))
    bc /= max(1e-9, math.sqrt(float(a.sum()) * float(b.sum())) )
    return math.sqrt(max(0.0, 1.0 - bc))


@dataclass
class StepResult:
    passed: bool
    reason: str                       # why: new_track, suppressed_same_visit, no_motion, no_person, tracking, ...
    detector_ran: bool
    n_det: int
    tracks_sent: list                 # Track objects sent on this step (usually 0 or 1)
    n_active: int
    motion: float


class GateCore:
    def __init__(self, cfg: GateConfig, frame_shape=(600, 800)):
        self.cfg, self.H, self.W = cfg, frame_shape[0], frame_shape[1]
        self.active: list[Track] = []
        self.closed: list[Track] = []
        self.sent: list[Track] = []
        self._next = 0

    # ---- helpers ----
    def _keep(self, d: Det) -> bool:
        x1, y1, x2, y2 = d.box
        area = (x2 - x1) * (y2 - y1) / float(self.H * self.W)
        return d.score >= self.cfg.conf and area >= self.cfg.min_box_area

    def _associate(self, dets, t):
        cfg = self.cfg
        pairs = []
        for ti, tr in enumerate(self.active):
            for di, d in enumerate(dets):
                v = iou(tr.box, d.box)
                if v >= cfg.iou_match:
                    pairs.append((v + 1.0, ti, di))           # IoU matches rank above distance matches
                else:
                    cd = center_dist(tr.box, d.box)
                    if cd <= cfg.center_match:
                        pairs.append((1.0 - cd, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d, match = set(), set(), {}
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti); used_d.add(di); match[ti] = di
        return match, [i for i in range(len(dets)) if i not in used_d]

    def _quality(self, box, score):
        x1, y1, x2, y2 = box
        area = (x2 - x1) * (y2 - y1) / float(self.H * self.W)
        edge = 0.5 if (x1 <= 2 or x2 >= self.W - 3 or y1 <= 2 or y2 >= self.H - 3) else 1.0   # cut off by the frame
        return score * math.sqrt(area) * edge

    def _update_track(self, tr, d: Det, t, img=None, crop_fn=None):
        tr.box, tr.last_t = d.box, t
        tr.hits += 1
        tr.max_score = max(tr.max_score, d.score)
        tr.history.append((t, d.box, d.score))
        if d.sig is not None:
            tr.sig_sum = d.sig.copy() if tr.sig_sum is None else tr.sig_sum + d.sig
            tr.sig_n += 1
        q = self._quality(d.box, d.score)
        if q > tr.best_q:
            tr.best_q, tr.best_box, tr.best_t = q, d.box, t
            if crop_fn is not None:
                tr.best_crop = crop_fn(d.box)

    # ---- main step ----
    def step(self, t: float, motion: float, detect_fn: Callable[[], list], crop_fn=None) -> StepResult:
        cfg = self.cfg
        # close tracks that were not seen for too long
        still = []
        for tr in self.active:
            (self.closed if t - tr.last_t > cfg.max_lost_s else still).append(tr)
        self.active = still

        run = cfg.always_detect or motion >= cfg.motion_thr or bool(self.active)
        if not run:
            return StepResult(False, "no_motion", False, 0, [], 0, motion)

        dets = [d for d in detect_fn() if self._keep(d)]
        match, new_idx = self._associate(dets, t)
        for ti, di in match.items():
            self._update_track(self.active[ti], dets[di], t, crop_fn=crop_fn)
        for di in new_idx:
            d = dets[di]
            tr = Track(self._next, d.box, t, t, 1, d.score)
            self._next += 1
            tr.history.append((t, d.box, d.score))
            if d.sig is not None:
                tr.sig_sum, tr.sig_n = d.sig.copy(), 1
            tr.best_q, tr.best_box, tr.best_t = self._quality(d.box, d.score), d.box, t
            if crop_fn is not None:
                tr.best_crop = crop_fn(d.box)
            self.active.append(tr)

        sent_now, reason = [], ("tracking" if self.active else "no_person")
        for tr in self.active:
            if tr.sent or tr.suppressed or tr.hits < cfg.min_hits or (t - tr.first_t) < cfg.settle_s:
                continue
            why = self._same_visit(tr)
            if why:
                tr.suppressed = why
                reason = "suppressed_" + why
                continue
            tr.sent, tr.sent_t = True, t
            self.sent.append(tr)
            sent_now.append(tr)
            reason = "new_track"
        return StepResult(bool(sent_now), reason, True, len(dets), sent_now, len(self.active), motion)

    def _same_visit(self, tr: Track) -> Optional[str]:
        cfg = self.cfg
        for p in reversed(self.sent):
            gap = tr.first_t - p.last_t          # < 0: they overlap in time, so two different people
            if gap < 0:
                continue
            if cfg.visit_window_s > 0 and gap <= cfg.visit_window_s:
                return "time_window"
            if cfg.reid_thr is not None and gap <= cfg.reid_window_s and tr.sig is not None and p.sig is not None:
                if sig_distance(tr.sig, p.sig) <= cfg.reid_thr:
                    return "reid"
        return None
