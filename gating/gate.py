"""PersonGate: the object the harness calls for every sampled frame (QueuedVLMPipeline(gate=...)).

    gate = PersonGate(YoloOnnxDetector("models/yolo11n_320.onnx", conf=0.35), GateConfig(conf=0.35),
                      crop=True, res=256)
    pipe = LlamaServerVLM(..., gate=gate)

It runs inside offer(), on the harness thread, so it must stay well under one sampling period.
Timings per call are logged (motion_ms, det_ms, total_ms); late_frames in metrics.json shows if it was too slow.
With crop=True the frame handed on is replaced by the padded best crop of the new track.
"""
from __future__ import annotations

import json
import time
from typing import Optional

import cv2
import numpy as np

from .core import Det, GateConfig, GateCore


_REID = None
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _reid_embed(crop: np.ndarray) -> np.ndarray:
    """OSNet x0.25 (MSMT17) embedding of a person crop, L2-normalised. Runs on the gate's core with one thread."""
    global _REID
    if _REID is None:
        import os, onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        _REID = ort.InferenceSession(os.environ["GATE_REID_MODEL"], so, providers=["CPUExecutionProvider"])
    x = cv2.resize(crop, (128, 256), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].astype(np.float32) / 255.0
    x = ((x - _MEAN) / _STD).transpose(2, 0, 1)[None]
    v = _REID.run(None, {"input": np.ascontiguousarray(x)})[0][0].astype(np.float32)
    return v / max(1e-9, float(np.linalg.norm(v)))


def signature(img: np.ndarray, box) -> Optional[np.ndarray]:
    """Upper-body and lower-body HSV histograms of the person box (cheap appearance signature)."""
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    crop = img[max(0, y1):y2, max(0, x1):x2]
    if crop.shape[0] < 8 or crop.shape[1] < 4:
        return None
    if __import__("os").environ.get("GATE_REID_MODEL"):   # GATE_REID_MODEL: person re-ID embedding
        return _reid_embed(crop)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = hsv.shape[0]
    parts = []
    for p in (hsv[: h // 2], hsv[h // 2:]):
        hist = cv2.calcHist([p], [0, 1], None, [8, 8], [0, 180, 0, 256]).ravel()
        parts.append(hist / max(1.0, hist.sum()))
    return np.concatenate(parts).astype(np.float32)


def crop_box(img: np.ndarray, box, pad: float = 0.15, res: Optional[int] = None) -> np.ndarray:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2 = max(0, int(x1 - pad * w)), min(W, int(x2 + pad * w))
    y1, y2 = max(0, int(y1 - pad * h)), min(H, int(y2 + pad * h))
    c = img[y1:y2, x1:x2]
    if res:
        s = res / max(c.shape[:2])
        if s < 1:
            c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return c


class MotionGate:
    """MOG2 background subtraction on a small copy of the frame; returns the foreground fraction."""

    def __init__(self, history: int = 120, var_threshold: float = 25, size=(320, 240)):
        self.bg = cv2.createBackgroundSubtractorMOG2(history=history, varThreshold=var_threshold, detectShadows=True)
        self.size = size
        self.k = np.ones((3, 3), np.uint8)

    def __call__(self, img: np.ndarray) -> float:
        small = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        m = self.bg.apply(small)
        m = (m == 255).astype(np.uint8)                 # 127 = shadow, ignored
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k)
        return float(m.sum()) / m.size


class PersonGate:
    def __init__(self, detector, cfg: Optional[GateConfig] = None, crop: bool = False, res: Optional[int] = 256,
                 crop_pad: float = 0.15, log_path: Optional[str] = None, mog_history: int = 120,
                 mog_var: float = 25, frame_shape=(600, 800), return_info: bool = False):
        # return_info=True: harness mode (P3's contract). The gate returns (passed, {"bbox", "score", "reason"}) and
        # leaves frame.image alone; the harness itself crops (--crop on --res N). False: old mode, gate returns bool.
        self.return_info, self._shape_seen = return_info, False
        self.det, self.cfg = detector, cfg or GateConfig()
        self.crop, self.res, self.pad = crop, res, crop_pad
        self.motion = MotionGate(mog_history, mog_var)
        self.core = GateCore(self.cfg, frame_shape)
        self.log: list[dict] = []
        self.log_path = log_path
        self.ctx = None
        self.last_sent: list[dict] = []

    def attach(self, ctx):
        """Optional: also write one `gate_detail` event per frame into the harness event log."""
        self.ctx = ctx

    def describe(self) -> dict:
        return {"gate": "mog2+yolo+iou", "config": self.cfg.to_dict(), "crop": self.crop, "res": self.res,
                "detector": self.det.describe() if hasattr(self.det, "describe") else str(self.det)}

    def __call__(self, frame):
        t_all = time.perf_counter()
        img, t = frame.image, frame.media_ts
        t = float(t)
        if not self._shape_seen:                                   # use the real frame size for the box-area rule
            self.core.H, self.core.W = img.shape[:2]
            self._shape_seen = True
        motion = self.motion(img)
        t_m = time.perf_counter()
        timing = {"det_ms": 0.0}

        def detect_fn():
            t_d = time.perf_counter()
            raw = self.det.detect(img, conf=self.cfg.conf)
            use_sig = self.cfg.reid_thr is not None
            out = [Det((b[0], b[1], b[2], b[3]), b[4], signature(img, b[:4]) if use_sig else None) for b in raw]
            timing["det_ms"] = (time.perf_counter() - t_d) * 1000
            return out

        crop_fn = (lambda box: crop_box(img, box, self.pad, self.res)) if self.crop else None
        r = self.core.step(t, motion, detect_fn, crop_fn)
        self.last_sent = []
        info = {"reason": r.reason, "score": float(max([tr.max_score for tr in r.tracks_sent] or [0.0]))}
        if r.passed and self.return_info:
            boxes = [tr.box for tr in r.tracks_sent]               # where the person is in THIS frame
            info["bbox"] = [float(min(b[0] for b in boxes)), float(min(b[1] for b in boxes)),
                            float(max(b[2] for b in boxes)), float(max(b[3] for b in boxes))]
            self.last_sent = [{"tid": tr.tid, "box": [float(v) for v in tr.box]} for tr in r.tracks_sent]
        elif r.passed and self.crop:
            boxes = []
            for tr in r.tracks_sent:
                boxes.append(tr.best_box or tr.box)
                self.last_sent.append({"tid": tr.tid, "box": [float(v) for v in tr.best_box or tr.box]})
            if len(boxes) == 1 and r.tracks_sent[0].best_crop is not None:
                frame.image = r.tracks_sent[0].best_crop          # best view of this person so far
            else:                                                   # several people sent at once: crop to all of them
                u = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
                frame.image = crop_box(img, u, self.pad, self.res)
        elif r.passed:
            self.last_sent = [{"tid": tr.tid, "box": [float(v) for v in tr.box]} for tr in r.tracks_sent]
        rec = {"frame_id": getattr(frame, "frame_id", None), "media_ts": t, "motion": round(motion, 5),
               "detector_ran": r.detector_ran, "n_det": r.n_det, "n_active": r.n_active, "passed": r.passed,
               "reason": r.reason, "motion_ms": round((t_m - t_all) * 1000, 2),
               "det_ms": round(timing["det_ms"], 2), "total_ms": round((time.perf_counter() - t_all) * 1000, 2)}
        self.log.append(rec)
        if self.ctx is not None:
            self.ctx.event("gate_detail", **{k: v for k, v in rec.items() if k != "media_ts"}, frame_media_ts=t)
        return (r.passed, info) if self.return_info else r.passed

    def stats(self) -> dict:
        n = len(self.log)
        if not n:
            return {"frames": 0}
        ran = [r for r in self.log if r["detector_ran"]]
        return {"frames": n, "passed": sum(r["passed"] for r in self.log),
                "detector_ran_frac": len(ran) / n,
                "mean_total_ms": float(np.mean([r["total_ms"] for r in self.log])),
                "max_total_ms": float(max(r["total_ms"] for r in self.log)),
                "mean_det_ms": float(np.mean([r["det_ms"] for r in ran])) if ran else 0.0,
                "mean_motion_ms": float(np.mean([r["motion_ms"] for r in self.log]))}

    def close(self):
        if self.log_path:
            with open(self.log_path, "w") as fh:
                for r in self.log:
                    fh.write(json.dumps(r) + "\n")
            with open(str(self.log_path) + ".summary.json", "w") as fh:
                json.dump({"describe": self.describe(), "stats": self.stats()}, fh, indent=1)
