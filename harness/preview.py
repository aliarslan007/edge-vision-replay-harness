"""Live preview for the dashboard: the latest frame the harness offered, with the gate's decision drawn on it.

Cost on the timing-critical path is ONE tuple assignment per frame (`offer`) and one per gate decision (`gate`):
no copy, no resize, no JPEG. The JPEG is made later, in the dashboard's web-server thread, and only when a browser
asks for /preview.jpg. With no browser open the cost is zero. Encoding is rate limited (min_interval_s) and
skipped (the previous JPEG is re-sent) if another request is already encoding, so the web thread can never pile up.

What is drawn (on a copy downscaled to `width` px, never on the frame the pipeline uses):
  - a one-line label:  stream time + "gate: no motion | motion, no person | person tracked | repeat visit, not sent
    | SENT TO VLM | no gate"
  - when the gate sends a person to the VLM, that trigger frame is held for `hold_s` seconds with a thick green box
    around the person, then the preview goes back to the live frame.
"""
from __future__ import annotations

import collections
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

_REASON_TEXT = {
    "no_motion": "no motion", "no_change": "no motion", "no_person": "motion, no person",
    "tracking": "person tracked", "new_track": "SENT TO VLM", "motion": "SENT TO VLM",
    "global_change": "lighting change, ignored", "cooldown": "recent person, not sent",
}


def gate_text(passed: bool, reason: str) -> str:
    if passed:
        return "SENT TO VLM"
    if reason.startswith("suppressed"):
        return "repeat visit, not sent"
    return _REASON_TEXT.get(reason, reason or "no decision")


class PreviewBuffer:
    def __init__(self, width: int = 400, quality: int = 70, min_interval_s: float = 0.4, hold_s: float = 1.5):
        self.width, self.quality, self.min_interval_s, self.hold_s = width, quality, min_interval_s, hold_s
        self._latest: Optional[tuple] = None        # (image, frame_id, media_ts)
        self._gate: Optional[tuple] = None          # (frame_id, passed, reason)
        self._hold: Optional[tuple] = None          # (image, frame_id, media_ts, bbox, until_monotonic)
        self._cache: tuple = (0.0, None, None)      # (encoded_at, key, jpeg bytes)
        self._enc = threading.Lock()
        self.n_encoded = 0
        self.last_encode_ms = 0.0

    def reset(self) -> None:
        """New run: forget the previous run's frames so the panel does not show a stale picture."""
        self._latest = self._gate = self._hold = None
        self._cache = (0.0, None, None)

    # ---- harness thread: pointer assignments only ----
    def offer(self, frame) -> None:
        self._latest = (frame.image, frame.frame_id, frame.media_ts)

    def gate(self, frame, passed: bool, info: dict) -> None:
        reason = str(info.get("reason") or "")
        self._gate = (frame.frame_id, bool(passed), reason)
        if passed:
            lat = self._latest
            img = lat[0] if lat is not None and lat[1] == frame.frame_id else frame.image   # the uncropped frame
            bbox = info.get("bbox")
            self._hold = (img, frame.frame_id, frame.media_ts, list(bbox) if bbox is not None else None,
                          time.monotonic() + self.hold_s)

    # ---- web-server thread ----
    def jpeg(self) -> Optional[bytes]:
        now = time.monotonic()
        hold = self._hold
        if hold is not None and now < hold[4]:
            kind, img, fid, mts, bbox = "hold", hold[0], hold[1], hold[2], hold[3]
        else:
            lat = self._latest
            if lat is None:
                return None
            kind, (img, fid, mts), bbox = "live", lat, None
        key = (kind, fid)
        t_enc, ckey, cbytes = self._cache
        if ckey == key and cbytes is not None:
            return cbytes
        if kind == "live" and cbytes is not None and ckey is not None and ckey[0] == "live" and now - t_enc < self.min_interval_s:
            return cbytes                                    # rate limit live frames only; a hold start or end shows at once
        if not self._enc.acquire(blocking=False):            # someone else is encoding: send the old picture
            return cbytes
        try:
            t0 = time.perf_counter()
            g = self._gate
            if kind == "hold":
                label = f"t={mts:6.1f} s | gate: SENT TO VLM"
            elif g is None:
                label = f"t={mts:6.1f} s | no gate"
            else:
                label = f"t={mts:6.1f} s | gate: {gate_text(g[1], g[2])}"
            data = self._encode(img, bbox, label, highlight=(kind == "hold"))
            self.last_encode_ms = (time.perf_counter() - t0) * 1000
            self.n_encoded += 1
            self._cache = (time.monotonic(), key, data)
            return data
        finally:
            self._enc.release()

    def _encode(self, img: np.ndarray, bbox, label: str, highlight: bool) -> bytes:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]
        s = min(1.0, self.width / float(w))
        small = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img.copy()
        if bbox is not None:
            x0, y0, x1, y1 = [int(v * s) for v in bbox]
            cv2.rectangle(small, (x0, y0), (x1, y1), (60, 220, 60), 3 if highlight else 1)
        cv2.rectangle(small, (0, 0), (small.shape[1], 18), (0, 0, 0), -1)
        cv2.putText(small, label, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (60, 220, 60) if highlight else (230, 230, 230), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        return buf.tobytes() if ok else b""


class CropStore:
    """The picture the VLM actually saw for each call (gate crop, resized), kept for the dashboard and, if
    `out_dir` is set, saved as <out_dir>/call_<id>.jpg next to the run's events.jsonl.

    put() runs on the VLM worker thread, once per call (about 1 ms next to a call that takes seconds);
    the gate and the frame loop never touch it. At most `max_items` pictures are kept in memory."""

    def __init__(self, max_items: int = 400, quality: int = 80):
        self.max_items, self.quality = max_items, quality
        self._d: "collections.OrderedDict[int, bytes]" = collections.OrderedDict()
        self._lock = threading.Lock()
        self.out_dir: Optional[Path] = None

    def reset(self, out_dir=None) -> None:
        with self._lock:
            self._d.clear()
        self.out_dir = Path(out_dir) if out_dir else None
        if self.out_dir is not None:
            self.out_dir.mkdir(parents=True, exist_ok=True)

    def put(self, call_id: int, img: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        data = buf.tobytes()
        with self._lock:
            self._d[call_id] = data
            while len(self._d) > self.max_items:
                self._d.popitem(last=False)
        if self.out_dir is not None:
            try:
                (self.out_dir / f"call_{call_id}.jpg").write_bytes(data)
            except OSError:
                pass

    def get(self, call_id: int) -> Optional[bytes]:
        with self._lock:
            return self._d.get(call_id)
