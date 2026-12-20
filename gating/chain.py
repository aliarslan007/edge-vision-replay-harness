"""Entry point for P3's harness:   --gate on --gate-spec gating.chain:make_gate [--gate-threshold 0.35]

P3's CLI passes only `threshold` (here = detector confidence). Everything else is read from environment variables
so no harness code has to change (all optional):

  GATE_ONNX          path to the detector      (default models/yolo11n_320.onnx)
  GATE_MOTION        foreground fraction that wakes the detector   (0.003)
  GATE_MIN_HITS      detections before a person counts              (2)
  GATE_VISIT_WINDOW  seconds, same-visit window                     (0 = off)
  GATE_REID          appearance distance for same-visit check       (unset = off)
  GATE_MIN_AREA      smallest person box, fraction of frame         (0.01)
  GATE_SETTLE        seconds to wait before sending                 (0)
  GATE_THREADS       onnxruntime threads                            (1)
  GATE_LOG           write the per-frame gate log here at exit      (unset = no log)
  GATE_DETECTOR_SPEC module:Class  test hook, replaces the ONNX detector

Example (what power_runs.json prints):
  GATE_MIN_HITS=2 GATE_VISIT_WINDOW=3 python run_replay.py ... --gate on --gate-spec gating.chain:make_gate \
      --gate-threshold 0.35 --crop on --res 224
"""
from __future__ import annotations

import atexit
import importlib
import os

from .core import GateConfig
from .gate import PersonGate


def _env(name, cast, default):
    v = os.environ.get(name)
    return default if v in (None, "") else cast(v)


def make_gate(threshold=None, frame_shape=(600, 800)):
    conf = float(threshold) if threshold is not None else _env("GATE_CONF", float, 0.35)
    cfg = GateConfig(conf=conf, motion_thr=_env("GATE_MOTION", float, 0.003), min_box_area=_env("GATE_MIN_AREA", float, 0.01),
                     min_hits=_env("GATE_MIN_HITS", int, 2), visit_window_s=_env("GATE_VISIT_WINDOW", float, 0.0),
                     reid_thr=_env("GATE_REID", float, None), settle_s=_env("GATE_SETTLE", float, 0.0), reid_window_s=_env("GATE_REID_WINDOW", float, 30.0))
    spec = os.environ.get("GATE_DETECTOR_SPEC")
    if spec:
        mod, _, cls = spec.partition(":")
        det = getattr(importlib.import_module(mod), cls)()
    else:
        from .detector import YoloOnnxDetector
        onnx = _env("GATE_ONNX", str, "models/yolo11n_320.onnx")
        if not os.path.exists(onnx):
            raise FileNotFoundError(f"detector not found: {onnx} (set GATE_ONNX=/path/to/yolo11n_320.onnx)")
        det = YoloOnnxDetector(onnx, conf=conf, threads=_env("GATE_THREADS", int, 1))
    log = os.environ.get("GATE_LOG")
    gate = PersonGate(det, cfg, crop=False, log_path=log, frame_shape=frame_shape, return_info=True)
    if log:
        atexit.register(gate.close)          # P3's harness never calls close(): write the log when Python exits
    return gate
