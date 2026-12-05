"""YOLO person detector on onnxruntime (CPU).

Export once on a laptop:   yolo export model=yolo11n.pt format=onnx imgsz=320
Output of a YOLO11/YOLOv8 detect model: (1, 4 + n_classes, n_anchors), boxes as cx, cy, w, h in
input pixels, class scores already sigmoided, no objectness column. Class 0 = person.
"""
from __future__ import annotations

import cv2
import numpy as np


class YoloOnnxDetector:
    def __init__(self, onnx_path: str, imgsz: int = 320, conf: float = 0.25, iou: float = 0.5,
                 person_class: int = 0, threads: int = 1, min_conf_keep: float = None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads        # keep the detector on few cores, away from the VLM
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0]
        shp = self.inp.shape                      # [1, 3, H, W], H/W may be dynamic strings
        self.imgsz = int(shp[2]) if isinstance(shp[2], int) else imgsz
        self.imgsz_w = int(shp[3]) if isinstance(shp[3], int) else imgsz
        self.conf, self.iou, self.cls = conf, iou, person_class
        self.last_ms = 0.0
        self.path = onnx_path

    def describe(self) -> dict:
        return {"detector": "yolo_onnx", "onnx": self.path, "imgsz": [self.imgsz, self.imgsz_w],
                "conf": self.conf, "iou": self.iou, "ort": __import__("onnxruntime").__version__}

    # ---- pre / post processing ----
    def _letterbox(self, img):
        h, w = img.shape[:2]
        r = min(self.imgsz / h, self.imgsz_w / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = (self.imgsz - nh) // 2, (self.imgsz_w - nw) // 2
        canvas = np.full((self.imgsz, self.imgsz_w, 3), 114, np.uint8)
        canvas[top:top + nh, left:left + nw] = resized
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0   # BGR -> RGB, NCHW
        return np.ascontiguousarray(x), r, left, top

    def decode(self, out: np.ndarray, r: float, left: int, top: int, shape, conf: float):
        """out: (1, 4+nc, N). Returns list of (x1, y1, x2, y2, score) in ORIGINAL image pixels."""
        p = out[0]
        if p.shape[0] > p.shape[1]:               # some exports are (N, 4+nc)
            p = p.T
        scores = p[4 + self.cls]
        keep = scores >= conf
        if not keep.any():
            return []
        b, s = p[:4, keep], scores[keep]
        cx, cy, w, h = b
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        H, W = shape[:2]
        x1 = np.clip((x1 - left) / r, 0, W - 1); x2 = np.clip((x2 - left) / r, 0, W - 1)
        y1 = np.clip((y1 - top) / r, 0, H - 1); y2 = np.clip((y2 - top) / r, 0, H - 1)
        boxes = np.stack([x1, y1, x2 - x1, y2 - y1], 1)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), s.tolist(), conf, self.iou)
        idx = np.array(idx).reshape(-1)
        return [(float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]), float(s[i])) for i in idx]

    def detect(self, img: np.ndarray, conf: float = None):
        import time
        t = time.perf_counter()
        x, r, left, top = self._letterbox(img)
        out = self.sess.run(None, {self.inp.name: x})[0]
        res = self.decode(out, r, left, top, img.shape, self.conf if conf is None else conf)
        self.last_ms = (time.perf_counter() - t) * 1000
        return res
