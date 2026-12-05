"""Gating chain for A2: MOG2 change gate -> person detector (ONNX) -> IoU tracker -> VLM once per track."""
from .core import GateConfig, GateCore
from .detector import YoloOnnxDetector
from .gate import PersonGate
from .chain import make_gate
