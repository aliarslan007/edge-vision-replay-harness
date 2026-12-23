"""Download OSNet x0.25 trained for person re-ID on MSMT17 and export it to ONNX for the gate.
Run once from ~/a2/m2 (venv active, needs torch):  python3 export_osnet.py
Writes models/osnet_x0_25_msmt17.onnx (input 1x3x256x128 RGB, ImageNet mean/std; output 512-d feature)."""
import hashlib, os, sys, time, urllib.request
import numpy as np, torch
sys.path.insert(0, ".")
from gating.osnet import osnet_x0_25

URLS = ["https://huggingface.co/spaces/rachana219/MODT2/resolve/main/trackers/strongsort/deep/checkpoint/osnet_x0_25_msmt17.pth",
        "https://huggingface.co/spaces/xfys/yolov5_tracking/resolve/main/weights/osnet_x0_25_msmt17.pt"]
W = "models/osnet_x0_25_msmt17.pth"
OUT = "models/osnet_x0_25_msmt17.onnx"
os.makedirs("models", exist_ok=True)
if not os.path.exists(W):
    for u in URLS:
        try:
            print("download", u); urllib.request.urlretrieve(u, W); break
        except Exception as e:
            print("  failed:", e)
    else:
        sys.exit("could not download the weights")
print("weights sha256", hashlib.sha256(open(W, "rb").read()).hexdigest()[:16], os.path.getsize(W), "bytes")
ck = torch.load(W, map_location="cpu", weights_only=False)
sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
nc = sd["classifier.weight"].shape[0] if "classifier.weight" in sd else 1000
m = osnet_x0_25(num_classes=nc, pretrained=False, loss="softmax")
missing, unexpected = m.load_state_dict(sd, strict=False)
print("classes", nc, "missing", missing, "unexpected", unexpected[:5])
if [k for k in missing if not k.startswith("classifier")]:
    sys.exit("weights do not match OSNet x0.25")
m.eval()
x = torch.randn(1, 3, 256, 128)
with torch.no_grad():
    ref = m(x).numpy()
try:
    torch.onnx.export(m, x, OUT, input_names=["input"], output_names=["feat"], opset_version=17, dynamo=False)
except TypeError:                       # older torch: no dynamo argument
    torch.onnx.export(m, x, OUT, input_names=["input"], output_names=["feat"], opset_version=17)
import onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = 1
s = ort.InferenceSession(OUT, so, providers=["CPUExecutionProvider"])
out = s.run(None, {"input": x.numpy()})[0]
print("onnx output", out.shape, "max diff vs torch", float(np.abs(out - ref).max()))
t0 = time.perf_counter()
for _ in range(20): s.run(None, {"input": x.numpy()})
print(f"one crop on 1 thread: {(time.perf_counter() - t0) / 20 * 1000:.1f} ms")
print("wrote", OUT)
