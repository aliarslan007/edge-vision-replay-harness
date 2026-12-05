"""CLI: build the cache once, sweep the gate thresholds, write CSV + operating-curve plot.

  python -m gating.sweep --source streams/test_01.mp4 --gt streams/test_01.gt.json \
      --onnx models/yolo11n_320.onnx --sample-fps 4 --out runs/gate_sweep
"""
import argparse
import json
from pathlib import Path

from .core import GateConfig
from .detector import YoloOnnxDetector
from . import offline as off


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--sample-fps", type=float, default=4.0)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None, help="reuse / write the detection cache here")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--max-duration", type=float, default=None)
    a = ap.parse_args(argv)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gt = json.loads(Path(a.gt).read_text())
    cache_path = Path(a.cache) if a.cache else out / f"cache_{a.sample_fps:g}fps.pkl"
    if cache_path.exists():
        cache = off.load_cache(cache_path)
        print("using cache", cache_path)
    else:
        det = YoloOnnxDetector(a.onnx, imgsz=a.imgsz, threads=a.threads)
        cache = off.build_cache(a.source, det, a.sample_fps, max_duration=a.max_duration)
        off.save_cache(cache, cache_path)
    base = GateConfig()
    # 1. the main operating curve: detector confidence, everything else at its default
    curve = off.sweep(cache, gt, base, {"conf": [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55, 0.65, 0.75]})
    off.to_csv(curve, out / "curve_conf.csv")
    off.plot_operating_curve(curve, "conf", out / "operating_curve_conf.png", "Gate operating curve: detector confidence")
    # 2. the other knobs, one at a time
    for name, vals in {"motion_thr": [0.0005, 0.001, 0.003, 0.01, 0.03, 0.1], "min_hits": [1, 2, 3, 4],
                       "visit_window_s": [0, 2, 3, 4, 6, 10, 20], "reid_thr": [0.1, 0.2, 0.3, 0.4, 0.5], "min_box_area": [0.003, 0.006, 0.01, 0.02, 0.04],
                       "settle_s": [0, 0.5, 1.0, 1.5]}.items():
        rows = off.sweep(cache, gt, base, {name: vals}, verbose=False)
        off.to_csv(rows, out / f"curve_{name}.csv")
        off.plot_operating_curve(rows, name, out / f"operating_curve_{name}.png", f"Gate: {name}")
    # 3. a joint grid to pick the final operating point
    grid = off.sweep(cache, gt, base, {"conf": [0.25, 0.35, 0.45], "min_hits": [2, 3], "visit_window_s": [0, 3, 6, 10],
                                       "reid_thr": [None, 0.3], "motion_thr": [0.003, 0.01]})
    off.to_csv(grid, out / "grid.csv")
    ok = [r for r in grid if r["missed"] == 0]
    best = min(ok or grid, key=lambda r: (r["missed"], r["duplicates"] + r["false_records"], r["invocations"]))
    print("best configuration:", {k: best[k] for k in best if not k.startswith("_")})
    (out / "best.json").write_text(json.dumps({k: best[k] for k in best if not k.startswith("_")}, indent=1))

    # three operating points for the Pi power runs (same settings, only the detector confidence differs)
    env = f"GATE_ONNX=models/yolo11n_320.onnx GATE_MOTION={best['motion_thr']:g} GATE_MIN_HITS={best['min_hits']} GATE_VISIT_WINDOW={best['visit_window_s']:g}"
    if best.get("reid_thr") is not None:
        env += f" GATE_REID={best['reid_thr']:g}"
    def flags(c):
        return f"--gate on --gate-spec gating.chain:make_gate --gate-threshold {c:g} --crop on --res 224"
    by_conf = sorted(curve, key=lambda r: r["conf"])
    permissive = by_conf[0]
    ok_rows = [r for r in by_conf if r["missed"] <= max(1, best["missed"])]
    strict = ok_rows[-1] if ok_rows else by_conf[-1]
    points = [("permissive", permissive["conf"]), ("balanced", best["conf"]), ("strict", strict["conf"])]
    runs = [{"name": n, "conf": c, "env": env, "flags": flags(c)} for n, c in points]
    (out / "power_runs.json").write_text(json.dumps(runs, indent=1))
    print("\nthresholds for the Pi power runs:")
    for r in runs:
        print(f"  {r['name']:<11} conf {r['conf']:<5} {r['env']} python run_replay.py ... {r['flags']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
