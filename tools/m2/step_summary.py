#!/usr/bin/env python3
"""Print one lineage-table row from a harness run folder + power log + memory log.

  python3 step_summary.py --run runs/L1 --power runs/L1_power.csv --mem runs/L1_mem.txt --step L1

Power and harness events share the same clock (time.monotonic), so energy is cut to the
exact run window and to each VLM call.
"""
import argparse, csv, json, statistics as st
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--power", required=True)
ap.add_argument("--mem", required=True)
ap.add_argument("--step", default="")
a = ap.parse_args()

run = Path(a.run)
m = json.loads((run / "metrics.json").read_text())
ev = [json.loads(l) for l in open(run / "events.jsonl") if l.strip()]

pw = []
with open(a.power) as f:
    for r in csv.DictReader(f):
        pw.append((float(r["t_mono"]), float(r["power_w"]), float(r["temp_c"]), r["throttled"]))


def energy(t0, t1):
    s = [p for p in pw if t0 <= p[0] <= t1]
    if len(s) < 2:
        return None, None
    e = sum((b[0] - x[0]) * (x[1] + b[1]) / 2 for x, b in zip(s, s[1:]))
    return e, e / (s[-1][0] - s[0][0])


t_start = next(e["wall_ts"] for e in ev if e["ev"] == "run_start")
t_end = max(e["wall_ts"] for e in ev if e["ev"] in ("run_end", "stream_end", "record", "vlm_end"))
run_E, run_W = energy(t_start, t_end)

starts = {e["call_id"]: e["wall_ts"] for e in ev if e["ev"] == "vlm_start"}
ends = [e for e in ev if e["ev"] == "vlm_end" and e["call_id"] in starts]
call_E = [energy(starts[e["call_id"]], e["wall_ts"])[0] for e in ends]
call_E = [x for x in call_E if x]
svc = [e["wall_ts"] - starts[e["call_id"]] for e in ends]
cache = [e.get("cache_n") for e in ends if e.get("cache_n") is not None]
pre = [e.get("encode_prefill_ms") for e in ends if e.get("encode_prefill_ms")]
dec = [e.get("decode_ms") for e in ends if e.get("decode_ms")]
pn = [e.get("prompt_n") for e in ends if e.get("prompt_n")]

rss, used = [], []
for line in open(a.mem):
    p = line.split()
    if len(p) == 3:
        rss.append(int(p[1])); used.append(int(p[2]))

win = [p for p in pw if t_start <= p[0] <= t_end]
flags = sorted({p[3] for p in win})
n_rec = m["records"]["n_records"]
ent = m["entries"]


def g(x, nd=2):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


rows = [
    ("Entry recall", g(ent["entry_recall"])),
    ("Visits caught", f'{round(ent["entry_recall"] * ent["n_visits"])} of {ent["n_visits"]}'),
    ("Duplicates / h", g(m["records"]["duplicates_per_hour"], 1)),
    ("False records / h", g(m["records"]["false_per_hour"], 1)),
    ("Invalid outputs", g(m["records"]["n_invalid_outputs"])),
    ("Time-to-post median (s)", g(m["time_to_post"]["median_s"], 1)),
    ("TTP looks unbounded?", g(m["time_to_post"]["growth"]["looks_unbounded"])),
    ("Attribute accuracy", g(m["attributes"]["attribute_accuracy"])),
    ("Hallucination rate", g(m["attributes"]["hallucination_rate"])),
    ("VLM duty cycle", g(m["vlm"]["duty_cycle"])),
    ("Dropped frames", f'{m["frames"]["dropped"]} of {m["frames"]["offered"]}'),
    ("Late frames (must be 0)", g(m["frames"]["late_frames"])),
    ("Max queue length", g(m["queue"]["max_length"])),
    ("VLM calls / records", f'{m["vlm"]["calls"]} / {n_rec}'),
    ("Service time per call, median (s)", g(st.median(svc), 1) if svc else "—"),
    ("  prompt tokens (median)", g(st.median(pn)) if pn else "—"),
    ("  cache_n reused (median)", g(st.median(cache)) if cache else "—"),
    ("  encoder+prefill (s, median)", g(st.median(pre) / 1000, 1) if pre else "—"),
    ("  decode (s, median)", g(st.median(dec) / 1000, 1) if dec else "—"),
    ("Peak llama-server RSS (GB)", g(max(rss) / 1e6) if rss else "—"),
    ("Peak system used memory (GB)", g(max(used) / 1000) if used else "—"),
    ("Mean power over run (W)", g(run_W)),
    ("Energy per VLM call (kJ, median)", g(st.median(call_E) / 1000) if call_E else "—"),
    ("Run energy per posted record (kJ)", g(run_E / n_rec / 1000) if run_E and n_rec else "—"),
    ("Max temp (C)", g(max(p[2] for p in win), 1) if win else "—"),
    ("Throttled flags", " ".join(flags) + ("" if flags == ["0x0"] else "  <-- WARNING: run not valid")),
    ("Run time (min)", g(m["run"]["run_wall_s"] / 60, 1)),
    ("Stream length (s)", g(m["run"]["scored_stream_s"], 1)),
]
print(f"\n===== {a.step}  ({run}) =====")
for k, v in rows:
    print(f"{k:<36} {v}")
(run / "lineage_row.json").write_text(json.dumps(dict(rows), indent=1))
print(f"(saved to {run}/lineage_row.json)")
