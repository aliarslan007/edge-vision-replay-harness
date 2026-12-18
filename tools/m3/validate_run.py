#!/usr/bin/env python3
"""Sanity-check harness run folders before their numbers go into a table.

  python3 tools/m3/validate_run.py results/m2/pi_runs/L4 [more run folders ...] [--capacity 1] [--max-late 0.05]

Checks (events.jsonl vs metrics.json, plus the power/memory logs when present next to the folder):
  frames    every offered frame is accepted or dropped; none late; counts match metrics.json
  vlm       calls start/end in pairs, no errors, never two calls at once (-np 1), counts match metrics.json
  queue     length never above --capacity; drop events match the dropped count
  records   post after the frame it came from; record ids unique; parse_ok; count matches metrics.json
  clock     event times never go backwards (within each event type)
  hardware  power log covers the run; throttled flags all 0x0 (otherwise the run is not valid)
The baseline has an unbounded queue by design: validate it with --capacity 99.
Exit code 1 if any check FAILS (WARN does not fail).
"""
import argparse, csv, json, sys
from pathlib import Path


def load(run):
    ev = [json.loads(l) for l in open(run / "events.jsonl") if l.strip()]
    m = json.loads((run / "metrics.json").read_text())
    return ev, m


def validate(run, capacity, max_late):
    out = []
    add = lambda status, name, msg="": out.append((status, name, msg))
    ev, m = load(run)
    by = lambda k: [e for e in ev if e["ev"] == k]
    t0 = by("run_start")[0]["wall_ts"]

    # clock
    # the log writes a frame's gate line a few ms before its frame line (which keeps the earlier offer time),
    # so global order is not strict; within each event type time must never go backwards.
    back = 0
    for k in {e["ev"] for e in ev}:
        tk = [e["wall_ts"] for e in ev if e["ev"] == k and "wall_ts" in e]
        back += sum(1 for a, b in zip(tk, tk[1:]) if b + 1e-6 < a)
    add("PASS" if back == 0 else "FAIL", "clock: event times never go backwards (per event type)", f"{back} backwards step(s)" if back else "")

    # frames
    fr, dr = by("frame"), by("drop")
    n_acc = sum(1 for e in fr if e.get("accepted"))
    add("PASS" if len(fr) == m["frames"]["offered"] else "FAIL", "frames: offered count matches metrics.json", f"events {len(fr)} vs metrics {m['frames']['offered']}")
    late = max((e.get("late_s", 0) for e in fr), default=0)
    dues = [e["due_wall_ts"] for e in fr if "due_wall_ts" in e]
    period = (dues[-1] - dues[0]) / (len(dues) - 1) if len(dues) > 1 else 0.25
    # the harness itself calls a frame late only when it is a whole frame period behind (replay.py)
    st_late = "FAIL" if late > period else ("PASS" if late <= max_late else "WARN")
    add(st_late, "frames: none late (replay kept real-time pace)",
        f"worst lateness {late * 1000:.0f} ms; harness limit = one frame period = {period * 1000:.0f} ms; PASS needs <= {max_late * 1000:.0f} ms")
    add("PASS" if m["frames"].get("late_frames", 0) == 0 else "FAIL", "frames: metrics.json late_frames == 0", str(m["frames"].get("late_frames")))
    add("PASS" if len(dr) == m["frames"]["dropped"] else "WARN", "queue: drop events match dropped count", f"events {len(dr)} vs metrics {m['frames']['dropped']}")
    ql = max((e["length"] for e in by("queue")), default=0)
    add("PASS" if ql <= capacity else "FAIL", f"queue: length never above capacity {capacity}", f"max seen {ql}")

    # vlm
    st = {e["call_id"]: e["wall_ts"] for e in by("vlm_start")}
    en = {e["call_id"]: e for e in by("vlm_end")}
    add("PASS" if set(st) == set(en) else "FAIL", "vlm: every call has a start and an end", f"{len(st)} starts / {len(en)} ends")
    errs = [e["call_id"] for e in en.values() if e.get("error")]
    add("PASS" if not errs else "FAIL", "vlm: no call returned an error", f"errors in calls {errs}" if errs else "")
    iv = sorted((st[c], en[c]["wall_ts"]) for c in st if c in en)
    overlap = sum(1 for a, b in zip(iv, iv[1:]) if b[0] < a[1] - 1e-6)
    add("PASS" if overlap == 0 else "FAIL", "vlm: never two calls at once (server runs -np 1)", f"{overlap} overlap(s)" if overlap else "")
    add("PASS" if len(st) == m["vlm"]["calls"] else "FAIL", "vlm: call count matches metrics.json", f"events {len(st)} vs metrics {m['vlm']['calls']}")
    if iv:
        busy = sum(b - a for a, b in iv); span = max(e["wall_ts"] for e in ev) - t0
        add("PASS", "vlm: duty cycle from events (info)", f"{busy / span:.2f} (metrics.json says {m['vlm']['duty_cycle']:.2f})")

    # records
    rec = by("record")
    ids = [e["record_id"] for e in rec]
    add("PASS" if len(ids) == len(set(ids)) else "FAIL", "records: ids unique")
    bad = [e["record_id"] for e in rec if e["post_wall_ts"] < e["frame_wall_ts"]]
    add("PASS" if not bad else "FAIL", "records: posted after the frame they came from", f"bad ids {bad}" if bad else "")
    noparse = [e["record_id"] for e in rec if not e.get("parse_ok", True)]
    add("PASS" if not noparse else "WARN", "records: all outputs parsed", f"unparsed {noparse}" if noparse else "")
    add("PASS" if len(rec) == m["records"]["n_records"] else "FAIL", "records: count matches metrics.json", f"events {len(rec)} vs metrics {m['records']['n_records']}")
    if rec and m["time_to_post"].get("median_s") is not None:
        d = sorted(e["post_wall_ts"] - e["frame_wall_ts"] for e in rec)
        med = d[len(d) // 2] if len(d) % 2 else (d[len(d) // 2 - 1] + d[len(d) // 2]) / 2
        add("PASS", "records: median frame-to-post delay (info)", f"{med:.1f} s (scored time-to-post counts from the visit entry: {m['time_to_post']['median_s']:.1f} s)")

    # hardware logs (only if present)
    step = run.name; pw = run.parent / f"{step}_power.csv"
    if pw.exists():
        rows = list(csv.DictReader(open(pw))); tt = [float(r["t_mono"]) for r in rows]
        t1 = max(e["wall_ts"] for e in ev)
        add("PASS" if tt and tt[0] <= t0 and tt[-1] >= t1 - 1 else "FAIL", "hardware: power log covers the whole run", f"log {tt[0]-t0:+.0f}..{tt[-1]-t0:+.0f} s vs run 0..{t1-t0:.0f} s" if tt else "empty log")
        flags = sorted({r["throttled"] for r in rows if t0 <= float(r["t_mono"]) <= t1})
        add("PASS" if flags == ["0x0"] else "FAIL", "hardware: no throttling during the run", " ".join(flags))
    else:
        add("WARN", "hardware: no power log next to the run folder", str(pw.name))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+")
    ap.add_argument("--capacity", type=int, default=1); ap.add_argument("--max-late", type=float, default=0.05)
    a = ap.parse_args(); fails = 0
    for r in a.runs:
        run = Path(r)
        print(f"\n=== {run} ===")
        miss = [f for f in ("events.jsonl", "metrics.json") if not (run / f).exists()]
        if miss:
            print(f"  FAIL  {run} has no {' / '.join(miss)} (run folder not pushed yet, or wrong path)"); fails += 1; continue
        try:
            res = validate(run, a.capacity, a.max_late)
        except Exception as ex:
            print(f"  FAIL  could not read run: {ex!r}"); fails += 1; continue
        for s, n, msg in res:
            print(f"  {s:<4}  {n}" + (f"   [{msg}]" if msg else ""))
        k = sum(1 for s, _, _ in res if s == "FAIL"); w = sum(1 for s, _, _ in res if s == "WARN"); fails += k
        print(f"  -> {'VALID' if k == 0 else 'NOT VALID'}  ({k} fail, {w} warn)")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
