#!/usr/bin/env python3
"""Fill the numeric cells of a lineage workbook from run folders (no retyping).

  python3 tools/m3/fill_lineage.py --xlsx results/m2/A2_M2_lineage.xlsx \
      --runs results/m2/pi_runs --map L1=L1 L2=L2 L3=L3 L4=L4 --out results/m2/A2_M2_lineage_filled.xlsx

For every STEP=FOLDER pair it reads FOLDER/lineage_row.json (written by tools/m2/step_summary.py) and
writes the numbers into the row whose 'Step' cell equals STEP. Text columns (change, motivation, kept/discarded,
reason, notes) and the formula columns are never touched. A step with no run folder is reported, not guessed.
--check only prints what would change.
"""
import argparse, json, re, sys
from pathlib import Path
import openpyxl

# workbook column header -> lineage_row.json key (+ how to parse)
COLS = {
    "Visits caught (of 12)": ("Visits caught", "first_int"),
    "Duplicates / h": ("Duplicates / h", "float"),
    "False records / h": ("False records / h", "float"),
    "Time-to-post (s)": ("Time-to-post median (s)", "float"),
    "Attribute accuracy": ("Attribute accuracy", "float"),
    "Hallucination rate": ("Hallucination rate", "float"),
    "VLM duty cycle": ("VLM duty cycle", "float"),
    "Dropped frames": ("Dropped frames", "first_int"),
    "Max queue length": ("Max queue length", "float"),
    "Service time per record (s)": ("Service time per call, median (s)", "float"),
    "Peak memory (GB)": ("Peak llama-server RSS (GB)", "float"),
    "Mean power over run (W)": ("Mean power over run (W)", "float"),
    "Energy per VLM call (kJ)": ("Energy per VLM call (kJ, median)", "float"),
    "Run time (min)": ("Run time (min)", "float"),
    "Stream length (s)": ("Stream length (s)", "float"),
}


def parse(v, how):
    if v in (None, "—", ""):
        return None
    if how == "first_int":
        m = re.match(r"\s*(\d+)", str(v)); return int(m.group(1)) if m else None
    try:
        return float(v)
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True); ap.add_argument("--runs", required=True)
    ap.add_argument("--map", nargs="+", required=True, help="STEP=FOLDER ...")
    ap.add_argument("--sheet", default="Lineage"); ap.add_argument("--out"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    wb = openpyxl.load_workbook(a.xlsx); ws = wb[a.sheet]
    hdr_row = next(r for r in range(1, 15) if ws.cell(r, 1).value == "Step")
    col = {str(ws.cell(hdr_row, c).value).strip(): c for c in range(1, ws.max_column + 1) if ws.cell(hdr_row, c).value}
    rows = {str(ws.cell(r, 1).value).strip(): r for r in range(hdr_row + 1, ws.max_row + 1) if ws.cell(r, 1).value}
    missing_cols = [h for h in COLS if h not in col]
    if missing_cols:
        sys.exit(f"workbook lacks columns: {missing_cols}")
    n_changed = 0
    for pair in a.map:
        step, folder = pair.split("=", 1)
        if step not in rows:
            print(f"[skip] step '{step}' not in sheet"); continue
        f = Path(a.runs) / folder / "lineage_row.json"
        if not f.exists():
            print(f"[skip] {step}: no {f}  (run tools/m2/step_summary.py first)"); continue
        j = json.loads(f.read_text()); r = rows[step]
        if str(j.get("Throttled flags", "0x0")).strip() != "0x0":
            print(f"[WARN] {step}: throttled flags {j['Throttled flags']} -> run not valid, still filled")
        for h, (key, how) in COLS.items():
            new = parse(j.get(key), how); cell = ws.cell(r, col[h])
            if new is None or isinstance(cell.value, str) and cell.value.startswith("="):
                continue
            if cell.value != new:
                print(f"  {step:<9} {h:<30} {cell.value!s:>8} -> {new}"); n_changed += 1
                if not a.check: cell.value = new
    print(f"{n_changed} cell(s) {'would change' if a.check else 'changed'}")
    if not a.check:
        out = a.out or a.xlsx; wb.save(out); print("saved", out)


if __name__ == "__main__":
    main()
