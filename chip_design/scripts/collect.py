"""Collect ORFS sweep results into one CSV (stdlib only; runs in the container or locally).

    python3 collect.py <runs_dir> <out_csv>

For each run directory it reads status.json and every JSON metrics file ORFS wrote
under work/logs and work/reports, flattens them, and keeps:
  * a fixed set of headline columns (area, timing, power, DRC, per-stage time), and
  * all numeric metrics in <out_csv minus .csv>_all.json for later digging.
"""
import csv
import glob
import json
import os
import re
import sys

# Headline columns -> candidate metric keys in ORFS JSON, first match wins.
HEADLINE = {
    "wns_ns": ["finish__timing__setup__ws", "detailedroute__timing__setup__ws", "cts__timing__setup__ws"],
    "tns_ns": ["finish__timing__setup__tns", "detailedroute__timing__setup__tns"],
    "hold_wns_ns": ["finish__timing__hold__ws"],
    "instance_area_um2": ["finish__design__instance__area"],
    "stdcell_area_um2": ["finish__design__instance__area__stdcell"],
    "core_area_um2": ["finish__design__core__area"],
    "die_area_um2": ["finish__design__die__area"],
    "final_util": ["finish__design__instance__utilization"],
    "instance_count": ["finish__design__instance__count", "finish__design__instance__count__stdcell"],
    "power_total_w": ["finish__power__total"],
    "power_internal_w": ["finish__power__internal__total"],
    "power_switching_w": ["finish__power__switching__total"],
    "power_leakage_w": ["finish__power__leakage__total"],
    "route_drc_errors": ["detailedroute__route__drc_errors"],
    "wirelength_um": ["detailedroute__route__wirelength", "globalroute__route__wirelength"],
    "synth_cell_area_um2": ["synth__design__instance__area__stdcell"],
}


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}{k}" if not prefix else f"{prefix}__{k}"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = obj
    elif isinstance(obj, str):
        try:
            out[prefix] = float(obj)
        except ValueError:
            pass
    return out


def metrics_of(run_dir):
    m = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "work", "logs", "**", "*.json"), recursive=True)
                       + glob.glob(os.path.join(run_dir, "work", "reports", "**", "*.json"), recursive=True)):
        try:
            data = json.load(open(path))
        except (OSError, ValueError):
            continue
        for k, v in flatten(data).items():
            m.setdefault(k, v)
    return m


def stage_seconds(run_dir):
    """Elapsed seconds per flow step from 'Elapsed time: H:MM:SS' / '[0-9.]+s' log lines."""
    t = {}
    for log in glob.glob(os.path.join(run_dir, "work", "logs", "**", "*.log"), recursive=True):
        step = os.path.basename(log)[:-4]
        txt = open(log, errors="replace").read()
        hit = re.findall(r"Elapsed time:\s*(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", txt)
        if hit:
            h, mi, s = hit[-1]
            t[step] = int(h or 0) * 3600 + int(mi) * 60 + float(s)
    return t


def main(runs_dir, out_csv):
    rows, everything = [], {}
    for status_path in sorted(glob.glob(os.path.join(runs_dir, "*", "status.json"))):
        run_dir = os.path.dirname(status_path)
        st = json.load(open(status_path))
        m = metrics_of(run_dir)
        row = dict(st)
        for col, keys in HEADLINE.items():
            row[col] = next((m[k] for k in keys if k in m), "")
        stages = stage_seconds(run_dir)
        row["stage_s_synth"] = sum(v for k, v in stages.items() if k.startswith("1_"))
        row["stage_s_floorplan"] = sum(v for k, v in stages.items() if k.startswith("2_"))
        row["stage_s_place"] = sum(v for k, v in stages.items() if k.startswith("3_"))
        row["stage_s_cts"] = sum(v for k, v in stages.items() if k.startswith("4_"))
        row["stage_s_route"] = sum(v for k, v in stages.items() if k.startswith("5_"))
        row["stage_s_finish"] = sum(v for k, v in stages.items() if k.startswith("6_"))
        fill = m.get("finish__design__instance__area__class__fill_cell", 0.0)
        row["cell_area_no_fill_um2"] = row["instance_area_um2"] - fill if row["instance_area_um2"] != "" else ""
        gds = glob.glob(os.path.join(run_dir, "work", "results", "**", "6_final.gds"), recursive=True)
        row["completed"] = int(st["exit_code"] == 0 and bool(gds))
        rows.append(row)
        everything[st["name"]] = {"status": st, "stages_s": stages, "metrics": m}
    if not rows:
        sys.exit(f"no runs under {runs_dir}")
    cols = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    json.dump(everything, open(out_csv[:-4] + "_all.json", "w"), indent=1, sort_keys=True)
    missing = [c for c in HEADLINE if all(r[c] == "" for r in rows)]
    print(f"{len(rows)} runs, {sum(r['completed'] for r in rows)} completed -> {out_csv}")
    if missing:
        print("WARNING: no value found for:", ", ".join(missing))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
