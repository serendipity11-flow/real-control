"""Export compact tables of all recordings in data/ for the dashboard (data/dashboard/*.json).

    C:\\Users\\zhangyi\\Projects\\bayesinf_local\\.venv\\Scripts\\python.exe tools\\export_dashboard_data.py

Each file is {"rows": [...], "meta": [...]}; meta carries this script's source so every number
can be traced. Files:
  recordings.json  one row per recording folder: kind, status, duration, loop timing, bus
                   errors, camera frames, peak current / temperature, min voltage, tracking error
  traces.json      joint angles [rad] and motor currents [A] of every recording, <= 800 time bins
  tuning.json      servo-gain comparison (omx.tune): tracking error per gain set and joint
  wipe_runs.json   one row per sponge-wiping run of every finished wipe series
  stiffness.json   press force vs gripper height during each descent (0.5 mm bins)
  force_time.json  press force over each wipe (1 s medians)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import analyze_wipe_series as A  # noqa: E402

DATA = ROOT / "data"
OUT = DATA / "dashboard"
SRC = Path(__file__).read_text(encoding="utf-8")
MOTORS = ["joint1", "joint2", "joint3", "joint4", "gripper"]
KIND = {"passive": "smoke test", "prbs": "identification", "calibrate-gripper": "calibration",
        "camcal": "calibration", "camcal_z10": "calibration", "camcal2": "calibration",
        "measure_gripper": "calibration", "tune": "servo tuning", "square": "accuracy test",
        "wipe_series": "sponge wiping"}


def write(name: str, rows: list[dict], inputs: str) -> None:
    clean = json.loads(pd.DataFrame(rows).to_json(orient="records", double_precision=6))
    meta = [{"label": "export_dashboard_data.py", "value": SRC, "type": "code", "lang": "python"},
            {"label": "Input", "value": inputs}]
    if name in ("wipe_runs.json", "stiffness.json", "force_time.json"):
        meta.insert(1, {"label": "analyze_wipe_series.py (contact force model)",
                        "value": (ROOT / "tools" / "analyze_wipe_series.py").read_text(encoding="utf-8"),
                        "type": "code", "lang": "python"})
    (OUT / name).write_text(json.dumps({"rows": clean, "meta": meta}), encoding="utf-8")
    print(f"{name}: {len(rows)} rows")


def recordings() -> list[dict]:
    rows = []
    for d in sorted(p for p in DATA.iterdir() if p.is_dir() and p.name[:8].isdigit()):
        stamp, rest = d.name[:15], d.name[16:]
        mode, _, tag = rest.partition("_")
        kind = KIND.get(tag if mode == "task" else mode, "other")
        tag = tag if mode == "task" else rest
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        status = meta.get("status", "interrupted (no meta.json)")
        df = pd.read_csv(d / "joints.csv")
        t = df["t"].to_numpy()
        dt = np.diff(t)
        row = dict(
            id=d.name, date=f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}", start=f"{stamp[9:11]}:{stamp[11:13]}",
            name=tag, kind=kind,
            status="ok" if status == "ok" else "error", status_detail=status,
            duration_s=float(t[-1] - t[0]) if len(t) > 1 else 0.0,
            samples=int(len(df)), rate_hz=float(1 / np.median(dt)) if len(dt) else None,
            late_pct=float(100 * meta["late_ticks"] / max(meta["samples"], 1)) if "late_ticks" in meta and meta.get("samples") else None,
            comm_errors=meta.get("comm_errors"),
            camera_frames=(meta.get("camera") or {}).get("frames"),
            max_current_A=float(np.nanmax(np.abs(df[[f"{m}_current" for m in MOTORS[:4]]].to_numpy()))),
            max_temp_C=float(np.nanmax(df[[f"{m}_temp" for m in MOTORS]].to_numpy())),
            min_voltage_V=float(np.nanmin(df[[f"{m}_voltage" for m in MOTORS]].to_numpy())),
            size_MB=sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6)
        qc = df[[f"joint{i}_q_cmd" for i in range(1, 5)]].to_numpy()
        ok = ~np.isnan(qc).any(1)
        if ok.sum() > 10:
            from omx.kinematics import Kinematics
            import yaml
            kin = Kinematics(yaml.safe_load((ROOT / "config" / "omx.yaml").read_text()))
            q = df[[f"joint{i}_q" for i in range(1, 5)]].to_numpy()[ok]
            e = np.linalg.norm(kin.fk(q)[:, :3] - kin.fk(qc[ok])[:, :3], axis=1)
            row["track_err_mm"] = float(np.median(e) * 1e3)
        else:
            row["track_err_mm"] = None                      # passive: no commands
        rows.append(row)
    return rows


def traces(max_points: int = 800) -> list[dict]:
    """Joint angles and motor currents of every recording, averaged into <= max_points time
    bins per recording (seg = the action at the start of each bin)."""
    rows = []
    for d in sorted(p for p in DATA.iterdir() if p.is_dir() and p.name[:8].isdigit()):
        df = pd.read_csv(d / "joints.csv")
        t = df["t"].to_numpy() - df["t"].iloc[0]
        dur = max(t[-1], 1e-6)
        b = np.minimum((t / dur * max_points).astype(int), max_points - 1)
        cols = {f"q{i}": f"joint{i}_q" for i in range(1, 5)}
        cols.update({f"i{i}": f"joint{i}_current" for i in range(1, 5)})
        cols.update(qg="gripper_q", ig="gripper_current")
        g = pd.DataFrame({k: df[v].to_numpy() for k, v in cols.items()}).assign(t_s=t, b=b)
        mean = g.groupby("b").mean()
        segs = df["seg"].astype(str).groupby(b).first() if "seg" in df else None
        for k, r in mean.iterrows():
            row = dict(rec=d.name, t_s=round(float(r.t_s), 2),
                       seg=str(segs.loc[k]) if segs is not None else "")
            row.update({c: round(float(r[c]), 4) for c in cols})
            rows.append(row)
    return rows


def tuning() -> list[dict]:
    rows = []
    for f in sorted(DATA.glob("*_task_tune/tuning_results*.json")):
        m = json.loads(f.read_text())
        for gs, res in m["results"].items():
            g = m["gain_sets"][gs]
            for j, r in res.items():
                gj = g.get(j, g) if isinstance(g.get(j), dict) else g
                rows.append(dict(test=f.parent.name, gain_set=gs, joint=j,
                                 P=gj.get("P"), I=gj.get("I"), D=gj.get("D"), FF1=gj.get("FF1"),
                                 err_rms_mrad=r["err_rms"] * 1e3, err_max_mrad=r["err_max"] * 1e3,
                                 bias_mrad=r["bias"] * 1e3, osc_rms_mrad=r["osc_rms"] * 1e3,
                                 stuck_frac=r["stuck"]))
    return rows


def wipe() -> tuple[list, list, list]:
    runs_out, stiff, ftime = [], [], []
    series = [d for d in sorted(DATA.glob("*_task_wipe_series"))
              if (d / "runs.json").exists() and (d / "meta.json").exists()]
    for k, d in enumerate(series, 1):
        info = json.loads((d / "runs.json").read_text())
        pattern = info["series"]["pattern"]
        sname = f"S{k} {pattern}"
        A.main(str(d))                                       # refresh analysis/summary.csv
        summ = pd.read_csv(d / "analysis" / "summary.csv")
        c = A.contact_forces(d, verbose=False)
        for order, (_, r) in enumerate(summ.iterrows(), 1):
            runs_out.append(dict(key=f"{sname} r{int(r.run)}", series=sname, pattern=pattern,
                                 order=order, run=int(r.run), press=r.press, z_cmd_cm=r.z_cmd_cm,
                                 speed_cms=r.speed_cms, Fz_N=r.Fz_N, Fz_p10_N=r.Fz_p10, Fz_p90_N=r.Fz_p90,
                                 drag_N=r.drag_N, mu=r.mu, v_meas_cms=r.v_meas_cms,
                                 duration_s=r.duration_s, max_current_A=r.max_abs_I_A,
                                 track_err_mm=r.track_err_mm))
            lab = f"r{int(r.run):02d}_"
            md = c.seg == lab + "wipe_down"
            mw = c.seg == lab + "wipe"
            # descent + first 1.5 s of wiping, binned by measured height
            sel = md | (mw & (np.cumsum(mw) <= 150))
            z = c.pose[sel, 2] * 100
            bins = np.round(z * 20) / 20                     # 0.5 mm
            for zb, fz in pd.Series(c.Fz[sel]).groupby(bins):
                if zb <= 4.0:
                    stiff.append(dict(series=sname, run=int(r.run), press=r.press, z_cm=float(zb),
                                      Fz_N=float(fz.median())))
            tt = c.t[mw] - c.t[mw][0]
            for sec, fz in pd.Series(c.Fz[mw]).groupby(np.floor(tt)):
                ftime.append(dict(series=sname, run=int(r.run), press=r.press, speed_cms=r.speed_cms,
                                  t_s=float(sec), Fz_N=float(fz.median())))
    return runs_out, stiff, ftime


def main() -> None:
    OUT.mkdir(exist_ok=True)
    write("recordings.json", recordings(), "data/*/meta.json and data/*/joints.csv (all recordings)")
    write("traces.json", traces(), "data/*/joints.csv (all recordings, time-binned)")
    write("tuning.json", tuning(), "data/*_task_tune/tuning_results*.json")
    r, s, f = wipe()
    inp = "data/*_task_wipe_series/{runs.json, joints.csv} via tools/analyze_wipe_series.py"
    write("wipe_runs.json", r, inp)
    write("stiffness.json", s, inp)
    write("force_time.json", f, inp)


if __name__ == "__main__":
    main()
