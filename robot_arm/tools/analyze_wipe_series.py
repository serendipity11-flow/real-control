"""Analyse a wipe series recording (omx.wipe_series): contact force, sponge stiffness, drag.

    C:\\Users\\zhangyi\\Projects\\bayesinf_local\\.venv\\Scripts\\python.exe tools\\analyze_wipe_series.py [series dir]

Without an argument: the newest finished series in data/ (one with runs.json and meta.json).
Writes <series dir>/analysis/: summary.csv, force.png, force_time.png, stiffness.png, frames.jpg.

Method (quasi-static, joints 2-4 in the arm's vertical plane):
  * gravity: in air the servo integrators make I_j = gravity load. Fit the physical planar
    model I_j(q) = sum_{k>=j} P_k cos a_k (a_k = elevation of link k, each link's mass centre
    on its axis, P_k shared across joints: 3 parameters) to all slow in-air samples. A richer
    model (sin terms, offsets) extrapolates badly: the in-air poses (park, above) cover only a
    small part of the joint range used while wiping. Validated on the in-air part of every
    descent (not used in the fit); the printed bias/rms is the force uncertainty (~1 N).
  * contact wrench at the sponge face (d below the gripper centre): kt * (I - I_g(q)) = J^T w,
    w = (F_r, F_z, M) solved per sample (3 joints, 3 unknowns). F_z > 0 = plate pushes up.
  * kt = 1.78 N m/A is the datasheet value, not calibrated: forces are good to maybe +-30 %,
    comparisons between runs are much better than that.
  * drag: base joint torque kt * I_1 = F_t * r (+ base gear friction, estimated from base
    motion in air and subtracted).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omx.kinematics import Kinematics  # noqa: E402  (numpy only)

KT = 1.78           # N m / A, datasheet
SPONGE_D = 0.026    # m, sponge face below the gripper centre (contact height of the first test)
J = ["joint1", "joint2", "joint3", "joint4"]


def link_angles(kin, q):
    a2 = kin.phi2 - q[:, 1]
    a3 = kin.phi3 - (q[:, 1] + q[:, 2])
    a4 = kin.phi4 - (q[:, 1] + q[:, 2] + q[:, 3])
    return np.stack([a2, a3, a4], 1)


def grav_features(kin, q):
    """(N, 3 joints, 3 params P2, P3, P4): I_j = sum_{k>=j} P_k cos a_k."""
    a = link_angles(kin, q)
    X = np.zeros((len(q), 3, 3))
    for j in range(3):                 # joint 2,3,4 -> index 0,1,2
        for k in range(j, 3):
            X[:, j, k] = np.cos(a[:, k])
    return X


def contact_point_rz(kin, q):
    p = kin.points_rz(q)["tip"].copy()
    p[:, 1] -= SPONGE_D
    return p


def jac_rz(kin, q, eps=1e-5):
    """d(contact r, z, phi)/d(q2, q3, q4): (N, 3, 3); phi = tool angle (moment axis)."""
    out = np.zeros((len(q), 3, 3))
    for i, j in enumerate((1, 2, 3)):
        dq = np.zeros(4)
        dq[j] = eps
        p1, p0 = contact_point_rz(kin, q + dq), contact_point_rz(kin, q - dq)
        out[:, 0, i] = (p1[:, 0] - p0[:, 0]) / (2 * eps)
        out[:, 1, i] = (p1[:, 1] - p0[:, 1]) / (2 * eps)
        out[:, 2, i] = -1.0            # tool elevation changes by -dq for every pitch joint
    return out


def contact_forces(d: Path, verbose: bool = True) -> SimpleNamespace:
    """Joint data of a series plus the contact force at the sponge (see module docstring)."""
    cfg = yaml.safe_load((ROOT / "config" / "omx.yaml").read_text())
    kin = Kinematics(cfg)
    df = pd.read_csv(d / "joints.csv")
    q = df[[f"{j}_q" for j in J]].to_numpy()
    qc = df[[f"{j}_q_cmd" for j in J]].to_numpy()
    cur = df[[f"{j}_current" for j in J]].to_numpy()
    dq = df[[f"{j}_dq" for j in J]].to_numpy()
    seg = df["seg"].astype(str).to_numpy()
    t = df["t"].to_numpy()
    pose, pose_c = kin.fk(q), kin.fk(qc)

    # ---------------------------------------------------------------- gravity fit
    air = np.array([s in ("park", "ready", "to_park", "lift") or s.endswith(("above", "approach", "wipe_up"))
                    for s in seg])
    slow = np.abs(dq[:, 1:]).max(1) < 0.1
    fit = air & slow & (pose[:, 2] > 0.035)
    X = grav_features(kin, q[fit]).reshape(-1, 3)
    y = cur[fit][:, 1:].reshape(-1)
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)
    I_g = grav_features(kin, q) @ theta                       # (N, 3)
    val = np.array([s.endswith("wipe_down") for s in seg]) & (pose[:, 2] > 0.032)
    e = cur[val][:, 1:] - I_g[val]
    if verbose:
        print(f"gravity fit on {fit.sum()} in-air samples; held-out descents: bias "
              f"{e.mean(0).round(3)} A, rms {np.sqrt((e ** 2).mean(0)).round(3)} A (joints 2-4)")

    # ---------------------------------------------------------------- contact wrench
    tau = KT * (cur[:, 1:] - I_g)                             # N m, contact part
    Jc = jac_rz(kin, q)
    w = np.linalg.solve(np.transpose(Jc, (0, 2, 1)), tau[:, :, None])[:, :, 0]
    # statics: kt*I + tau_gravity + J^T F_ext = 0 and kt*I_g = -tau_gravity  =>  F_ext = -w
    Fr, Fz = -w[:, 0], -w[:, 1]                               # F_z > 0: plate pushes up
    # base drag: friction of the base gearbox from base motion in air, then F_t = tau1 / r
    mv_air = air & (np.abs(dq[:, 0]) > 0.05)
    base_fric = np.median(np.abs(cur[mv_air, 0])) if mv_air.any() else 0.0
    r = np.hypot(pose[:, 0], pose[:, 1])
    return SimpleNamespace(kin=kin, df=df, q=q, qc=qc, cur=cur, dq=dq, seg=seg, t=t, pose=pose,
                           pose_c=pose_c, air=air, Fr=Fr, Fz=Fz, base_fric=base_fric, r=r)


def latest_series() -> Path:
    done = [p for p in sorted((ROOT / "data").glob("*_task_wipe_series"))
            if (p / "runs.json").exists() and (p / "meta.json").exists()]
    if not done:
        raise SystemExit("no finished wipe series (with runs.json and meta.json) in data/")
    return done[-1]


def main(run_dir: str | None = None) -> None:
    d = Path(run_dir) if run_dir else latest_series()
    if not ((d / "runs.json").exists() and (d / "meta.json").exists()):
        raise SystemExit(f"{d}: not a finished wipe series (needs runs.json and meta.json)")
    print(f"series: {d.name}")
    out = d / "analysis"
    out.mkdir(exist_ok=True)
    runs = json.loads((d / "runs.json").read_text())["runs"]
    meta = json.loads((d / "meta.json").read_text())
    c = contact_forces(d)
    kin, df, q, qc, cur, dq, seg, t = c.kin, c.df, c.q, c.qc, c.cur, c.dq, c.seg, c.t
    pose, pose_c, air, Fr, Fz, base_fric, r = c.pose, c.pose_c, c.air, c.Fr, c.Fz, c.base_fric, c.r

    rows = []
    for R in runs:
        if R.get("status") != "ok":
            continue
        lab = R["label"]
        m = seg == lab + "wipe"
        md = seg == lab + "wipe_down"
        ma = seg == lab + "above"
        vxy = np.gradient(pose[m][:, :2], t[m], axis=0)
        v = np.hypot(*vxy.T)
        moving = v > 0.5 * R["speed"]
        # horizontal contact force = radial part (arm plane, from joints 2-4) + tangential part
        # (base: kt*I1 + r*F_t = 0); drag = its component opposing the sponge velocity
        phi = q[m, 0]
        e_r = np.stack([np.cos(phi), np.sin(phi)], 1)
        e_t = np.stack([-np.sin(phi), np.cos(phi)], 1)
        Ft = -KT * cur[m, 0] / r[m]
        Fh = Fr[m][:, None] * e_r + Ft[:, None] * e_t
        drag = -(Fh * vxy).sum(1) / np.maximum(v, 1e-6)
        drag_r = np.abs(Fr[m])                    # diagnostics: radial / sideways magnitudes
        drag_t = np.abs(Ft)
        fz = Fz[m]
        rows.append(dict(
            run=R["n"], press=R["press"], z_cmd_cm=R["z"] * 100, speed_cms=R["speed"] * 100,
            z_meas_cm=np.median(pose[m, 2]) * 100,
            Fz_N=np.median(fz), Fz_p10=np.percentile(fz, 10), Fz_p90=np.percentile(fz, 90),
            Fz_above_N=np.median(Fz[ma]) if ma.any() else np.nan,
            drag_N=np.median(drag[moving]) if moving.any() else np.nan,
            drag_radial_N=np.median(drag_r[moving]) if moving.any() else np.nan,
            drag_sideways_N=np.median(drag_t[moving]) if moving.any() else np.nan,
            mu=np.median(drag[moving]) / max(np.median(fz), 0.1) if moving.any() else np.nan,
            v_meas_cms=np.median(v[moving]) * 100 if moving.any() else np.nan,
            duration_s=t[m][-1] - t[m][0],
            max_abs_I_A=np.abs(cur[m]).max(),
            track_err_mm=np.median(np.linalg.norm(pose[m, :3] - pose_c[m, :3], axis=1)) * 1e3))
        R["_mask"], R["_down"] = m, md
    S = pd.DataFrame(rows)
    S.round(3).to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(S.round(2).to_string(index=False))
    print(f"base gear friction in air: {base_fric:.3f} A")

    colors = {"light": "#4C9BE8", "medium": "#E8A33C", "firm": "#D6455B"}
    # ---------------------------------------------------------------- force per run
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for press, g in S.groupby("press", sort=False):
        ax[0].errorbar(g.speed_cms, g.Fz_N, yerr=[g.Fz_N - g.Fz_p10, g.Fz_p90 - g.Fz_N],
                       fmt="o-", capsize=3, c=colors.get(press), label=f"{press} (z {g.z_cmd_cm.iloc[0]:.1f} cm)")
        ax[1].plot(g.speed_cms, g.drag_N, "o-", c=colors.get(press), label=press)
    ax[0].set(xlabel="wiping speed [cm/s]", ylabel="normal force $F_z$ [N] (median, p10-p90)",
              title="Press force on the plate")
    ax[1].set(xlabel="wiping speed [cm/s]", ylabel="drag against the motion [N] (median while moving)",
              title="Drag on the sponge")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
        a.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out / "force.png", dpi=110)

    # ---------------------------------------------------------------- stiffness from wipe_down
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for R in runs:
        if "_down" not in R:
            continue
        md = R["_down"] | R["_mask"] & (np.cumsum(R["_mask"]) < 150)   # descent + first 1.5 s
        ax.plot(pose[md, 2] * 100, Fz[md], ".", ms=2, alpha=0.5, c=colors.get(R["press"]))
    for press, c in colors.items():
        ax.plot([], [], "o", c=c, label=press)
    ax.set(xlabel="measured gripper-centre height z [cm]", ylabel="$F_z$ [N]",
           title="Sponge compression: force vs height (descents)")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "stiffness.png", dpi=110)

    # ---------------------------------------------------------------- force over time per run
    fig, axs = plt.subplots(3, 3, figsize=(13, 8), sharey=True)
    for a, R in zip(axs.flat, [R for R in runs if "_mask" in R]):
        m = R["_mask"]
        a.plot(t[m] - t[m][0], Fz[m], lw=0.6, c=colors.get(R["press"]))
        a.set_title(f"run {R['n']}: {R['press']}, {R['speed'] * 100:.0f} cm/s", fontsize=9)
        a.grid(alpha=0.3)
    for a in axs[-1]:
        a.set_xlabel("time in wipe [s]")
    for a in axs[:, 0]:
        a.set_ylabel("$F_z$ [N]")
    fig.tight_layout()
    fig.savefig(out / "force_time.png", dpi=100)

    # ---------------------------------------------------------------- camera before / after
    ev = meta["events"]
    starts = {e["n"]: e["t"] for e in ev if e["event"] == "run_start"}
    ends = {e["n"]: e["t"] for e in ev if e["event"] == "run_end"}
    ts = pd.read_csv(d / "camera_timestamps.csv")
    tcol = [c for c in ts.columns if c.startswith("t")][-1]
    ft = ts[tcol].to_numpy()
    cap = cv2.VideoCapture(str(d / "camera.mp4"))

    def frame_at(tt):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(np.argmin(np.abs(ft - tt))))
        ok, f = cap.read()
        return cv2.resize(f, (480, 270)) if ok else np.zeros((270, 480, 3), np.uint8)

    tiles = []
    for n in sorted(starts):
        if n not in ends:
            continue
        parked = t[(seg == "park") & (t > ends[n])]               # arm back at park, before re-foaming
        b, a_ = frame_at(starts[n] - 0.5), frame_at(parked[0] + 0.3 if len(parked) else ends[n])
        R = next(R for R in runs if R["n"] == n)
        for im, txt in ((b, "before"), (a_, "after")):
            cv2.putText(im, f"run {n} {R['press']} {R['speed'] * 100:.0f}cm/s {txt}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(np.hstack([b, a_]))
    if tiles:
        cols = 2
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
        cv2.imwrite(str(out / "frames.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"-> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
