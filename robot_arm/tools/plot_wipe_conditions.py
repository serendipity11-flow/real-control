"""Wipe series: how press level (and the surface, which changed with it) affects contact and the servo model.

    C:\\Users\\zhangyi\\Projects\\bayesinf_local\\.venv\\Scripts\\python.exe tools\\plot_wipe_conditions.py

Both wipe-series sessions (2026-11-25). In each session the press depth (light 2.5 / medium 2.2 / firm 1.9 cm) and
the surface changed together, so "press level" below means depth and surface at once; their effects are not
separable in this data. Session 1 (221109, zigzag path) is the state-estimation training set; session 2 (224604,
"m" path) holds the validation and test runs.

Writes figures/wipe_conditions/:
  conditions.png    contact normal force F_z and drag per run (analyze_wipe_series.py estimate, wipe segment)
  model_effect.png  per joint: tracking error q - q_cmd, one-step residual of the servo model of the
                    state-estimation benchmark (fitted on session 1, all conditions), and the model's lag gain a
                    and command gain b fitted separately per run
  summary.csv       the per-run numbers behind both figures
All model quantities use the wipe segment of each run, resampled to the benchmark's 50 Hz grid.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from analyze_wipe_series import KT, contact_forces  # noqa: E402

SESSIONS = {"Session 1 (train)": "20261125_221109_task_wipe_series",
            "Session 2 (val/test)": "20261125_224604_task_wipe_series"}
PRESS = ["light", "medium", "firm"]
COLOR = {"light": "#84b9f3", "medium": "#257de0", "firm": "#0f4a96"}   # one blue ramp, ordinal (validated)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DT = 0.02
OUT = ROOT / "figures" / "wipe_conditions"


def resample(t, q, u):
    grid = np.arange(t[0], t[-1] + 1e-9, DT)
    qg = np.stack([np.interp(grid, t, q[:, i]) for i in range(q.shape[1])], 1)
    ug = u[np.searchsorted(t, grid + 1e-9, side="right") - 1]
    return qg, ug


def features(q, u):
    """Rows k: (q[k+1] - q[k], u[k] - q[k], u[k] - u[k-1]) per joint; u[-1] = u[0]."""
    up = np.concatenate((u[:1], u[:-1]))
    return q[1:] - q[:-1], (u - q)[:-1], (u - up)[:-1]


def session_rows(name, folder):
    d = ROOT / "data" / folder
    runs = json.loads((d / "runs.json").read_text())["runs"]
    c = contact_forces(d, verbose=False)
    rows, samples = [], []
    for R in runs:
        lab = R["label"]
        m = c.seg == lab + "wipe"
        t, pose = c.t[m], c.pose[m]
        vxy = np.gradient(pose[:, :2], t, axis=0)
        v = np.hypot(*vxy.T)
        moving = v > 0.5 * R["speed"]
        phi = c.q[m, 0]
        e_r = np.stack([np.cos(phi), np.sin(phi)], 1)
        e_t = np.stack([-np.sin(phi), np.cos(phi)], 1)
        Ft = -KT * (c.cur[m, 0] - np.sign(c.dq[m, 0]) * c.base_fric) / c.r[m]
        Fh = c.Fr[m][:, None] * e_r + Ft[:, None] * e_t
        drag = (-(Fh * vxy).sum(1) / np.maximum(v, 1e-6))[moving]
        q, u = resample(t, c.q[m], c.qc[m])
        dq, e, du = features(q, u)
        rows.append(dict(session=name, run=R["n"], press=R["press"], speed_cms=round(R["speed"] * 100),
                         Fz_N=np.median(c.Fz[m]), drag_N=np.median(drag), seconds=t[-1] - t[0]))
        samples.append(dict(session=name, run=R["n"], press=R["press"], speed_cms=round(R["speed"] * 100),
                            Fz=c.Fz[m], drag=drag, track=(c.q[m] - c.qc[m]), dq=dq, e=e, du=du))
    return rows, samples


def global_model(train_samples):
    """The benchmark's servo model: per-joint least squares over all session-1 transitions (wipe segments here)."""
    dq = np.concatenate([s["dq"] for s in train_samples]); e = np.concatenate([s["e"] for s in train_samples])
    du = np.concatenate([s["du"] for s in train_samples])
    coef = []
    for j in range(4):
        A = np.stack((e[:, j], du[:, j], np.ones(len(e))), 1)
        coef.append(np.linalg.lstsq(A, dq[:, j], rcond=None)[0])
    return np.asarray(coef)


def per_run_fit(s):
    out = []
    for j in range(4):
        A = np.stack((s["e"][:, j], s["du"][:, j], np.ones(len(s["e"]))), 1)
        out.append(np.linalg.lstsq(A, s["dq"][:, j], rcond=None)[0])
    return np.asarray(out)


def style(ax, ylabel=None, title=None):
    ax.set_facecolor("white")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8)
    if ylabel: ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    if title: ax.set_title(title, color=INK, fontsize=10, loc="left")


def violin(ax, data, positions, colors, width=0.7):
    parts = ax.violinplot(data, positions=positions, widths=width, showextrema=False)
    for body, col in zip(parts["bodies"], colors):
        body.set_facecolor(col); body.set_edgecolor("white"); body.set_linewidth(1.5); body.set_alpha(1)
    for p, x in zip(positions, data):
        ax.plot([p - width * 0.18, p + width * 0.18], [np.median(x)] * 2, color="white", lw=2, solid_capstyle="round")


def legend_press(fig):
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[p]) for p in PRESS]
    labels = ["light (2.5 cm)", "medium (2.2 cm)", "firm (1.9 cm)"]
    fig.legend(handles, labels, title="Press level and its surface", loc="upper left", bbox_to_anchor=(0.005, 0.965),
               ncol=3, frameon=False, fontsize=8, title_fontsize=8, alignment="left")


def conditions_figure(samples):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharey="row")
    for col, name in enumerate(SESSIONS):
        for row, (key, label) in enumerate((("Fz", "Normal force $F_z$ [N]"), ("drag", "Drag against motion [N]"))):
            ax = axes[row, col]
            data, pos, cols = [], [], []
            for s in samples:
                if s["session"] != name:
                    continue
                x = {2: 0, 4: 1, 6: 2}[s["speed_cms"]] + (PRESS.index(s["press"]) - 1) * 0.26
                lo, hi = np.percentile(s[key], [1, 99])
                data.append(np.clip(s[key], lo, hi)); pos.append(x); cols.append(COLOR[s["press"]])
            violin(ax, data, pos, cols, width=0.24)
            ax.set_xticks([0, 1, 2], ["2 cm/s", "4 cm/s", "6 cm/s"])
            style(ax, label if col == 0 else None, name if row == 0 else None)
    axes[1, 0].set_xlabel("Wiping speed", color=INK2, fontsize=9); axes[1, 1].set_xlabel("Wiping speed", color=INK2, fontsize=9)
    legend_press(fig)
    fig.suptitle("Contact during wiping, per run (wipe segment; violins clipped to the 1st-99th percentile, white bar = median)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.text(0.01, 0.005, "Force from joint currents via the Jacobian (tools/analyze_wipe_series.py); kt is the datasheet value,\n"
             "so absolute forces are good to about +-30 %. Press depth and surface changed together.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.905))
    fig.savefig(OUT / "conditions.png", dpi=170); plt.close(fig)


def model_figure(samples, coef):
    joints = ["Joint 1 (base)", "Joint 2 (shoulder)", "Joint 3 (elbow)", "Joint 4 (wrist)"]
    fig, axes = plt.subplots(4, 4, figsize=(13, 11), sharex=True)
    names = list(SESSIONS)
    order = [(n, p) for n in names for p in PRESS]            # x positions 0-2 session 1, 3.5-5.5 session 2
    xpos = {key: i + (0.5 if key[0] == names[1] else 0) for i, key in enumerate(order)}
    for j in range(4):
        track = {k: [] for k in order}; resid = {k: [] for k in order}
        for s in samples:
            k = (s["session"], s["press"])
            track[k].append(s["track"][:, j] * 1e3)
            pred = coef[j, 0] * s["e"][:, j] + coef[j, 1] * s["du"][:, j] + coef[j, 2]
            resid[k].append((s["dq"][:, j] - pred) * 1e3)
            a, b, _ = per_run_fit(s)[j]
            jitter = {2: -0.18, 4: 0, 6: 0.18}[s["speed_cms"]]
            for row, val in ((2, a), (3, b)):
                axes[row, j].scatter(xpos[k] + jitter, val, s=34, color=COLOR[s["press"]], edgecolor="white", lw=1.2, zorder=3)
        for row, dct in ((0, track), (1, resid)):
            data = []
            for k in order:
                x = np.concatenate(dct[k]); lo, hi = np.percentile(x, [1, 99]); data.append(np.clip(x, lo, hi))
            violin(axes[row, j], data, [xpos[k] for k in order], [COLOR[p] for _, p in order])
        axes[2, j].axhline(coef[j, 0], color=INK2, lw=1, ls="--", zorder=1)
        axes[3, j].axhline(coef[j, 1], color=INK2, lw=1, ls="--", zorder=1)
        style(axes[0, j], "Tracking error $q-q_{cmd}$ [mrad]" if j == 0 else None, joints[j])
        style(axes[1, j], "One-step residual of\nthe servo model [mrad]" if j == 0 else None)
        style(axes[2, j], "Lag gain $a$ fitted per run" if j == 0 else None)
        style(axes[3, j], "Command gain $b$ fitted per run" if j == 0 else None)
        for row in range(4):
            axes[row, j].axvline(2.75, color="#bdbdbd", lw=0.8)
        axes[3, j].set_xticks([xpos[k] for k in order], ["light", "medium", "firm"] * 2, fontsize=8)
        axes[3, j].text(1, -0.2, "Session 1 (train)", transform=axes[3, j].get_xaxis_transform(), ha="center", fontsize=8, color=INK2)
        axes[3, j].text(4.5, -0.2, "Session 2 (val/test)", transform=axes[3, j].get_xaxis_transform(), ha="center", fontsize=8, color=INK2)
    legend_press(fig)
    fig.suptitle("Servo dynamics by press level and surface (wipe segments at 50 Hz; violins clipped to the 1st-99th percentile)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.005, "Model of the state-estimation benchmark: q[k+1] = q[k] + a (u[k] - q[k]) + b (u[k] - u[k-1]) + c, u = q_cmd.\n"
             "Dashed: one fit over all session-1 wiping (all press levels). Dots: refitted per run, one per speed (2 / 4 / 6 cm/s, left to right).",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.91))
    fig.savefig(OUT / "model_effect.png", dpi=150); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, samples = [], []
    for name, folder in SESSIONS.items():
        r, s = session_rows(name, folder); rows += r; samples += s
    coef = global_model([s for s in samples if s["session"] == list(SESSIONS)[0]])
    for row, s in zip(rows, samples):
        fit = per_run_fit(s)
        for j in range(4):
            pred = coef[j, 0] * s["e"][:, j] + coef[j, 1] * s["du"][:, j] + coef[j, 2]
            row[f"j{j + 1}_track_rms_mrad"] = np.sqrt(np.mean(s["track"][:, j] ** 2)) * 1e3
            row[f"j{j + 1}_resid_rms_mrad"] = np.sqrt(np.mean((s["dq"][:, j] - pred) ** 2)) * 1e3
            row[f"j{j + 1}_a"], row[f"j{j + 1}_b"] = fit[j, 0], fit[j, 1]
    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUT / "summary.csv", index=False)
    print("global model (a, b, c) per joint:\n", np.round(coef, 4))
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print(table.round(3).to_string(index=False))
    conditions_figure(samples)
    model_figure(samples, coef)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
