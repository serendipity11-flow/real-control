"""State-estimation results on the wipe series: trajectories, error by press level, and each filter's noise model.

    C:\\Users\\zhangyi\\Projects\\bayesinf_local\\.venv\\Scripts\\python.exe tools\\plot_state_estimation.py [first|uprev]

Inputs, in figures/state_estimation/data/ (pulled from the server, NormFlowSDE results/analyses/robotarm_pf_20261209/):
  test.npz, cache.json         the test split of the benchmark cache (states, measurements, run and start of each window)
  <run>/trajectories.npz       per filter: posterior mean and 5-95 % band (seed 0), per-window RMSE / coverage (3 seeds)
  <run>/noise.npz              learned measurement densities and one-step predictive samples on test states
<run> = first (learned PFs see u[k]) or uprev (learned PFs see [u[k], u[k-1]], like the servo model). The model-based
filters are the same in both.

Writes figures/state_estimation/<run>/:
  trajectories.png          one test window per press level: tip path coloured by contact force, and per joint the
                            estimation error of three filters with their 90 % bands against the raw measurement error
  error_by_condition.png    RMSE and 90 % coverage of all eight filters per test run (press level x speed)
  noise_models.png          measurement model (learned flow vs true mixture vs Gaussian) and process noise (predictive
                            std vs the actual one-step error) of every filter
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from analyze_wipe_series import contact_forces  # noqa: E402

RUN = sys.argv[1] if len(sys.argv) > 1 else "uprev"
DATA = ROOT / "figures" / "state_estimation" / "data"
OUT = ROOT / "figures" / "state_estimation" / RUN
SESSION2 = ROOT / "data" / "20261125_224604_task_wipe_series"
DT = 0.02
JOINTS = ["Joint 1 (base)", "Joint 2 (shoulder)", "Joint 3 (elbow)", "Joint 4 (wrist)"]
PRESS = ["light", "medium", "firm"]
PRESS_COLOR = {"light": "#84b9f3", "medium": "#257de0", "firm": "#0f4a96"}
INK, INK2, GRID, MEAS = "#191919", "#666666", "#e6e6e6", "#c9c9c9"
CTRL = "u[k], u[k-1]" if RUN == "uprev" else "u[k]"
# Fixed categorical order (validated: dataviz validate_palette.js, light mode)
GROUPS = ["Model based (identified servo model)", "Learned particle filters", "Learned direct estimators"]
FILTERS = [  # key, label, colour (entity colours, fixed across figures), group
    ("mb_pf", "PF, exact mixture", "#257de0", 0),
    ("mb_pf_gauss", "PF, Gaussian", INK2, 0),
    ("mb_kf", "KF", INK2, 0),
    ("mb_openloop", "No measurements", INK2, 0),
    ("flowsde", "FlowSDE-PF", "#f47230", 1),
    ("normflowsde_pf_fix", "NormFlowSDE-PF, fixed", "#ee7fac", 1),
    ("normflowsde_pf", "NormFlowSDE-PF, original", "#9c9c9c", 1),
    ("nsf", "NSF-PF", "#00b894", 1),
    ("nf_dpf", "NF-DPF", "#f2a600", 1),
    ("normflowsde", "NormFlowSDE", "#6a4ce2", 2),
    ("latent_nsf", "Latent NSF", INK2, 2),
    ("latent_sde", "Latent SDE", INK2, 2),
    ("sigker_sde", "SigKer SDE", INK2, 2),
]
LABEL = {k: l for k, l, _, _ in FILTERS}
COLOR = {k: c for k, _, c, _ in FILTERS}
# Trajectory figure: the best of each family (order validated with validate_palette.js: blue, orange, violet, pink)
SHOWN = ["mb_pf", "flowsde", "normflowsde", "normflowsde_pf_fix"]


def style(ax, ylabel=None, title=None, grid="y"):
    ax.set_facecolor("white")
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc="left")


def load():
    test = np.load(DATA / "test.npz")
    meta = json.loads((DATA / "cache.json").read_text())["metadata"]
    traj = np.load(DATA / RUN / "trajectories.npz")
    runs = {r["n"]: r for r in json.loads((SESSION2 / "runs.json").read_text())["runs"]}
    return test, meta, traj, runs


def window_context(test, runs):
    """Per test window: run, press, speed, and on the window's 50 Hz grid the tip position, F_z and wipe flag."""
    c = contact_forces(SESSION2, verbose=False)
    fz = pd.Series(c.Fz).rolling(15, center=True, min_periods=1).median().to_numpy()
    out = []
    for ep, start in zip(test["episode_index"], test["start_frame"]):
        n = int(ep) % 100
        lab = runs[n]["label"]
        m = np.char.startswith(c.seg.astype(str), lab)
        t = c.t[m]
        times = t[0] + DT * (start + np.arange(test["observations"].shape[1]))   # truth[k] = grid sample start + k
        idx = np.clip(np.searchsorted(t, times), 0, len(t) - 1)
        out.append(dict(run=n, press=runs[n]["press"], speed=round(runs[n]["speed"] * 100),
                        x=np.interp(times, t, c.pose[m, 0]) * 100, y=np.interp(times, t, c.pose[m, 1]) * 100,
                        fz=np.interp(times, t, fz[m]), wipe=(c.seg[m][idx] == lab + "wipe")))
    return out


def pick_windows(ctx):
    chosen = {}
    for p in PRESS:
        cand = [(i, w["wipe"].mean()) for i, w in enumerate(ctx) if w["press"] == p]
        chosen[p] = max(cand, key=lambda iw: (iw[1], -iw[0]))[0]
    return chosen


def trajectories_figure(test, meta, traj, ctx):
    std = np.asarray(meta["state_std"]) * 1e3                        # normalized -> mrad
    chosen = pick_windows(ctx)
    shown = [k for k in SHOWN if f"{k}__mean" in traj]
    truth, obs = test["states"][:, 1:], test["observations"]
    fig = plt.figure(figsize=(13.5, 13))
    gs = fig.add_gridspec(6, 3, height_ratios=[0.9, 0.7, 1, 1, 1, 1], hspace=0.45, wspace=0.16)
    fz_all = np.concatenate([ctx[i]["fz"] for i in chosen.values()])
    vmax = np.percentile(fz_all, 99)
    cmap = LinearSegmentedColormap.from_list("ramp", ["#cce3fd", "#84b9f3", "#257de0", "#0f4a96", "#0e3d7e"])
    tt = DT * np.arange(obs.shape[1])
    for col, p in enumerate(PRESS):
        w = chosen[p]; c = ctx[w]
        ax = fig.add_subplot(gs[0, col])
        sc = ax.scatter(c["x"], c["y"], c=c["fz"], cmap=cmap, vmin=0, vmax=vmax, s=7, lw=0)
        ax.set_aspect("equal", adjustable="datalim")
        style(ax, "y (left) [cm]" if col == 0 else None,
              f"{p.capitalize()} press, run r{c['run']:02d} ({c['speed']} cm/s), window at {test['start_frame'][w] * DT:.0f} s",
              grid="both")
        ax.set_xlabel("x (forward) [cm]", color=INK2, fontsize=8)
        ax = fig.add_subplot(gs[1, col])
        ax.plot(tt, c["fz"], color=INK, lw=1.2)
        ax.fill_between(tt, 0, 1, where=c["wipe"], transform=ax.get_xaxis_transform(), color="#f0f0f0", lw=0)
        ax.set_ylim(-0.5, vmax * 1.1)
        style(ax, "$F_z$ [N]" if col == 0 else None)
        for j in range(4):
            ax = fig.add_subplot(gs[2 + j, col])
            ax.plot(tt, (obs[w, :, j] - truth[w, :, j]) * std[j], ".", ms=2.2, color=MEAS, zorder=1,
                    label="measurement error $y-x$")
            lim = 0
            for key in shown:
                e = (traj[f"{key}__mean"][w, :, j] - truth[w, :, j]) * std[j]
                lo = (traj[f"{key}__lo"][w, :, j] - truth[w, :, j]) * std[j]
                hi = (traj[f"{key}__hi"][w, :, j] - truth[w, :, j]) * std[j]
                ax.fill_between(tt, lo, hi, color=COLOR[key], alpha=0.16, lw=0, zorder=2)
                ax.plot(tt, e, color=COLOR[key], lw=1.4, zorder=3, label=LABEL[key])
                lim = max(lim, np.abs(lo).max(), np.abs(hi).max())
            ax.axhline(0, color=INK2, lw=0.7, zorder=2)
            ax.set_ylim(-1.1 * lim, 1.1 * lim)
            style(ax, f"{JOINTS[j]}\nestimate - truth [mrad]" if col == 0 else None)
            if j == 3:
                ax.set_xlabel("time in window [s]", color=INK2, fontsize=8)
    cax = fig.add_axes([0.92, 0.80, 0.008, 0.12])
    cb = fig.colorbar(sc, cax=cax); cb.set_label("$F_z$ [N]", color=INK2, fontsize=8); cb.ax.tick_params(labelsize=7, colors=INK2)
    handles, labels = fig.axes[2].get_legend_handles_labels()
    order = [labels.index(LABEL[k]) for k in shown] + [labels.index("measurement error $y-x$")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left", bbox_to_anchor=(0.01, 0.975),
               ncol=5, frameon=False, fontsize=8.5, markerscale=3)
    fig.suptitle(f"Filtering on held-out test windows, one per press level (learned methods get {CTRL}; lines = posterior "
                 "mean, bands = 5-95 %)", x=0.01, y=0.995, ha="left", fontsize=11, color=INK)
    fig.text(0.01, 0.004, "Top: tip path in the plate plane, coloured by the estimated contact force; grey shading in the "
             "force row marks the wipe segment. Error axes are scaled to the filters' bands, so measurement errors "
             "beyond them are cut.", fontsize=7.5, color=INK2)
    fig.subplots_adjust(left=0.07, right=0.9, top=0.94, bottom=0.055)
    fig.savefig(OUT / "trajectories.png", dpi=150); plt.close(fig)


def error_by_condition(test, traj, runs):
    ep = test["episode_index"] % 100
    order = sorted(set(ep.tolist()), key=lambda n: (PRESS.index(runs[n]["press"]), runs[n]["speed"]))
    present = [f for f in FILTERS if f"{f[0]}__rmse__s0" in traj]
    fig, axes = plt.subplots(1, 2, figsize=(12, 1.6 + 0.42 * len(present)), sharey=True)
    ypos, y, last = {}, 0., None
    for key, _, _, g in present:
        if last is not None and g != last:
            y += 0.6
        ypos[key], last, y = y, g, y + 1
    offsets = np.linspace(-0.28, 0.28, len(order))
    rows = []
    for ax, metric, xlabel in ((axes[0], "rmse", "RMSE per window, normalized state (mean over windows and 3 seeds)"),
                               (axes[1], "cov", "90 % band coverage (target 0.9)")):
        for key, _, _, _ in present:
            vals = np.mean([traj[f"{key}__{metric}__s{s}"] for s in range(3)], 0)
            for off, n in zip(offsets, order):
                v = vals[ep == n].mean()
                ax.scatter(v, ypos[key] + off, s=34, color=PRESS_COLOR[runs[n]["press"]],
                           marker={2: "o", 4: "s", 6: "^"}[round(runs[n]["speed"] * 100)], edgecolor="white", lw=0.8, zorder=3)
                rows.append(dict(filter=key, run=n, press=runs[n]["press"], speed=round(runs[n]["speed"] * 100),
                                 metric=metric, value=v, windows=int((ep == n).sum())))
        style(ax, grid="x")
        ax.set_xlabel(xlabel, color=INK2, fontsize=8.5)
    axes[0].set_xscale("log")
    axes[1].axvline(0.9, color=INK2, lw=1, ls="--")
    axes[0].set_yticks([ypos[k] for k, _, _, _ in present], [l for _, l, _, _ in present], fontsize=8.5)
    for g, name in enumerate(GROUPS):
        keys = [k for k, _, _, gg in present if gg == g]
        if keys:
            axes[0].text(-0.36, ypos[keys[0]] - 0.75, name, transform=axes[0].get_yaxis_transform(), fontsize=8.5,
                         color=INK, fontweight="bold", ha="left", va="center")
    axes[0].invert_yaxis()
    handles = [plt.Line2D([], [], ls="", marker="o", ms=7, color=PRESS_COLOR[p]) for p in PRESS] + \
              [plt.Line2D([], [], ls="", marker=m, ms=6, color=INK2) for m in ("o", "s", "^")]
    fig.legend(handles, ["light", "medium", "firm", "2 cm/s", "4 cm/s", "6 cm/s"], loc="upper left",
               bbox_to_anchor=(0.01, 0.93), ncol=6, frameon=False, fontsize=8.5)
    fig.suptitle(f"Test error by run: press level (colour) and speed (marker); learned methods get {CTRL}",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0.03, 0, 1, 1 - 0.95 / fig.get_figheight()))
    fig.savefig(OUT / "error_by_condition.png", dpi=150); plt.close(fig)
    return pd.DataFrame(rows)


def noise_figure(meta, noise, protocol):
    std = np.asarray(meta["state_std"]) * 1e3
    grid = noise["grid"]
    sigma = protocol["obs_std"]
    w, mu, sd = (np.asarray(protocol[k], float) for k in ("gmm_weights", "gmm_offsets", "gmm_stds"))
    mu, sd = mu * sigma, sd * sigma
    gmm = sum(wi / (si * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((grid - m) / si) ** 2) for wi, m, si in zip(w, mu, sd))
    var = float(np.sum(w * (sd ** 2 + mu ** 2)) - np.sum(w * mu) ** 2)
    gauss = np.exp(-0.5 * grid ** 2 / var) / np.sqrt(2 * np.pi * var)
    learned = [k for k in ("flowsde", "normflowsde_pf_fix", "normflowsde_pf", "nsf", "nf_dpf") if f"{k}__meas" in noise]
    fig = plt.figure(figsize=(15, 10.5))
    gs0 = fig.add_gridspec(1, len(learned), left=0.06, right=0.99, top=0.885, bottom=0.6, wspace=0.1)
    gs1 = fig.add_gridspec(1, 4, left=0.15, right=0.99, top=0.405, bottom=0.06, wspace=0.1)
    top = 0
    for i, key in enumerate(learned):
        sl = noise[f"{key}__meas"].reshape(-1, grid.size)
        top = max(top, np.percentile(sl, 90, 0).max(), gmm.max())
    tv_rows = {}
    for i, key in enumerate(learned):
        ax = fig.add_subplot(gs0[0, i])
        sl = noise[f"{key}__meas"].reshape(-1, grid.size)
        ax.fill_between(grid, np.percentile(sl, 10, 0), np.percentile(sl, 90, 0), color=COLOR[key], alpha=0.22, lw=0)
        ax.plot(grid, sl.mean(0), color=COLOR[key], lw=2, label="learned flow $q(y-x\\mid x)$, mean and 10-90 % over states")
        ax.plot(grid, gmm, color=INK, lw=1.5, label="true mixture (exact PF uses it)")
        ax.plot(grid, gauss, color=INK2, lw=1.3, ls="--", label="moment-matched Gaussian (KF, PF Gaussian)")
        tv = 0.5 * np.abs(sl.mean(0) - gmm).sum() * (grid[1] - grid[0])
        tv_rows[key] = tv
        ax.text(0.03, 0.95, f"overlap with mixture {1 - tv:.2f}", transform=ax.transAxes, va="top", fontsize=8, color=INK2)
        ax.set_ylim(0, top * 1.12)
        style(ax, "density" if i == 0 else None, LABEL[key])
        if i:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("measurement residual y - x [normalized]", color=INK2, fontsize=8)
    h, l = fig.axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=3, frameon=False, fontsize=8.5)

    infl = float(noise["servo_pf__inflation"])
    methods = [("servo_pf", f"Servo model (KF and PFs,\nnoise var. x{infl:g} of fit)")] + [(k, LABEL[k]) for k in learned]
    mcolor = {"servo_kf": COLOR["mb_kf"], "servo_pf": COLOR["mb_pf"], **{k: COLOR[k] for k in learned}}
    truth = noise["truth_next"]
    rows = []
    for j in range(4):
        ax = fig.add_subplot(gs1[0, j])
        for r, (key, label) in enumerate(methods):
            ps = noise[f"{key}__pstd"][:, j] * std[j]
            err = (noise[f"{key}__pmean"][:, j] - truth[:, j]) * std[j]
            rmse = np.sqrt(np.mean(err ** 2))
            lo, med, hi = np.percentile(ps, [10, 50, 90])
            ax.plot([lo, hi], [r, r], color=mcolor[key], lw=2.2, solid_capstyle="round", alpha=0.55)
            ax.scatter(med, r, s=46, color=mcolor[key], edgecolor="white", lw=1, zorder=3)
            ax.scatter(rmse, r, s=60, marker="x", color=INK, lw=1.6, zorder=4)
            rows.append(dict(model=key, joint=j + 1, pred_std_median_mrad=med, mean_error_rms_mrad=rmse,
                             ratio=rmse / np.sqrt(np.mean(ps ** 2))))
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.5, 1, 2, 5, 10, 20]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(0.4, 30)
        ax.set_yticks(range(len(methods)), [l for _, l in methods] if j == 0 else [], fontsize=8.5)
        ax.set_ylim(len(methods) - 0.5, -0.5)
        style(ax, None, JOINTS[j], grid="x")
        ax.set_xlabel("one-step spread [mrad, log]", color=INK2, fontsize=8)
    leg = [plt.Line2D([], [], ls="", marker="o", ms=7, color=INK2),
           plt.Line2D([], [], color=INK2, lw=2.2, alpha=0.55),
           plt.Line2D([], [], ls="", marker="x", ms=7, mew=1.6, color=INK)]
    fig.legend(leg, ["predictive std, median over test states (learned PFs: incl. selected jitter)",
                     "10-90 % over test states", "actual RMS error of the predictive mean"],
               loc="upper left", bbox_to_anchor=(0.01, 0.47), ncol=3, frameon=False, fontsize=8.5)
    fig.text(0.01, 0.965, "Measurement model: what each filter assumes about y given x (pooled over joints; true noise: mixture, "
             "sigma = 0.1)", fontsize=10.5, color=INK)
    fig.text(0.01, 0.49, f"Process model: spread of x[k+1] given x[k] and the control, on 400 test states (learned PFs get "
             f"{CTRL}). A dot left of its x = overconfident model, right = noise inflated.", fontsize=10.5, color=INK)
    fig.savefig(OUT / "noise_models.png", dpi=150); plt.close(fig)
    return pd.DataFrame(rows), tv_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    test, meta, traj, runs = load()
    protocol = json.loads((DATA / "cache.json").read_text())["protocol"]
    ctx = window_context(test, runs)
    trajectories_figure(test, meta, traj, ctx)
    cond = error_by_condition(test, traj, runs)
    cond.round(5).to_csv(OUT / "error_by_condition.csv", index=False)
    with pd.option_context("display.width", 200):
        print(cond[cond.metric == "rmse"].pivot_table(index="filter", columns=["press", "speed"], values="value").round(4))
    if (DATA / RUN / "noise.npz").exists():
        proc, tv = noise_figure(meta, np.load(DATA / RUN / "noise.npz"), protocol)
        proc.round(4).to_csv(OUT / "noise_models.csv", index=False)
        with pd.option_context("display.width", 200):
            print(proc.round(3).to_string(index=False))
        print("measurement overlap with mixture:", {k: round(1 - v, 3) for k, v in tv.items()})
    print("wrote", OUT)


if __name__ == "__main__":
    main()
