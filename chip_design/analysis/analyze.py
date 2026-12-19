"""Analyse the ORFS gcd sweep: table, heatmaps, GP surrogate calibration, design-space search.

Run locally with the plotting venv, from the chip_design folder:
    python analysis/analyze.py [results/gcd_sweep.csv]

Outputs (next to the CSV):
    gcd_sweep_table.md      the sweep table (area, slack, power, run time)
    gcd_sweep_heatmaps.png  WNS / area / power / wall time over clock x utilization
    surrogate.md            GP leave-one-out error and 90 % interval coverage, learning curve
    surrogate_loo.png       predicted vs. true with error bars
    search.md, search.png   constrained Bayesian optimisation vs. random search over the grid
"""
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

warnings.filterwarnings("ignore", category=ConvergenceWarning)
Z90 = norm.ppf(0.95)


# ---------------------------------------------------------------- data
def load(path):
    df = pd.read_csv(path)
    for c in df.columns:
        if c != "name":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values(["clock_ns", "core_util_pct"]).reset_index(drop=True)
    df["completed"] = df["completed"].fillna(0).astype(bool)
    # a failed flow may still have metrics from an earlier stage (e.g. CTS); do not report them
    metric_cols = [c for c in df.columns if c not in ("name", "clock_ns", "core_util_pct", "exit_code",
                                                     "timed_out", "wall_s", "completed") and not c.startswith("stage_s")]
    df.loc[~df["completed"], metric_cols] = np.nan
    df["timing_met"] = df["completed"] & (df["wns_ns"] >= 0)
    df["feasible"] = df["timing_met"] & (df["route_drc_errors"].fillna(0) == 0)
    df["power_mw"] = df["power_total_w"] * 1e3
    df["wall_min"] = df["wall_s"] / 60
    # cost proxy: die area x clock period (smaller die and faster clock are both better)
    df["adp"] = df["die_area_um2"] * df["clock_ns"]
    return df


def x_of(df):
    """Inputs scaled to [0, 1]: log clock period and utilisation."""
    lc = np.log(df["clock_ns"].to_numpy())
    u = df["core_util_pct"].to_numpy()
    return np.column_stack([(lc - np.log(0.8)) / (np.log(5.0) - np.log(0.8)), (u - 20) / 60])


def gp():
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern([0.5, 0.5], (0.05, 10.0), nu=2.5) + WhiteKernel(1e-3, (1e-6, 1.0))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=3, random_state=0)


# ---------------------------------------------------------------- table + heatmaps
def table(df, out):
    cols = ["clock_ns", "core_util_pct", "completed", "wns_ns", "tns_ns", "cell_area_no_fill_um2", "die_area_um2",
            "power_mw", "route_drc_errors", "wall_min"]
    t = df[cols].copy()
    t["completed"] = t["completed"].map({True: "yes", False: "FAIL"})
    with open(out, "w") as f:
        f.write("| clock (ns) | util (%) | done | WNS (ns) | TNS (ns) | cell area excl. fill (um2) | die area (um2) | "
                "power (mW) | DRC | wall (min) |\n|" + "---|" * len(cols) + "\n")
        for _, r in t.iterrows():
            f.write("| " + " | ".join("" if pd.isna(v) else (f"{v:.3g}" if isinstance(v, float) else str(v))
                                      for v in r.values) + " |\n")


def heatmaps(df, out):
    clocks = sorted(df["clock_ns"].unique())
    utils = sorted(df["core_util_pct"].unique())
    panels = [("wns_ns", "worst negative slack (ns)", "RdBu"), ("cell_area_no_fill_um2", "cell area excl. fill (um$^2$)", "viridis"),
              ("power_mw", "total power (mW)", "magma"), ("wall_min", "wall time per run (min, log scale)", "cividis")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), constrained_layout=True)
    for ax, (col, title, cmap) in zip(axes, panels):
        g = df.pivot_table(index="core_util_pct", columns="clock_ns", values=col).reindex(index=utils, columns=clocks)
        kw = {}
        if col == "wall_min":
            from matplotlib.colors import LogNorm
            kw = dict(norm=LogNorm())
        if col == "wns_ns":
            lim = np.nanmax(np.abs(g.to_numpy())) or 1.0
            kw = dict(vmin=-lim, vmax=lim)
        im = ax.imshow(g.to_numpy(), origin="lower", aspect="auto", cmap=cmap, **kw)
        fig.colorbar(im, ax=ax, shrink=0.85)
        ax.set_xticks(range(len(clocks)), [f"{c:g}" for c in clocks])
        ax.set_yticks(range(len(utils)), [f"{u:g}" for u in utils])
        ax.set_xlabel("clock period (ns)")
        ax.set_ylabel("core utilisation (%)")
        ax.set_title(title, fontsize=10)
        for _, r in df.iterrows():
            i, j = utils.index(r["core_util_pct"]), clocks.index(r["clock_ns"])
            if not r["completed"]:
                ax.text(j, i, "fail", ha="center", va="center", color="k", fontsize=8, weight="bold")
            elif col == "wns_ns" and not r["timing_met"]:
                ax.text(j, i, "x", ha="center", va="center", color="k", fontsize=9)
    fig.suptitle("sky130hd gcd, OpenROAD-flow-scripts: 'fail' = flow did not finish, 'x' = timing missed", fontsize=10)
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- surrogate
TARGETS = [("wns_ns", "WNS (ns)", False), ("cell_area_no_fill_um2", "cell area excl. fill (um2)", True),
           ("power_mw", "total power (mW)", True)]


def loo(X, y, log):
    yt = np.log(y) if log else y
    mu, sd = np.zeros_like(yt), np.zeros_like(yt)
    for i in range(len(yt)):
        m = np.arange(len(yt)) != i
        g = gp().fit(X[m], yt[m])
        a, b = g.predict(X[i:i + 1], return_std=True)
        mu[i], sd[i] = a[0], b[0]
    return yt, mu, sd


def surrogate(df, out_md, out_png):
    d = df[df["completed"]].reset_index(drop=True)
    X = x_of(d)
    lines = [f"# GP surrogate on {len(d)} completed runs (inputs: log clock period, utilisation)\n",
             "Leave-one-out: each run is predicted from all the others. Coverage = share of held-out runs "
             "inside the 90 % predictive interval (well calibrated: about 90 %).\n",
             "| target | LOO RMSE | RMSE / std of target | 90 % coverage | mean interval half-width |",
             "|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    for ax, (col, label, log) in zip(axes, TARGETS):
        y = d[col].to_numpy(float)
        if np.isnan(y).any() or len(y) < 5:
            lines.append(f"| {label} | n/a | | | |")
            continue
        yt, mu, sd = loo(X, y, log)
        if log:  # report in original units, interval mapped through exp
            pred, lo, hi, true = np.exp(mu), np.exp(mu - Z90 * sd), np.exp(mu + Z90 * sd), y
        else:
            pred, lo, hi, true = mu, mu - Z90 * sd, mu + Z90 * sd, y
        rmse = np.sqrt(np.mean((pred - true) ** 2))
        cov = np.mean((true >= lo) & (true <= hi))
        lines.append(f"| {label} | {rmse:.4g} | {rmse / np.std(true):.2f} | {cov:.0%} | {np.mean((hi - lo) / 2):.4g} |")
        ax.errorbar(true, pred, yerr=[pred - lo, hi - pred], fmt="o", ms=3, alpha=0.7, capsize=2)
        r = [min(true.min(), lo.min()), max(true.max(), hi.max())]
        ax.plot(r, r, "k--", lw=0.8)
        ax.set_xlabel(f"true {label}")
        ax.set_ylabel(f"predicted {label}")
        ax.set_title(f"{label}: LOO RMSE {rmse:.3g}, 90% cov. {cov:.0%}", fontsize=9)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    # learning curve: how many tool runs before the surrogate is useful?
    rng = np.random.default_rng(0)
    lines += ["", "## Learning curve (random training subsets, test on the remaining runs, 30 repeats)\n",
              "| training runs | " + " | ".join(f"{l} RMSE / std" for _, l, _ in TARGETS) + " |",
              "|---" * (len(TARGETS) + 1) + "|"]
    for n in [5, 8, 12, 16, 20]:
        if n >= len(d) - 2:
            break
        res = []
        for col, _, log in TARGETS:
            y = d[col].to_numpy(float)
            yt = np.log(y) if log else y
            errs = []
            for _ in range(30):
                idx = rng.permutation(len(d))
                tr, te = idx[:n], idx[n:]
                p = gp().fit(X[tr], yt[tr]).predict(X[te])
                p, t = (np.exp(p), y[te]) if log else (p, y[te])
                errs.append(np.sqrt(np.mean((p - t) ** 2)) / np.std(y))
            res.append(f"{np.mean(errs):.2f}")
        lines.append(f"| {n} | " + " | ".join(res) + " |")
    open(out_md, "w").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- design-space search
def search(df, out_md, out_png, n_init=4, repeats=100):
    """Pool-based constrained BO over the sweep grid: minimise die area x clock period
    subject to: flow completes and WNS >= 0. Every 'run' looks up the precomputed result,
    so we can count how many tool runs each strategy needs to find the true best."""
    X = x_of(df)
    feas = df["feasible"].to_numpy()
    if not feas.any():
        open(out_md, "w").write("No feasible run in the sweep; search not evaluated.\n")
        return
    obj = np.log(df["adp"].to_numpy(float))
    best = np.nanmin(np.where(feas, obj, np.inf))
    # failed flows have no WNS: give them a clearly negative value for the constraint GP
    wns = df["wns_ns"].to_numpy(float)
    wns_floor = np.nanmin(wns) - 0.5 * (np.nanmax(wns) - np.nanmin(wns) + 1e-3) if np.isfinite(wns).any() else -1.0
    wns = np.where(df["completed"].to_numpy() & np.isfinite(wns), wns, wns_floor)
    N = len(df)

    def runs_to_best(order_fn, seed):
        rng = np.random.default_rng(seed)
        seen = list(rng.choice(N, n_init, replace=False))
        while True:
            if any(feas[i] and obj[i] <= best + 1e-12 for i in seen):
                return len(seen)
            if len(seen) == N:
                return N
            seen.append(order_fn(seen, rng))

    def random_next(seen, rng):
        return rng.choice([i for i in range(N) if i not in seen])

    def bo_next(seen, rng):
        rest = np.array([i for i in range(N) if i not in seen])
        s = np.array(seen)
        # objective GP only on completed runs (die area is known even if timing fails)
        ok = s[np.isfinite(obj[s])]
        f_best = np.min(obj[s][feas[s]]) if feas[s].any() else np.max(obj[ok]) if len(ok) else 0.0
        if len(ok) >= 2:
            mu, sd = gp().fit(X[ok], obj[ok]).predict(X[rest], return_std=True)
            z = (f_best - mu) / np.maximum(sd, 1e-9)
            ei = (f_best - mu) * norm.cdf(z) + sd * norm.pdf(z)
        else:
            ei = np.ones(len(rest))
        mw, sw = gp().fit(X[s], wns[s]).predict(X[rest], return_std=True)
        pf = norm.cdf(mw / np.maximum(sw, 1e-9))
        return rest[np.argmax(ei * pf)]

    r_rand = np.array([runs_to_best(random_next, k) for k in range(repeats)])
    r_bo = np.array([runs_to_best(bo_next, k) for k in range(repeats)])
    b = df.iloc[int(np.nanargmin(np.where(feas, obj, np.inf)))]
    lines = [f"# Constrained design-space search over the {N}-point sweep\n",
             "Goal: smallest die area x clock period with a completed flow and WNS >= 0. "
             f"Best point in the grid: clock {b['clock_ns']:g} ns, utilisation {b['core_util_pct']:g} %, "
             f"die area {b['die_area_um2']:.4g} um2, WNS {b['wns_ns']:.3g} ns. "
             f"{int(feas.sum())} of {N} points are feasible.\n",
             f"Both strategies start from the same {n_init} random runs; {repeats} repeats. "
             "BO = GP on log(objective) x expected improvement, times P(WNS >= 0) from a second GP.\n",
             "| strategy | median runs to find the best | 90th percentile | mean |", "|---|---|---|---|",
             f"| random search | {np.median(r_rand):.0f} | {np.percentile(r_rand, 90):.0f} | {r_rand.mean():.1f} |",
             f"| constrained BO | {np.median(r_bo):.0f} | {np.percentile(r_bo, 90):.0f} | {r_bo.mean():.1f} |"]
    if "wall_s" in df:
        mean_run = df["wall_s"].mean() / 60
        lines.append(f"\nWith a mean of {mean_run:.1f} min per run, the median saving is "
                     f"{(np.median(r_rand) - np.median(r_bo)) * mean_run:.0f} min of tool time on this tiny design; "
                     "on a real block one run takes hours.")
    open(out_md, "w").write("\n".join(lines) + "\n")
    fig, ax = plt.subplots(figsize=(5.5, 3.6), constrained_layout=True)
    bins = np.arange(n_init, N + 2) - 0.5
    ax.hist(r_rand, bins=bins, alpha=0.6, label=f"random (median {np.median(r_rand):.0f})")
    ax.hist(r_bo, bins=bins, alpha=0.6, label=f"constrained BO (median {np.median(r_bo):.0f})")
    ax.set_xlabel("tool runs until the best feasible setting is found")
    ax.set_ylabel(f"count of {repeats} repeats")
    ax.legend(fontsize=8)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main(csv_path="results/gcd_sweep.csv"):
    df = load(csv_path)
    out = os.path.dirname(os.path.abspath(csv_path))
    table(df, os.path.join(out, "gcd_sweep_table.md"))
    heatmaps(df, os.path.join(out, "gcd_sweep_heatmaps.png"))
    surrogate(df, os.path.join(out, "surrogate.md"), os.path.join(out, "surrogate_loo.png"))
    search(df, os.path.join(out, "search.md"), os.path.join(out, "search.png"))
    print(f"{len(df)} runs, {df['completed'].sum()} completed, {df['timing_met'].sum()} meet timing, "
          f"{df['feasible'].sum()} feasible; mean wall {df['wall_s'].mean() / 60:.1f} min -> {out}")
    for f in ["surrogate.md", "search.md"]:
        print(open(os.path.join(out, f)).read())


if __name__ == "__main__":
    main(*sys.argv[1:])
