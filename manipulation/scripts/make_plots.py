"""Make the figures from results/episodes.csv, results/summary.csv and results/logs/*.npz."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402

COLOR = {"impedance": "#257de0", "position": "#f47230"}
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.labelcolor": MUTED, "axes.edgecolor": AXIS, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 160,
})


def read(path: Path) -> list[dict[str, str]]:
    with path.open() as file:
        return list(csv.DictReader(file))


def grouped_x(index: int, n_groups: int) -> np.ndarray:
    return np.arange(n_groups) + (index - 0.5) * 0.36


def label_clearances(ax: plt.Axes, clearances: list[str]) -> None:
    ax.set_xticks(range(len(clearances)), [f"{float(c):.1f} mm" for c in clearances])
    ax.set_xlabel("Clearance per side")
    ax.tick_params(axis="x", length=0)


def plot_success(summary: list[dict[str, str]], output: Path) -> None:
    clearances = list(dict.fromkeys(row["clearance_mm"] for row in summary))
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    for i, (name, color) in enumerate(COLOR.items()):
        rows = [row for row in summary if row["controller"] == name]
        rate, low, high = (100 * np.array([float(r[k]) for r in rows]) for k in ("success_rate", "ci95_low", "ci95_high"))
        x = grouped_x(i, len(clearances))
        ax.bar(x, rate, width=0.33, color=color, label=f"{name} control")
        ax.errorbar(x, rate, yerr=[np.maximum(rate - low, 0), np.maximum(high - rate, 0)], fmt="none", ecolor=INK,
                    elinewidth=1, capsize=3)
        for xi, row, top in zip(x, rows, high):
            ax.text(xi, top + 2, f"{row['successes']}/{row['episodes']}", ha="center", fontsize=9)
    ax.set(ylim=(0, 112), ylabel="Success rate (%)", yticks=range(0, 101, 25))
    ax.set_title("Insertion success (simulation, 95 % confidence intervals)", pad=26)
    label_clearances(ax, clearances)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0.2)
    fig.savefig(output / "success_rate.png")


def plot_peak_force(episodes: list[dict[str, str]], output: Path) -> None:
    clearances = list(dict.fromkeys(row["clearance_mm"] for row in episodes))
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    rng = np.random.default_rng(0)
    for i, (name, color) in enumerate(COLOR.items()):
        for x, clearance in zip(grouped_x(i, len(clearances)), clearances):
            force = np.array([float(r["peak_contact_force"]) for r in episodes
                              if r["controller"] == name and r["clearance_mm"] == clearance])
            ax.scatter(x + rng.uniform(-0.1, 0.1, len(force)), force, s=20, color=color, alpha=0.6, linewidths=0,
                       label=f"{name} control" if clearance == clearances[0] else None)
            median = np.median(force)
            ax.hlines(median, x - 0.14, x + 0.14, color=INK, linewidth=2)
            ax.text(x + 0.16, median, f"{median:.0f}", va="center", fontsize=9)
    ax.set(ylim=(0, None), ylabel="Peak contact force (N)")
    ax.set_title("Peak contact force per episode (bar: median)", pad=26)
    label_clearances(ax, clearances)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, borderaxespad=0.2)
    fig.savefig(output / "peak_force.png")


def plot_force_over_time(episodes: list[dict[str, str]], logs: Path, clearance: float, output: Path) -> None:
    """For each controller, the episode whose peak force is closest to that controller's median."""
    config = Config()
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True, sharey=True, layout="constrained")
    for ax, (name, color) in zip(axes, COLOR.items()):
        rows = [r for r in episodes if r["controller"] == name and np.isclose(float(r["clearance_mm"]), clearance)]
        peaks = np.array([float(r["peak_contact_force"]) for r in rows])
        row = rows[int(np.argmin(np.abs(peaks - np.median(peaks))))]
        log = np.load(logs / f"{name}_{clearance:.1f}mm_seed{int(row['seed']):03d}.npz")
        # Same low-pass filter as the force limit uses
        alpha = 1.0 - np.exp(-2.0 * np.pi * config.task.force_filter_hz * config.scene.timestep)
        filtered, state = [], np.zeros(3)
        for sample in log["wrench"][:, :3]:
            state = state + alpha * (sample - state)
            filtered.append(np.linalg.norm(state))
        ax.plot(log["time"], filtered, color=color, linewidth=1)
        ax.axhline(config.task.force_limit, color=MUTED, linewidth=1, linestyle="--")
        ax.text(1, config.task.force_limit + 1, "force limit", color=MUTED, fontsize=9, ha="right",
                transform=ax.get_yaxis_transform())
        # Mark the start of the two long phases; everything before the search is approach and contact.
        for phase in ("SEARCH", "INSERT"):
            active = np.flatnonzero(log["phase_names"][log["phase"]] == phase)
            if len(active):
                start = log["time"][active[0]]
                ax.axvline(start, color=AXIS, linewidth=0.8, zorder=0)
                ax.annotate(phase.lower(), (start, 1), xycoords=("data", "axes fraction"), xytext=(3, -10),
                            textcoords="offset points", fontsize=9, color=MUTED)
        outcome = "success" if row["success"] == "True" else f"failed: {row['failure_reason']}"
        ax.set_title(f"{name.capitalize()} control, seed {row['seed']} ({outcome})")
        ax.set(ylabel="Wrist force (N)", ylim=(0, config.task.force_limit * 1.25))
    axes[-1].set_xlabel(f"Time (s), clearance {clearance:g} mm per side")
    fig.savefig(output / "force_over_time.png")


def plot_insertion_times(episodes: list[dict[str, str]], output: Path) -> None:
    clearances = list(dict.fromkeys(row["clearance_mm"] for row in episodes))
    fig, axes = plt.subplots(len(COLOR), len(clearances), figsize=(8.4, 4.4), sharex=True, sharey=True,
                             layout="constrained")
    bins = np.arange(0, Config().task.time_limit + 1, 3)
    for row_axes, (name, color) in zip(axes, COLOR.items()):
        for ax, clearance in zip(row_axes, clearances):
            times = [float(r["insertion_time"]) for r in episodes
                     if r["controller"] == name and r["clearance_mm"] == clearance and r["success"] == "True"]
            ax.hist(times, bins=bins, color=color, edgecolor="white", linewidth=1)
            ax.set_title(f"{name}, {float(clearance):.1f} mm (n = {len(times)})", fontsize=9.5)
    for ax in axes[-1]:
        ax.set_xlabel("Insertion time (s)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Episodes")
    fig.suptitle("Insertion time of successful episodes", x=0.01, ha="left", fontsize=11)
    fig.savefig(output / "insertion_time.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--force-clearance-mm", type=float, default=0.2, help="clearance of the force-time plot")
    args = parser.parse_args()
    output = args.results / "figures"
    output.mkdir(parents=True, exist_ok=True)
    episodes, summary = read(args.results / "episodes.csv"), read(args.results / "summary.csv")
    plot_success(summary, output)
    plot_peak_force(episodes, output)
    plot_insertion_times(episodes, output)
    if (args.results / "logs").is_dir():
        plot_force_over_time(episodes, args.results / "logs", args.force_clearance_mm, output)
    else:
        print("no logs found: skipping the force-time plot")
    print(f"figures written to {output}")


if __name__ == "__main__":
    main()
