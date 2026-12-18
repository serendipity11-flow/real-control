#!/usr/bin/env python3
"""Compare controllers over several recorded runs of the same course.

  compare.py data/drive-A.csv data/drive-B.csv ...     runs are grouped by the model in their .json record
Prints one line per run and the group summaries, writes figures/comparison.png and
figures/comparison.json.  Needs only NumPy and Matplotlib (run it with the plotting venv).
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from report import INK, INK2, MUTED, SURFACE, clearance, load, style

HERE = Path(__file__).resolve().parent
COLOURS = {"network model": "#2a78d6", "NormFlowSDE": "#eb6834"}


def measure(csv_path):
    csv_path = Path(csv_path)
    rec = json.loads(csv_path.with_suffix(".json").read_text(encoding="utf-8"))
    rows, t_end = load(csv_path)
    valid = rows[rows[:, 4] > 0.5]
    drive = valid[(valid[:, 0] >= 0) & (valid[:, 0] <= t_end + 0.8)]
    route = np.array(rec["route"])
    dense = np.vstack([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.005))) for a, b in zip(route[:-1], route[1:])])
    moving = drive[drive[:, 0] <= t_end]
    dev = np.array([np.min(np.linalg.norm(dense - p, axis=1)) for p in moving[:, 1:3]]) * 100
    body, radius = rec.get("body_offsets", [-0.11, -0.04, 0.04]), rec.get("body_radius", 0.09)
    gaps = np.array([clearance(p[1:4], rec["obstacles"], body, radius) for p in drive]) * 100
    armed = rows[rows[:, 7] > 0.5]
    steer = armed[:, 5]
    change = np.nonzero(np.diff(steer) != 0)[0]
    return dict(run=csv_path.stem, controller="NormFlowSDE" if rec.get("particles") else "network model",
                result=rec["result"], route_mean_cm=float(dev.mean()), route_max_cm=float(dev.max()),
                closest_cm=float(gaps.min()), goal_cm=float(math.dist(drive[-1, 1:3], route[-1]) * 100),
                seconds=float(t_end), length_m=float(np.linalg.norm(np.diff(drive[:, 1:3], axis=0), axis=1).sum()),
                steer_step_deg=float(np.abs(np.diff(steer)[change]).mean()) if len(change) else 0.0,
                link_gap_ms=rec.get("link_worst_gap_ms"), start=[float(v) for v in drive[0, 1:4]],
                path=drive[:, 1:3].tolist(), route=route.tolist(), obstacles=rec["obstacles"], area=rec["area"],
                clearance=rec.get("clearance", 0.05), body_radius=radius)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default=str(HERE / "figures" / "comparison.png"))
    args = parser.parse_args()
    runs = [measure(p) for p in args.runs]
    metrics = (("route_mean_cm", "distance from route, mean (cm)"), ("route_max_cm", "distance from route, largest (cm)"),
               ("closest_cm", "closest approach to an obstacle (cm)"), ("goal_cm", "stopped from the goal (cm)"))
    for r in runs:
        print(f"{r['run']}  {r['controller']:14s} {r['result']:14s} route {r['route_mean_cm']:.2f} / {r['route_max_cm']:.2f} cm  "
              f"closest {r['closest_cm']:.1f} cm  goal {r['goal_cm']:.1f} cm  {r['seconds']:.1f} s  link {r['link_gap_ms']} ms")
    summary = {}
    for name in COLOURS:
        group = [r for r in runs if r["controller"] == name]
        if group:
            summary[name] = {"runs": len(group), **{k: dict(mean=float(np.mean([r[k] for r in group])), low=float(min(r[k] for r in group)),
                                                            high=float(max(r[k] for r in group))) for k, _ in metrics}}
            print(f"{name}: {len(group)} runs  " + "  ".join(f"{k} {summary[name][k]['mean']:.2f} ({summary[name][k]['low']:.2f}-{summary[name][k]['high']:.2f})" for k, _ in metrics))

    fig = plt.figure(figsize=(11.5, 6.0), facecolor=SURFACE)
    grid = fig.add_gridspec(4, 2, width_ratios=[1.15, 1], hspace=0.95, wspace=0.2, left=0.05, right=0.97, top=0.85, bottom=0.1)
    ax = fig.add_subplot(grid[:, 0])
    first = runs[0]
    a = first["area"]
    ax.add_patch(Rectangle((a[0], a[1]), a[2] - a[0], a[3] - a[1], fill=False, edgecolor=INK2, linewidth=1, linestyle=(0, (4, 3))))
    for ox, oy, r in first["obstacles"]:
        ax.add_patch(Circle((ox, oy), r + first["body_radius"] + first["clearance"], facecolor="#d03b3b", alpha=0.07, edgecolor="none"))
        ax.add_patch(Circle((ox, oy), r, facecolor=INK, edgecolor=SURFACE, linewidth=1.5, zorder=4))
    route = np.array(first["route"])
    ax.plot(route[:, 0], route[:, 1], color=MUTED, linewidth=1.4, linestyle=(0, (5, 3)), zorder=3, label="planned route (first run)")
    ax.plot(*route[-1], marker="*", markersize=14, color=INK, markeredgecolor=SURFACE, linestyle="none", zorder=7)
    ax.annotate("goal", route[-1], xytext=(8, 6), textcoords="offset points", color=INK, fontsize=9)
    for name, colour in COLOURS.items():
        for i, r in enumerate(x for x in runs if x["controller"] == name):
            p = np.array(r["path"])
            ax.plot(p[:, 0], p[:, 1], color=colour, linewidth=1.8, alpha=0.9, zorder=5, label=f"{name} ({summary[name]['runs']} runs)" if i == 0 else None)
    ax.annotate("start", first["path"][0], xytext=(-6, -16), textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(-0.03, 0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", color=INK2, fontsize=9)
    ax.set_ylabel("y (m)", color=INK2, fontsize=9)
    style(ax)
    ax.grid(False)
    ax.legend(loc="lower right", fontsize=8, frameon=True, facecolor=SURFACE, edgecolor="#e1e0d9", labelcolor=INK2)
    for row, (key, title) in enumerate(metrics):
        panel = fig.add_subplot(grid[row, 1])
        means = []
        for j, (name, colour) in enumerate(COLOURS.items()):
            values = [r[key] for r in runs if r["controller"] == name]
            if not values:
                continue
            panel.plot(values, [j] * len(values), linestyle="none", marker="o", markersize=8, color=colour, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
            panel.plot([np.mean(values)] * 2, [j - 0.3, j + 0.3], color=colour, linewidth=2)
            means.append((j, np.mean(values)))
        if key == "closest_cm":
            panel.axvline(first["clearance"] * 100, color="#c3c2b7", linewidth=0.8, linestyle=(0, (3, 3)))
            panel.text(first["clearance"] * 100 + 0.05, -0.5, "planned", color=MUTED, fontsize=7.5, ha="left", va="top")
        panel.set_yticks(range(len(COLOURS)))
        panel.set_yticklabels(list(COLOURS), fontsize=8.5, color=INK2)
        panel.set_ylim(-0.6, len(COLOURS) - 0.2)
        limit = max(r[key] for r in runs) * 1.3
        panel.set_xlim(0, limit)
        for j, mean in means:                     # the means, in a column clear of the dots
            panel.text(limit * 0.995, j, f"mean {mean:.1f}", color=INK2, fontsize=8.5, ha="right", va="center")
        panel.set_title(title, fontsize=9.5, color=INK, loc="left", pad=4)
        style(panel)
        panel.grid(axis="y", visible=False)
        panel.invert_yaxis()
    fig.text(0.05, 0.945, "Two controllers on the same course, on the real car", color=INK, fontsize=14, fontweight="bold", va="center")
    fig.text(0.05, 0.9, f"{len(first['obstacles'])} obstacles, same start; each dot is one run, the bar is the mean", color=INK2, fontsize=10, va="center")
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    slim = [{k: v for k, v in r.items() if k not in ("path", "route")} for r in runs]
    out.with_suffix(".json").write_text(json.dumps(dict(runs=slim, summary=summary), indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
