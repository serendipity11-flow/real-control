#!/usr/bin/env python3
"""Figure for one drive run: the floor from above with obstacles, planned route and driven path,
and steering, speed and obstacle clearance over time.

  report.py                       the newest run in data/ that has a .json record
  report.py data/drive-....csv    that run
Writes figures/<run>.png.  Needs only NumPy and Matplotlib (run it with the plotting venv).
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

HERE = Path(__file__).resolve().parent
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
DRIVEN, PLANNED, LIMIT = "#2a78d6", "#eb6834", "#d03b3b"


def load(csv_path):
    rows = np.genfromtxt(csv_path, delimiter=",", skip_header=1, invalid_raise=False)
    rows = rows[~np.isnan(rows).any(axis=1)]
    armed = np.nonzero(rows[:, 7] > 0.5)[0]
    if len(armed) == 0:
        raise SystemExit(f"{csv_path}: the car was never armed in this run")
    t0 = rows[armed[0], 0]
    rows = rows[(rows[:, 0] >= t0 - 0.3)]
    rows[:, 0] -= t0
    return rows, float(np.max(rows[rows[:, 7] > 0.5, 0]))      # rows; time the car side disarmed


def clearance(pose, obstacles, body, body_radius):
    x, y, th = pose
    return min(math.hypot(x + o * math.cos(th) - ox, y + o * math.sin(th) - oy) - r
               for o in body for ox, oy, r in obstacles) - body_radius


def style(ax, ylabel=None):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def figure(csv_path, out_dir):
    csv_path = Path(csv_path)
    rec = json.loads(csv_path.with_suffix(".json").read_text(encoding="utf-8"))
    (rows, t_end) = load(csv_path)
    valid = rows[rows[:, 4] > 0.5]
    drive = valid[(valid[:, 0] >= 0) & (valid[:, 0] <= t_end + 0.8)]
    obstacles = rec.get("obstacles") or []
    body, body_radius = rec.get("body_offsets", [-0.11, -0.04, 0.04]), rec.get("body_radius", 0.09)
    want = rec.get("clearance", 0.05)
    route = np.array(rec["route"]) if rec.get("route") else None
    goal = route[-1] if route is not None else None

    fig = plt.figure(figsize=(11.5, 6.2), facecolor=SURFACE)
    grid = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], hspace=0.28, wspace=0.16,
                            left=0.05, right=0.985, top=0.86, bottom=0.09)
    ax = fig.add_subplot(grid[:, 0])
    floor = rec.get("floor")
    if floor and (csv_path.parent / floor["file"]).exists():
        x0, y0, x1, y1 = floor["extent"]
        ax.imshow(plt.imread(csv_path.parent / floor["file"]), extent=(x0, x1, y0, y1), alpha=0.55, zorder=0)
    a = rec["area"]
    ax.add_patch(Rectangle((a[0], a[1]), a[2] - a[0], a[3] - a[1], fill=False, edgecolor=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=2))
    ax.text(a[0] + 0.01, a[3] + 0.012, "drivable area", color=INK2, fontsize=8, va="bottom")
    for ox, oy, r in obstacles:
        ax.add_patch(Circle((ox, oy), r + body_radius + want, facecolor=LIMIT, alpha=0.08, edgecolor="none", zorder=2))
        ax.add_patch(Circle((ox, oy), r, facecolor=INK, edgecolor=SURFACE, linewidth=1.5, zorder=4))
    if route is not None:
        ax.plot(route[:, 0], route[:, 1], color=PLANNED, linewidth=2, linestyle=(0, (5, 3)), zorder=5, label="planned route")
        ax.plot(*goal, marker="*", markersize=15, color=PLANNED, markeredgecolor=SURFACE, markeredgewidth=1.2, linestyle="none", zorder=7)
        ax.annotate("goal", goal, xytext=(8, 6), textcoords="offset points", color=INK, fontsize=9)
    ax.plot(drive[:, 1], drive[:, 2], color=DRIVEN, linewidth=2.4, zorder=6, label="driven path (marker's floor point)")
    ax.plot(drive[0, 1], drive[0, 2], marker="o", markersize=9, color=DRIVEN, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=7)
    ax.annotate("start", drive[0, 1:3], xytext=(8, -12), textcoords="offset points", color=INK, fontsize=9)
    gaps = np.array([clearance(p[1:4], obstacles, body, body_radius) for p in drive]) if obstacles else None
    if gaps is not None:
        i = int(np.argmin(gaps))
        x, y, th = drive[i, 1:4]
        for o in body:      # the car outline used by the controller, at the closest approach
            ax.add_patch(Circle((x + o * math.cos(th), y + o * math.sin(th)), body_radius, fill=False, edgecolor=DRIVEN, linewidth=1, zorder=6))
        ax.plot([], [], color=DRIVEN, linewidth=1, label="car outline at closest approach")
        ax.add_patch(Circle((np.nan, np.nan), 0.01, facecolor=INK, label="obstacle"))
        ax.add_patch(Rectangle((np.nan, np.nan), 0, 0, facecolor=LIMIT, alpha=0.15, label=f"marker keep-out ({want * 100:.0f} cm clearance)"))
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(-0.12, 1.12)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)", color=INK2, fontsize=9)
    ax.set_ylabel("y (m)", color=INK2, fontsize=9)
    style(ax)
    ax.grid(False)
    ax.legend(loc="upper left", fontsize=8, frameon=True, facecolor=SURFACE, edgecolor=GRID, labelcolor=INK2)

    armed = rows[(rows[:, 7] > 0.5)]
    panels = [fig.add_subplot(grid[i, 1]) for i in range(3)]
    panels[0].step(armed[:, 0], armed[:, 5], where="post", color=DRIVEN, linewidth=1.6)
    panels[0].axhline(25, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3)))
    panels[0].axhline(-25, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3)))
    panels[0].text(0.05, 25, "limit", color=MUTED, fontsize=7.5, ha="left", va="bottom")
    panels[0].set_ylim(-29, 33)
    style(panels[0], "steering (deg)")
    # speed from the tracked positions, over 0.2 s
    t, xy = drive[:, 0], drive[:, 1:3]
    k = max(1, int(round(0.2 / max(np.median(np.diff(t)), 1e-3))))
    speed = np.linalg.norm(xy[k:] - xy[:-k], axis=1) / (t[k:] - t[:-k])
    panels[1].plot((t[k:] + t[:-k]) / 2, speed, color=DRIVEN, linewidth=1.6)
    panels[1].set_ylim(0, max(0.3, float(speed.max()) * 1.15))
    style(panels[1], "speed (m/s)")
    if gaps is not None:
        panels[2].plot(drive[:, 0], gaps * 100, color=DRIVEN, linewidth=1.6)
        panels[2].axhline(want * 100, color=AXIS, linewidth=0.8, linestyle=(0, (3, 3)))
        panels[2].text(0.05, want * 100, f"asked for: {want * 100:.0f} cm", color=MUTED, fontsize=7.5, ha="left", va="bottom")
        panels[2].axhline(0, color=LIMIT, linewidth=1)
        panels[2].text(0.05, 0, "contact", color=LIMIT, fontsize=7.5, ha="left", va="top")
        i = int(np.argmin(gaps))
        panels[2].plot(drive[i, 0], gaps[i] * 100, marker="o", markersize=6, color=DRIVEN, markeredgecolor=SURFACE)
        panels[2].annotate(f"closest: {gaps[i] * 100:.1f} cm", (drive[i, 0], gaps[i] * 100), xytext=(0, 12), textcoords="offset points", color=INK, fontsize=8.5, ha="center")
        panels[2].set_ylim(-4, min(60, float(gaps.max()) * 100 + 5))
        style(panels[2], "clearance (cm)")
    else:
        dense = route if route is None else np.vstack([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.005)))
                                                       for a, b in zip(route[:-1], route[1:])])
        dev = [float(np.min(np.linalg.norm(dense - p, axis=1))) * 100 for p in drive[:, 1:3]] if route is not None else []
        panels[2].plot(drive[:len(dev), 0], dev, color=DRIVEN, linewidth=1.6)
        style(panels[2], "distance from route (cm)")
    for p in panels[:2]:
        p.tick_params(labelbottom=False)
        p.set_xlim(0, t_end + 0.8)
    panels[2].set_xlim(0, t_end + 0.8)
    panels[2].set_xlabel("time since arming (s)", color=INK2, fontsize=9)

    end = drive[-1, 1:3]
    facts = [f"{len(obstacles)} obstacle{'s' if len(obstacles) != 1 else ''}" if obstacles else "no obstacles",
             f"{np.linalg.norm(np.diff(drive[:, 1:3], axis=0), axis=1).sum():.2f} m in {t_end:.1f} s"]
    if gaps is not None:
        facts.append(f"closest approach {gaps.min() * 100:.1f} cm")
    if goal is not None:
        facts.append(f"stopped {math.dist(end, goal) * 100:.1f} cm from the goal")
    fig.text(0.05, 0.945, "Overhead-camera MPC on the learned car model", color=INK, fontsize=14, fontweight="bold", va="center")
    fig.text(0.05, 0.9, "  ·  ".join(facts) + f"   ({csv_path.stem})", color=INK2, fontsize=10, va="center")
    out_dir.mkdir(exist_ok=True)
    out = out_dir / (csv_path.stem + ".png")
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?")
    parser.add_argument("--out", default=str(HERE / "figures"))
    args = parser.parse_args()
    run = args.run
    if run is None:
        records = sorted((HERE / "data").glob("drive-*.json"))
        if not records:
            raise SystemExit("no run with a .json record in data/")
        run = records[-1].with_suffix(".csv")
    print(figure(run, Path(args.out)))


if __name__ == "__main__":
    main()
