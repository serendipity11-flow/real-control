"""Plot the SDF timing-simulation clock sweep against the STA limit.

    python analysis/plot_sdf_sweep.py results/sdfsim_clk2.8_u60/sdfsim_job_41166.log \
        results/sdfsim_clk2.8_u60/sta_report.txt results/sdf_sweep.png
"""
import re
import sys

import matplotlib.pyplot as plt

TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATUS = {"pass": ("#0aac23", "o", "pass"),
          "wrong": ("#f18a59", "^", "wrong results"),
          "hang": ("#dc3c3d", "X", "controller hangs")}


def outcome(line):
    if line.startswith("PASS"):
        return "pass"
    return None


def main(log, sta, out):
    rows = []  # (model, period, status)
    lines = open(log).read().splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"(SDF|zero)\s+([0-9.]+) ns: (PASS|FAIL)", ln)
        if not m:
            continue
        model, p, res = m.group(1), float(m.group(2)), m.group(3)
        if res == "PASS":
            st = "pass"
        else:
            detail = " ".join(lines[i + 1:i + 3])
            st = "wrong" if "MISMATCH" in detail else "hang"
        rows.append((model, p, st))
    rep = open(sta).read()
    slack = float(re.search(r"worst slack max ([-0-9.]+)", rep).group(1))
    setup = float(re.search(r"(-?[0-9.]+)\s+[0-9.]+\s+library setup time", rep).group(1))
    t_sta = 2.8 - slack  # shortest period STA allows (from the 2.8 ns run)

    fig, ax = plt.subplots(figsize=(8.6, 3.0), constrained_layout=True)
    ys = {"SDF": 1, "zero": 0}
    seen = set()
    for model, p, st in rows:
        c, mk, lab = STATUS[st]
        ax.scatter(p, ys[model], s=70, color=c, marker=mk, edgecolors="white", linewidths=1.5, zorder=3,
                   label=lab if st not in seen else None)
        seen.add(st)
    ax.axvline(t_sta, color=TEXT, lw=1.2, zorder=2)
    ax.text(t_sta + 0.015, 1.42, f"STA limit {t_sta:.2f} ns", color=TEXT, fontsize=9, va="center", ha="right")
    ax.axvline(t_sta + setup, color=TEXT2, lw=1, ls=(0, (3, 3)), zorder=2)
    ax.text(t_sta + setup - 0.015, 1.42, f"same, without the {-setup:.2f} ns setup time: {t_sta + setup:.2f} ns",
            color=TEXT2, fontsize=9, va="center", ha="left")
    ax.set_yticks([0, 1], ["zero-delay gates\n(control)", "gates with\nSDF delays"], color=TEXT)
    ax.set_ylim(-0.5, 1.65)
    ax.set_xlabel("clock period (ns); faster clocks to the right", color=TEXT)
    ax.invert_xaxis()
    ax.grid(axis="x", color=GRID, lw=0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=TEXT2, length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, frameon=False, fontsize=9,
              handletextpad=0.3, columnspacing=1.2)
    ax.set_title("gcd, 2.8 ns layout: timing simulation vs. static timing analysis", color=TEXT, fontsize=10,
                 loc="left", pad=24)
    fig.savefig(out, dpi=170)
    print(f"{len(rows)} points, STA limit {t_sta:.3f} ns, setup {setup:.3f} ns -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
