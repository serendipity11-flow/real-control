"""Plot the SDF timing-simulation clock sweeps of two corners against their STA limits.

    python analysis/plot_corners.py results/sdf_corners.png \
        tt "results/sdfsim_clk2.8_u60/sdfsim_job_41166.log" results/sdfsim_clk2.8_u60 \
        ss "results/sdfsim_clk2.8_u60_ss_n40C_1v40/sdfsim_job_41252.log" results/sdfsim_clk2.8_u60_ss_n40C_1v40

Each corner folder holds sta_report.txt (STA at 2.8 ns, worst path per group) and sta_periods.txt
(setup worst slack at each period). The STA limit is where the setup slack crosses zero, interpolated
in sta_periods.txt. The register-to-register limit is 2.8 ns minus that group's slack at 2.8 ns.
"""
import re
import sys

import matplotlib.pyplot as plt

TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATUS = {"pass": ("#0aac23", "o", "pass"),
          "wrong": ("#f18a59", "^", "wrong results"),
          "hang": ("#dc3c3d", "X", "controller hangs")}
NAMES = {"tt": "typical corner: tt, 25 °C, 1.80 V", "ss": "slow corner: ss, −40 °C, 1.40 V"}


def sweep(log):
    rows, lines = [], open(log, encoding="utf-8").read().splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"(SDF|zero)\s+([0-9.]+) ns: (PASS|FAIL)", ln)
        if not m:
            continue
        st = "pass" if m.group(3) == "PASS" else ("wrong" if "MISMATCH" in " ".join(lines[i + 1:i + 3]) else "hang")
        rows.append((m.group(1), float(m.group(2)), st))
    return rows


def limits(folder):
    pts = [tuple(map(float, ln.split()[:2])) for ln in open(f"{folder}/sta_periods.txt").read().splitlines()[1:]]
    pts.sort()
    sta = next(p0 + (p1 - p0) * (-s0) / (s1 - s0) for (p0, s0), (p1, s1) in zip(pts, pts[1:]) if s0 < 0 <= s1)
    rep = open(f"{folder}/sta_report.txt").read()
    reg = 2.8 - float(re.search(r"Path Group: core_clock\nPath Type: max.*?(-?[0-9.]+)\s+slack", rep, re.S).group(1))
    setup = -float(re.search(r"(-?[0-9.]+)\s+[0-9.]+\s+library setup time", rep).group(1))
    return sta, reg, setup


def main(out, *args):
    corners = [args[i:i + 3] for i in range(0, len(args), 3)]
    fig, axes = plt.subplots(len(corners), 1, figsize=(8.6, 2.6 * len(corners)), constrained_layout=True)
    seen = set()
    for ax, (key, log, folder) in zip(axes, corners):
        rows = sweep(log)
        sta, reg, setup = limits(folder)
        ys = {"SDF": 1, "zero": 0}
        for model, p, st in rows:
            c, mk, lab = STATUS[st]
            ax.scatter(p, ys[model], s=70, color=c, marker=mk, edgecolors="white", linewidths=1.5, zorder=3,
                       label=lab if st not in seen else None)
            seen.add(st)
        span = max(p for _, p, _ in rows) - min(p for _, p, _ in rows)
        d = 0.01 * span
        lines = [(sta, TEXT, "-", f"STA limit {sta:.2f} ns", 1.75)]
        if reg < sta - 0.02:
            lines.append((reg, TEXT2, "-", f"register to register {reg:.2f} ns", 1.75))
            lines.append((reg - setup, TEXT2, (0, (3, 3)), f"same, without the {setup:.2f} ns setup time: {reg - setup:.2f}", 1.47))
        else:
            lines.append((reg - setup, TEXT2, (0, (3, 3)), f"without the {setup:.2f} ns setup time: {reg - setup:.2f} ns", 1.75))
        for x, c, ls, lab, y in lines:
            ax.axvline(x, color=c, lw=1.2 if c == TEXT else 1, ls=ls, zorder=2)
            left = ls != "-" or (c == TEXT2)  # dashed and secondary labels go to the faster side
            ax.text(x - d if left else x + d, y, lab, color=c, fontsize=8.5, va="center", ha="left" if left else "right",
                    zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        ax.set_yticks([0, 1], ["zero-delay\n(control)", "SDF delays"], color=TEXT)
        ax.set_ylim(-0.5, 2.0)
        ax.invert_xaxis()
        ax.grid(axis="x", color=GRID, lw=0.8)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(colors=TEXT2, length=0)
        ax.set_title(NAMES.get(key, key), color=TEXT, fontsize=9.5, loc="left")
        print(f"{key}: {len(rows)} points, STA limit {sta:.3f} ns, reg-to-reg {reg:.3f} ns, setup {setup:.3f} ns")
    axes[-1].set_xlabel("clock period (ns); faster clocks to the right; each corner has its own scale", color=TEXT)
    fig.legend(loc="outside lower left", ncol=3, frameon=False, fontsize=9, handletextpad=0.3, columnspacing=1.2)
    fig.suptitle("gcd, 2.8 ns layout: timing simulation vs. static timing analysis at two corners",
                 color=TEXT, fontsize=10, x=0.01, ha="left")
    fig.savefig(out, dpi=170)
    print(f"-> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
