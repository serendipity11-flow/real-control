"""Print the statistics used in the report: paired comparisons, force by phase and failure analysis."""

from __future__ import annotations

import csv
from math import comb
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
CONTROLLERS = ("impedance", "position")


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar test for paired success/failure outcomes."""
    n, k = only_a + only_b, min(only_a, only_b)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def bootstrap_median(values: np.ndarray, samples: int = 10000) -> tuple[float, float, float]:
    """Median with a 95 % percentile bootstrap interval."""
    draws = np.random.default_rng(0).choice(values, (samples, len(values)))
    low, high = np.percentile(np.median(draws, axis=1), [2.5, 97.5])
    return float(np.median(values)), float(low), float(high)


def main() -> None:
    with (RESULTS / "episodes.csv").open() as file:
        rows = {(r["controller"], r["clearance_mm"], int(r["seed"])): r for r in csv.DictReader(file)}
    clearances = sorted({key[1] for key in rows}, key=float)
    seeds = sorted({key[2] for key in rows})

    print("Paired comparison on the same holes")
    for c in clearances:
        a, b = ([rows[name, c, s] for s in seeds] for name in CONTROLLERS)
        ok_a, ok_b = (np.array([r["success"] == "True" for r in x]) for x in (a, b))
        peak_a, peak_b = (np.array([float(r["peak_contact_force"]) for r in x]) for x in (a, b))
        touched = (peak_a > 0) & (peak_b > 0)
        only_a, only_b = int((ok_a & ~ok_b).sum()), int((ok_b & ~ok_a).sum())
        median, low, high = bootstrap_median(peak_b[touched] - peak_a[touched])
        print(f"  {c} mm: both {int((ok_a & ok_b).sum())}, only impedance {only_a}, only position {only_b}, "
              f"McNemar p = {mcnemar_exact(only_a, only_b):.2g}; position minus impedance peak force "
              f"{median:.1f} N [{low:.1f}, {high:.1f}], impedance lower in {int((peak_a < peak_b)[touched].sum())}"
              f"/{int(touched.sum())}")
        both = ok_a & ok_b
        time_a, time_b = (np.array([float(r["insertion_time"]) for r in x])[both] for x in (a, b))
        print(f"      both successful: median time {np.median(time_a):.1f} s vs {np.median(time_b):.1f} s")

    print("Contact force by phase (median over episodes)")
    for name in CONTROLLERS:
        for c in clearances:
            impact, search, p95, insert = [], [], [], []
            for s in seeds:
                log = np.load(RESULTS / "logs" / f"{name}_{c}mm_seed{s:03d}.npz")
                force, phase = np.linalg.norm(log["contact_force"], axis=1), log["phase"]
                start = np.flatnonzero(phase == 2)
                if len(start):
                    impact.append(force[max(start[0] - 50, 0):start[0] + 50].max())
                    later = force[start[0] + 50:][phase[start[0] + 50:] == 2]
                    if len(later):
                        search.append(later.mean())
                        p95.append(np.percentile(later, 95))
                if (phase == 3).any():
                    insert.append(force[phase == 3].max())
            print(f"  {name:9} {c} mm: first contact {np.median(impact):.1f} N, search mean {np.median(search):.1f} N, "
                  f"search 95th percentile {np.median(p95):.1f} N, insertion peak {np.median(insert):.1f} N "
                  f"(n = {len(insert)})")

    print("Success at 0.2 mm by hole error")
    for name in CONTROLLERS:
        group = [rows[name, "0.2", s] for s in seeds]
        ok = np.array([r["success"] == "True" for r in group])
        offset = np.array([np.hypot(float(r["hole_dx_mm"]), float(r["hole_dy_mm"])) for r in group])
        yaw = np.abs([float(r["hole_yaw_deg"]) for r in group])
        for label, value, edges in (("offset mm", offset, (0, 1, 2, 3)), ("|yaw| deg", yaw, (0, 1, 2))):
            for low, high in zip(edges[:-1], edges[1:]):
                mask = (value >= low) & (value < high)
                print(f"  {name:9} {label} {low}-{high}: {int(ok[mask].sum())}/{int(mask.sum())}")
        times = [float(r["insertion_time"]) for r in group if r["success"] == "True"]
        print(f"  {name:9} inserted within 15/30/45/60 s:", [int(np.sum(np.array(times) <= t)) for t in (15, 30, 45, 60)])


if __name__ == "__main__":
    main()
