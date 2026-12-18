"""Run N randomized episodes per controller and clearance.

Writes results/episodes.csv (one row per episode), results/summary.csv and one .npz log per episode.
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# The matrices are tiny: one BLAS thread per worker is fastest. Must be set before numpy is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from src.config import Config  # noqa: E402
from src.episode import EpisodeResult, run_episode  # noqa: E402
from src.randomization import sample_episode  # noqa: E402

Job = tuple[str, float, int, Path | None]


def run_job(job: Job) -> EpisodeResult:
    controller, clearance, seed, log_dir = job
    config = Config()
    log = log_dir / f"{controller}_{clearance * 1e3:.1f}mm_seed{seed:03d}.npz" if log_dir else None
    return run_episode(config, controller, sample_episode(config, seed, clearance), log)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % confidence interval of a success rate."""
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(centre - half), float(centre + half)


def summarize(results: list[EpisodeResult]) -> list[dict]:
    rows = []
    for controller, clearance in dict.fromkeys((r.controller, r.clearance_mm) for r in results):
        group = [r for r in results if (r.controller, r.clearance_mm) == (controller, clearance)]
        successes = [r for r in group if r.success]
        low, high = wilson_interval(len(successes), len(group))
        reasons = [r.failure_reason for r in group if not r.success]
        rows.append({
            "controller": controller,
            "clearance_mm": clearance,
            "episodes": len(group),
            "successes": len(successes),
            "success_rate": round(len(successes) / len(group), 3),
            "ci95_low": round(low, 3),
            "ci95_high": round(high, 3),
            "median_insertion_time_s": round(float(np.median([r.insertion_time for r in successes])), 2)
            if successes else "",
            "median_peak_contact_force_N": round(float(np.median([r.peak_contact_force for r in group])), 1),
            "max_peak_contact_force_N": round(max(r.peak_contact_force for r in group), 1),
            "median_mean_contact_force_N": round(float(np.median([r.mean_contact_force for r in group])), 1),
            "max_penetration_mm": round(max(r.max_penetration_mm for r in group), 3),
            "failures": "; ".join(f"{reason}: {reasons.count(reason)}" for reason in sorted(set(reasons))),
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    defaults = Config().evaluation
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=defaults.episodes)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--no-logs", action="store_true", help="skip the per-episode .npz logs")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    log_dir = None if args.no_logs else args.output / "logs"
    jobs: list[Job] = [
        (controller, clearance, defaults.base_seed + i, log_dir)
        for controller in defaults.controllers
        for clearance in defaults.clearances
        for i in range(args.episodes)
    ]
    print(f"{len(jobs)} episodes, {args.workers} workers, mujoco {mujoco.__version__}, {platform.platform()}")

    results: list[EpisodeResult] = []
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(run_job, jobs):
            results.append(result)
            outcome = "ok" if result.success else result.failure_reason
            print(f"[{len(results):3}/{len(jobs)}] {result.controller:9} {result.clearance_mm:.1f} mm "
                  f"seed {result.seed:3}  {outcome}", flush=True)

    write_csv(args.output / "episodes.csv", [asdict(r) for r in results])
    summary = summarize(results)
    write_csv(args.output / "summary.csv", summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
