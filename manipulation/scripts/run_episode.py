"""Run one randomized episode and print the result; optionally save a video and the log.

Example: python scripts/run_episode.py --controller impedance --clearance-mm 0.5 --seed 3 --video results/videos/a.mp4
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config  # noqa: E402
from src.episode import run_episode  # noqa: E402
from src.randomization import sample_episode  # noqa: E402


def main() -> None:
    config = Config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", choices=config.evaluation.controllers, default="impedance")
    parser.add_argument("--clearance-mm", type=float, default=config.scene.clearance * 1e3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--video", type=Path, help="write an .mp4 here")
    parser.add_argument("--camera", choices=("close", "wide"), default="close")
    parser.add_argument("--log", type=Path, help="write the .npz time series here")
    args = parser.parse_args()

    recorder = None
    if args.video:
        from src.video import VideoRecorder  # imported late: needs an OpenGL context

        title = f"{args.controller} control, {args.clearance_mm:g} mm clearance, seed {args.seed}"
        recorder = VideoRecorder(args.video, title, args.camera)
    parameters = sample_episode(config, args.seed, args.clearance_mm * 1e-3)
    result = run_episode(
        config, args.controller, parameters, args.log, on_step=recorder.on_step if recorder else None
    )
    if recorder:
        recorder.close()
    for key, value in asdict(result).items():
        print(f"{key:20} {value:.3f}" if isinstance(value, float) else f"{key:20} {value}")


if __name__ == "__main__":
    main()
