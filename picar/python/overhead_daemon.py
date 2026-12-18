#!/usr/bin/env python3
"""Hardware daemon for an external overhead-camera controller (see OVERHEAD.md)."""
import argparse
from pathlib import Path

from configuration import load_config
from daemon import run
from overhead_safety import OverheadSafety, validate_overhead
from protocol import finite_number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "overhead.json"))
    parser.add_argument("--socket", dest="socket_path")
    parser.add_argument("--log-dir")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--hardware-ready", action="store_true",
                        help="acknowledge clear floor, reachable power switch, and startup servo centring")
    parser.add_argument("--duration", type=float)
    args = parser.parse_args(argv)
    if not args.mock and not args.hardware_ready:
        parser.error("real hardware initializes servos; prepare the car and pass --hardware-ready")
    if args.duration is not None and (not finite_number(args.duration) or args.duration <= 0):
        parser.error("--duration must be positive and finite")
    try:
        config = load_config(args.config, socket_path=args.socket_path,
                             log_dir=args.log_dir, no_preview=args.no_preview)
        validate_overhead(config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    # Keep the shared distance reader's sticky raw-stop event and the hardware
    # adapter's absolute limits consistent with the independent gate.
    config.update(stop_distance_cm=config["overhead_stop_cm"],
                  motor_limit=config["overhead_motor_limit"],
                  steering_limit_deg=config["overhead_steering_deg"])
    return run(config, mock=args.mock, duration=args.duration, safety_factory=OverheadSafety)


if __name__ == "__main__":
    raise SystemExit(main())
