#!/usr/bin/env python3
"""Short direction check, only with every wheel supported off the floor."""
import argparse
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from configuration import load_config
from hardware import Hardware


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "avoidance.json"))
    parser.add_argument("--wheels-raised", action="store_true")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    if not args.mock and not args.wheels_raised:
        parser.error("support all wheels off the floor and pass --wheels-raised")
    config = load_config(args.config)
    config.update(mode="drive", motor_limit=10, steering_limit_deg=20)

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    hardware = None
    try:
        hardware = Hardware(config, mock=args.mock)
        print("Motors stopped. Check steering from the car's forward-facing perspective.", flush=True)
        for name, angle in (("RIGHT", 20), ("LEFT", -20), ("CENTRE", 0)):
            hardware.apply(angle * config["steering_sign"], 0)
            print(f"Steering {name}; drive motors ZERO", flush=True)
            time.sleep(3 if angle else 2)
        print("Forward wheel pulse: command 10 for 0.30 seconds; all wheels must be raised.", flush=True)
        hardware.apply(0, 10)
        time.sleep(0.30)
        hardware.apply(0, 0)
        print("Direction check complete: motor ZERO, steering CENTRE.", flush=True)
        return 0
    except KeyboardInterrupt:
        print("Direction check interrupted; stopping.", flush=True)
        return 130
    finally:
        if hardware is not None:
            try:
                hardware.apply(0, 0)
            finally:
                hardware.close()


if __name__ == "__main__":
    raise SystemExit(main())
