#!/usr/bin/env python3
"""Collect driving data for the model: the car wanders inside the area.

It chases random waypoints by pure pursuit (so it stays inside), with random
steering offsets, open-loop steering holds, speed changes and short coasts on
top (so the data covers the whole input range).  One supervised run per call.

  collect.py --sim --runs 8                 simulated car
  collect.py --seconds 30                   real car (Pi daemon + SSH tunnel running)
"""
import argparse
import math
from pathlib import Path
import time

import numpy as np

from control import inside, pursuit_steer, run_session

HERE = Path(__file__).resolve().parent


def excitation_policy(area, rng, motors, wheelbase=0.10, steer_sign=-1.0, limit=25.0, margin=0.3):
    x0, y0, x1, y1 = area
    centre = ((x0 + x1) / 2, (y0 + y1) / 2)
    s = dict(target=None, target_until=0.0, offset=0.0, hold=None, steer_until=0.0,
             motor=float(motors[0]), motor_until=0.0, coast_until=-1.0)

    def new_target(pose):
        best = None
        for _ in range(20):
            p = (rng.uniform(x0 + margin + 0.1, x1 - margin - 0.1), rng.uniform(y0 + margin + 0.1, y1 - margin - 0.1))
            d = math.hypot(p[0] - pose[0], p[1] - pose[1])
            bearing = abs((math.atan2(p[1] - pose[1], p[0] - pose[0]) - pose[2] + math.pi) % (2 * math.pi) - math.pi)
            score = bearing + (2.0 if d < 0.4 else 0.0)
            if best is None or score < best[0]:
                best = (score, p)
            if score < math.radians(70):
                break
        return best[1]

    def policy(t, est):
        pose = est.pose
        # Judge by where the car is about to be: it needs room to turn round.
        ahead = (pose[0] + 0.3 * math.cos(pose[2]), pose[1] + 0.3 * math.sin(pose[2]))
        safe = inside(area, pose, margin / 2) and inside(area, ahead, margin / 2)
        deep = inside(area, pose, margin) and inside(area, ahead, margin)
        if not safe:
            s["target"], s["target_until"] = centre, t + 1.0
        elif s["target"] is None or t > s["target_until"] or math.dist(pose[:2], s["target"]) < 0.15:
            s["target"], s["target_until"] = new_target(pose), t + 8.0
        if t >= s["steer_until"]:
            kind = rng.random()
            s["hold"] = rng.uniform(-limit, limit) if kind < 0.3 else None      # open-loop steering step
            s["offset"] = rng.uniform(-12, 12) if 0.3 <= kind < 0.8 else 0.0
            s["steer_until"] = t + rng.uniform(0.4, 1.2)
        if t >= s["motor_until"]:
            s["motor"] = float(rng.choice(motors))
            s["motor_until"] = t + rng.uniform(1.0, 3.0)
            if rng.random() < 0.15:
                s["coast_until"] = t + rng.uniform(0.4, 0.8)
        steer = pursuit_steer(pose, s["target"], wheelbase, steer_sign, limit)
        if deep and s["hold"] is not None:
            steer = s["hold"]
        elif safe:
            steer += s["offset"]
        motor = 0.0 if (t < s["coast_until"] and deep) else s["motor"]
        return float(np.clip(steer, -limit, limit)), motor, False

    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--port", type=int, default=5601, help="local end of the SSH tunnel to the Pi daemon")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--runs", type=int, default=1, help="simulation only")
    parser.add_argument("--motors", type=float, nargs="+", default=[8.0, 10.0, 12.0])
    parser.add_argument("--steer-sign", type=float, default=-1.0, choices=(-1.0, 1.0),
                        help="-1: positive steering command turns the car right (clockwise from above)")
    parser.add_argument("--wheelbase", type=float, default=0.10)
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument("--out", default=str(HERE / "data"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--wait", type=float, default=120.0, help="how long to wait for SPACE before giving up (s)")
    parser.add_argument("--restart-on-latch", action="store_true",
                        help="return overhead_car_latched when the car side is latched off, so a wrapper can restart it")
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else int(time.time())
    for run in range(args.runs if args.sim else 1):
        rng = np.random.default_rng(seed + run)
        if args.sim:
            from rig import SimRig
            area = [0.0, 0.0, 2.4, 1.6]
            rig = SimRig(start=(rng.uniform(0.7, 1.7), rng.uniform(0.6, 1.0), rng.uniform(-math.pi, math.pi)),
                         seed=seed + run)
            name = f"sim-{seed + run}.csv"
        else:
            from rig import RealRig
            from tracker import Calibration
            cal = Calibration.load()
            if cal.bearing_offset_deg is None:
                raise SystemExit("run calibrate.py floor and calibrate.py car first")
            area, rig = cal.area, RealRig(cal, port=args.port)
            name = f"run-{time.strftime('%Y%m%d-%H%M%S')}.csv"
        try:
            policy = excitation_policy(area, rng, args.motors, args.wheelbase, args.steer_sign, margin=args.margin)
            result = run_session(rig, policy, area, Path(args.out) / name, args.seconds, confirm=not args.sim,
                                 wait_s=args.wait, restart_on_latch=args.restart_on_latch)
        finally:
            rig.close()
        print(f"{name}: {result}")


if __name__ == "__main__":
    main()
