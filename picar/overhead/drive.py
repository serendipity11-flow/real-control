#!/usr/bin/env python3
"""Drive the car along a route with model-predictive control on the learned model.

  drive.py --goto 1.6 1.0                    drive to a point (several pairs = via points)
  drive.py --circle 0.4                      one lap of a circle of that radius, centred in the area
  drive.py --figure8 0.35
  drive.py --pursuit --goto 1.6 1.0          model-free pure pursuit, for comparison
  drive.py --goto 0.8 0.6 --obstacle 0.5 0.45 0.06
                                             keep clear of a round obstacle at x y with that radius (m);
                                             repeat --obstacle for more.  Needs the model (not --pursuit).
  drive.py --goto 0.8 0.6 --detect           find the obstacles in the camera image first

With obstacles, a --goto route is first planned round them (plan.py) and the MPC follows that
plan while keeping its own distance.  Every run writes, next to its log, a .json with the goal,
obstacles, planned route and result, and (real car) a top-down floor picture for report.py.
Add --sim to run against the simulator.  The car only drives forward.
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from control import BODY_OFFSETS, BODY_RADIUS, MPPI, Route, obstacle_gap, pursuit_steer, run_session
from model import load_model
from plan import plan_route

HERE = Path(__file__).resolve().parent


def make_route(args, area, pose):
    centre = ((area[0] + area[2]) / 2, (area[1] + area[3]) / 2)
    if args.goto:
        points = [pose[:2]] + [tuple(args.goto[i:i + 2]) for i in range(0, len(args.goto), 2)]
        blocked = False
        if args.obstacle:
            legs, heading = [], pose[2]
            for a, b in zip(points, points[1:]):
                leg, ok = plan_route((a[0], a[1], heading), b, args.obstacle, area, BODY_RADIUS + args.clearance,
                                     radius=args.turn_radius, body=BODY_OFFSETS)
                if not ok:
                    print(f"no drivable path to {b[0]:.2f} {b[1]:.2f} keeps the clearance")
                    blocked = True
                heading = math.atan2(leg[-1][1] - leg[-2][1], leg[-1][0] - leg[-2][0])
                legs.append(leg if not legs else leg[1:])
            points = np.vstack(legs)
        route = Route(points)
        route.blocked = blocked         # the run is refused: see route_policy
        return route
    if args.circle:
        # Start the lap at the point of the circle nearest the car, going the way it faces.
        a = math.atan2(pose[1] - centre[1], pose[0] - centre[0])
        tangent = a + math.pi / 2
        clockwise = math.cos(pose[2] - tangent) < 0
        lap = Route.circle(centre, args.circle, start_angle=a, turns=args.laps, clockwise=clockwise)
        return Route(np.vstack([pose[:2], lap.p]))
    eight = Route.figure8(centre, args.figure8)
    return Route(np.vstack([pose[:2], eight.p]))


def make_controller(args, area, model, route):
    # With a planned route the plan supplies the clearance asked for; the controller's own
    # obstacle term starts a little closer in, so that it does not fight the plan in a gap.
    planned = bool(args.goto and args.obstacle) and not getattr(route, "blocked", False)
    return MPPI(model, area, motor=(args.motor_min, args.motor_max), obstacles=args.obstacle,
                clearance=max(0.01, args.clearance - 0.02) if planned else args.clearance,
                planned=planned, particles=args.particles, risk=args.risk)


def route_policy(args, area, model, stats):
    state = dict(route=None, s=0.0, mppi=None)

    def policy(t, est):
        pose = est.pose
        if state["route"] is None:
            # Reuse the route planned for the preview if the car has not been moved since.
            seen = getattr(args, "planned", None)
            if seen is not None and math.dist(seen[0][:2], pose[:2]) < 0.015 and abs(seen[0][2] - pose[2]) < 0.05:
                state["route"], state["mppi"] = seen[1], seen[2]       # controller already warmed up
            else:
                state["route"] = make_route(args, area, pose)
                if model is not None:
                    state["mppi"] = make_controller(args, area, model, state["route"])
        route = state["route"]
        if getattr(route, "blocked", False):
            print("not driving: no route round the obstacles from here; move the car or an obstacle")
            return 0.0, 0.0, True
        state["s"] = route.project(pose[:2], state["s"])
        stats.append(float(np.linalg.norm(route.at(state["s"]) - np.array(pose[:2]))))
        if state["s"] >= route.length - args.tolerance:
            return 0.0, 0.0, True
        if obstacle_gap(pose, args.obstacle) < BODY_RADIUS - 0.02:
            print("stopped: the car is touching an obstacle")
            return 0.0, 0.0, True
        if model is None:
            steer = pursuit_steer(pose, route.at(state["s"] + 0.25), args.wheelbase, args.steer_sign)
            return steer, args.motor_min, False
        steer, motor = state["mppi"].control(pose, est.speed(), est.steering(model.delay),
                                             est.history(model.delay), route, state["s"])
        return steer, motor, False

    policy.state = state
    return policy


def look(rig, cal, args, log_path, model=None, scale=400, extent=(-0.15, -0.15, 1.15, 1.15)):
    """Before arming: find the car, optionally detect obstacles, show obstacles and the planned
    route on the preview, build and warm up the controller, and save a top-down picture of the
    floor.  Returns a description of that picture for the run record."""
    import cv2
    from obstacles import detect
    pose = frame = None
    for _ in range(45):
        _, p = rig.read()
        # copy: showing the frame draws the outline and the text into it
        pose, frame = (p or pose), (rig.frame.copy() if rig.frame is not None else frame)
        rig.show(("looking at the floor ...",))
    if args.detect and frame is not None:
        found = detect(frame, cal, pose)
        for x, y, r in found:
            print(f"obstacle found at x {x:.3f} y {y:.3f}, radius {r:.3f} m")
        if not found:
            print("no obstacles found")
        args.obstacle = list(args.obstacle) + found
    rig.obstacles = args.obstacle
    rig.note = f"obstacles: {len(args.obstacle)}" + (" (detected)" if args.detect else "")
    if pose is not None and args.goto:
        route = make_route(args, cal.area, pose)
        controller = None
        if model is not None:
            controller = make_controller(args, cal.area, model, route)
            controller.warm_up(pose, route)
        args.planned = (pose, route, controller)
        rig.path = route.p
        if getattr(args.planned[1], "blocked", False):
            rig.path, rig.note = None, rig.note + "  NO ROUTE from here: move the car or an obstacle"
    if frame is None:
        return None
    x0, y0, x1, y1 = extent                     # top-down: x to the right, y up
    to_picture = np.array([[scale, 0, -x0 * scale], [0, -scale, y1 * scale], [0, 0, 1.0]])
    top = cv2.warpPerspective(frame, to_picture @ np.asarray(cal.homography, dtype=np.float64),
                              (round((x1 - x0) * scale), round((y1 - y0) * scale)))
    picture = Path(log_path).with_suffix(".floor.jpg")
    cv2.imwrite(str(picture), top)
    return dict(file=picture.name, extent=list(extent))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    shape = parser.add_mutually_exclusive_group(required=True)
    shape.add_argument("--goto", type=float, nargs="+", metavar="X Y")
    shape.add_argument("--circle", type=float, metavar="RADIUS")
    shape.add_argument("--figure8", type=float, metavar="RADIUS")
    parser.add_argument("--laps", type=float, default=1.0)
    parser.add_argument("--model", default=str(HERE / "model.pt"))
    parser.add_argument("--particles", type=int, default=6,
                        help="NormFlowSDE model (.npz) only: sampled paths per candidate; 1 = its mean prediction")
    parser.add_argument("--risk", type=float, default=0.25,
                        help="NormFlowSDE model only: obstacle cost is averaged over this worst fraction of the sampled paths")
    parser.add_argument("--pursuit", action="store_true", help="ignore the model; pure pursuit at --motor-min")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--port", type=int, default=5601)
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument("--motor-min", type=float, default=8.0)
    parser.add_argument("--motor-max", type=float, default=12.0)
    parser.add_argument("--obstacle", type=float, nargs=3, action="append", default=[], metavar=("X", "Y", "RADIUS"),
                        help="round obstacle to keep clear of, in floor metres; may be repeated")
    parser.add_argument("--detect", action="store_true", help="find obstacles in the camera image before the run")
    parser.add_argument("--turn-radius", type=float, default=0.37,
                        help="tightest turn the planned route may contain (m); the car manages about 0.33")
    parser.add_argument("--clearance", type=float, default=0.05, help="room to keep beyond touching (m)")
    parser.add_argument("--tolerance", type=float, default=0.04, help="stop this far before the route's end (m)")
    parser.add_argument("--steer-sign", type=float, default=-1.0, choices=(-1.0, 1.0))
    parser.add_argument("--wheelbase", type=float, default=0.10)
    parser.add_argument("--out", default=str(HERE / "data"))
    args = parser.parse_args()
    if args.goto and len(args.goto) % 2:
        parser.error("--goto takes x y pairs")
    if args.obstacle and args.pursuit:
        parser.error("--obstacle needs the model; pure pursuit does not avoid anything")
    for i in range(0, len(args.goto or []), 2):
        if obstacle_gap((args.goto[i], args.goto[i + 1], 0.0), args.obstacle, body=(0.0,)) < BODY_RADIUS + args.clearance:
            parser.error(f"--goto point {args.goto[i]} {args.goto[i + 1]} is inside or too close to an obstacle")
    model = None if args.pursuit else load_model(args.model)
    if model is not None:
        print("model: " + model.describe() + ("" if getattr(model, "use_residual", True) else "  [no network residual]"))
    if args.sim:
        from rig import SimRig
        area, rig = [0.0, 0.0, 2.4, 1.6], SimRig(start=(0.5, 0.5, 0.3), seed=1)
    else:
        from rig import RealRig
        from tracker import Calibration
        cal = Calibration.load()
        if cal.bearing_offset_deg is None:
            raise SystemExit("run calibrate.py floor and calibrate.py car first")
        area, rig = cal.area, RealRig(cal, port=args.port)
    stats = []
    name = f"{'sim-' if args.sim else ''}drive-{time.strftime('%Y%m%d-%H%M%S')}.csv"
    floor = None
    policy = route_policy(args, area, model, stats)
    try:
        if not args.sim:
            floor = look(rig, cal, args, Path(args.out) / name, model)
        result = run_session(rig, policy, area, Path(args.out) / name, args.seconds, confirm=not args.sim)
    finally:
        rig.close()
    print(f"{name}: {result}")
    link_gap = None if args.sim else round(rig.link.worst_gap_ms)
    if link_gap is not None:
        print(f"link: longest wait for the car's next status while armed {link_gap} ms (it sends one every 50-70 ms)")
    if stats:
        print(f"distance from route: mean {np.mean(stats) * 100:.1f} cm, max {np.max(stats) * 100:.1f} cm")
    route = policy.state["route"]
    record = dict(result=result, goto=args.goto, circle=args.circle, figure8=args.figure8, area=list(area),
                  obstacles=[list(o) for o in args.obstacle], clearance=args.clearance, body_radius=BODY_RADIUS, body_offsets=list(BODY_OFFSETS),
                  route=None if route is None else np.round(route.p, 4).tolist(),
                  controller="pursuit" if model is None else "mpc", model=None if model is None else model.describe(),
                  floor=floor, link_worst_gap_ms=link_gap,
                  particles=args.particles if getattr(model, "stochastic", False) else None,
                  risk=args.risk if getattr(model, "stochastic", False) else None)
    (Path(args.out) / name).with_suffix(".json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
