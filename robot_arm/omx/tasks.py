"""Task-level commands on the OpenManipulator-X (all logged like recordings).

    python -m omx.tasks calibrate-gripper [--open-direction 1|-1]
    python -m omx.tasks goto  X Y Z [--pitch 1.57]
    python -m omx.tasks square [--z 0.08] [--size 0.06] [--centre 0.18 0]
    python -m omx.tasks pick-place --pick X Y --place X Y [--z-grasp 0.02] [--z-above 0.08]
                                   [--pitch 1.57] [--current 0.25]
    python -m omx.tasks wipe --z Z [--pattern zigzag|m|circle] [--centre 0.16 0] [--size 0.06 0.10]
                         [--spacing 0.02] [--loops 1] [--speed 0.03] [--squeeze 0.25] [--max-current 1.2]
Common: --dry-run (simulated arm, no hardware), --no-camera, --yes (no 'go' prompt), --tag.
Coordinates: metres in the base frame (x forward, y left, z up from the plate);
pitch: tool angle below horizontal [rad], 1.57 = gripper pointing straight down.
"""
from __future__ import annotations

import argparse

import numpy as np

from .kinematics import IKError
from .record import SafetyAbort
from .session import Robot
from .trajectories import smoothstep


def pick_place(rob: Robot, pick, place, z_grasp, z_above, pitch, current) -> bool:
    rob.gripper_open()
    rob.move_to([*pick, z_above], pitch)
    rob.move_line([*pick, z_grasp], pitch)
    res = rob.gripper_close(current)
    print(f"  grasp: {res}")
    rob.move_line([*pick, z_above], pitch)
    if res["grasped"] is False:
        print("  nothing grasped - aborting the place")
        rob.gripper_open()
        return False
    rob.move_to([*place, z_above], pitch)
    rob.move_line([*place, z_grasp + 0.005], pitch)
    rob.gripper_open()
    rob.move_line([*place, z_above], pitch)
    return True


def wipe_waypoints(centre, size, pattern, spacing, loops) -> np.ndarray:
    """(N, 2) xy points of the wiping path. zigzag: lines along y, stepping in x by `spacing`,
    `loops` = forward/back passes. m: strokes towards / away from the base (an M), stepping
    in y by `spacing`. circle: returns the circle start only (see wipe)."""
    cx, cy = centre
    hx, hy = size[0] / 2, size[1] / 2
    if pattern == "circle":
        return np.array([[cx + min(hx, hy), cy]])
    if pattern == "m":            # M / triangle wave: strokes forward-back (radial), stepping in y
        ys = np.linspace(cy - hy, cy + hy, max(2, int(round(2 * hy / spacing)) + 1))
        one = np.column_stack([np.where(np.arange(len(ys)) % 2 == 0, cx - hx, cx + hx), ys])
        path = [one]
        for k in range(1, loops):
            path.append(one[::-1][1:] if k % 2 else one[1:])
        return np.vstack(path)
    xs = np.linspace(cx - hx, cx + hx, max(2, int(round(2 * hx / spacing)) + 1))
    pts = []
    for i, x in enumerate(xs):
        ys = (cy - hy, cy + hy) if i % 2 == 0 else (cy + hy, cy - hy)
        pts += [(x, ys[0]), (x, ys[1])]
    one = np.array(pts)
    path = [one]
    for k in range(1, loops):
        path.append(one[::-1][1:] if k % 2 else one[1:])   # back and forth, no repeated point
    return np.vstack(path)


def sponge_on_plate(rob: Robot, centre, size, pattern, spacing, loops, sponge, pitch) -> None:
    """Raise IKError unless the sponge footprint stays on the plate along the whole path.

    sponge = (front, back, width) [m]: the sponge outline on the plate, measured from the point
    below the gripper centre: reach away from / towards the base (radially, the arm's yaw
    direction) and the full width across. E.g. held flat below a down-pointing gripper:
    (L/2, L/2, W); sticking forward out of a horizontal gripper: (overhang, behind, W)."""
    plate = rob.cfg.get("plate")
    if not plate:
        return
    front, back, width = sponge
    c = 1.0
    wp = wipe_waypoints(centre, size, pattern, spacing, loops)
    if pattern == "circle":
        r = min(size) / 2
        a = np.linspace(0, 2 * np.pi, 200)
        xy = np.column_stack([centre[0] + r * np.cos(a), centre[1] + r * np.sin(a)])
    else:
        xy = np.vstack([np.linspace(p, q, 20) for p, q in zip(wp[:-1], wp[1:])])
    for x, y in xy:
        h = np.array([x, y]) / np.hypot(x, y)            # tool direction on the plate
        s = np.array([-h[1], h[0]])
        for a_, b_ in ((front * c, width / 2), (front * c, -width / 2),
                       (-back * c, width / 2), (-back * c, -width / 2)):
            px, py = np.array([x, y]) + a_ * h + b_ * s
            if not (plate["x"][0] <= px <= plate["x"][1] and plate["y"][0] <= py <= plate["y"][1]):
                raise IKError(f"sponge leaves the plate: corner ({px:.3f}, {py:.3f}) with the gripper "
                              f"centre at ({x:.3f}, {y:.3f}); plate x {plate['x']}, y {plate['y']}")


def wipe(rob: Robot, centre, size, z, z_above, pitch, pattern, spacing, loops, speed,
         squeeze, max_current, sponge=None, label: str = "") -> bool:
    """Sweep the held sponge over a rectangle (zigzag) or a circle at gripper-centre height z.
    `label` prefixes the seg names (e.g. 'r03_' -> r03_above, r03_wipe, ...)."""
    if sponge is not None:
        sponge_on_plate(rob, centre, size, pattern, spacing, loops, sponge, pitch)
    rob._event("wipe", label=label, centre=list(centre), size=list(size), z=z, z_above=z_above, pitch=pitch,
               pattern=pattern, spacing=spacing, loops=loops, speed=speed, max_current=max_current,
               sponge=None if sponge is None else list(sponge))
    if squeeze > 0:
        res = rob.gripper_close(squeeze)
        print(f"  sponge grip: {res}")
        if res["grasped"] is False:
            print("  gripper closed fully - no sponge in hand? aborting")
            return False
    wp = wipe_waypoints(centre, size, pattern, spacing, loops)
    rob.move_to([*wp[0], z_above], pitch, seg=f"{label}approach")
    rob.hold(0.5, f"{label}above")                 # free-air reference for the contact currents
    s = rob.cfg["safety"]
    old_cur = s["max_current_A"]
    s["max_current_A"] = max_current          # contact: abort early if pressing too hard
    try:
        rob.move_line([*wp[0], z], pitch, T=max(1.0, 1.875 * (z_above - z) / 0.03), seg=f"{label}wipe_down")
        if pattern != "circle":
            for xy in wp[1:]:
                d = np.linalg.norm(xy - rob.kin.fk(rob.q_cmd)[:2])
                rob.move_line([*xy, z], pitch, T=max(0.5, 1.875 * d / speed), seg=f"{label}wipe")
        else:
            cx, cy = centre
            r = min(size) / 2
            T = 1.875 * 2 * np.pi * r * loops / speed      # smoothstep peak speed = `speed`
            u = smoothstep(np.arange(1, int(np.ceil(T / rob.dt)) + 1) * rob.dt / T)
            th = 2 * np.pi * loops * u
            Q, q1 = np.empty((len(th), 4)), rob.q_cmd[0]
            for k, a in enumerate(th):
                Q[k] = rob.kin.ik(cx + r * np.cos(a), cy + r * np.sin(a), z, pitch, q1_ref=q1)
                q1 = Q[k, 0]
            rob._event("wipe_circle", centre=list(centre), r=r, loops=loops, T=T)
            rob.follow(Q, seg=f"{label}wipe")
        print(f"  wiped; final pose {np.round(rob.pose(), 4)}")
    finally:
        s["max_current_A"] = old_cur
    rob.move_line([*rob.kin.fk(rob.q_cmd)[:2], z_above], pitch, seg=f"{label}wipe_up")
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate-gripper")
    c.add_argument("--open-direction", type=int, default=None, choices=[1, -1],
                   help="override config gripper.open_direction")
    g = sub.add_parser("goto")
    g.add_argument("xyz", type=float, nargs=3)
    g.add_argument("--pitch", type=float, default=1.57)
    g.add_argument("--hold", type=float, default=2.0)
    s = sub.add_parser("square")
    s.add_argument("--z", type=float, default=0.08)
    s.add_argument("--size", type=float, default=0.06)
    s.add_argument("--centre", type=float, nargs=2, default=[0.18, 0.0])
    s.add_argument("--pitch", type=float, default=1.57)
    p = sub.add_parser("pick-place")
    p.add_argument("--pick", type=float, nargs=2, required=True)
    p.add_argument("--place", type=float, nargs=2, required=True)
    p.add_argument("--z-grasp", type=float, default=0.02)
    p.add_argument("--z-above", type=float, default=0.08)
    p.add_argument("--pitch", type=float, default=1.57)
    p.add_argument("--current", type=float, default=None, help="grasp current cap [A]")
    w = sub.add_parser("wipe", help="sweep a sponge held in the gripper over the plate")
    w.add_argument("--z", type=float, required=True,
                   help="gripper-centre height while wiping [m]; the sponge reaches below it")
    w.add_argument("--z-above", type=float, default=0.08)
    w.add_argument("--centre", type=float, nargs=2, default=[0.16, 0.0])
    w.add_argument("--size", type=float, nargs=2, default=[0.06, 0.10], help="x and y extent [m]")
    w.add_argument("--pattern", choices=["zigzag", "m", "circle"], default="zigzag",
                   help="zigzag: sideways lines; m: forward-back strokes (M shape); circle")
    w.add_argument("--spacing", type=float, default=0.02, help="zigzag line spacing [m]")
    w.add_argument("--loops", type=int, default=1, help="zigzag passes / circle turns")
    w.add_argument("--speed", type=float, default=0.03, help="peak wiping speed [m/s]")
    w.add_argument("--pitch", type=float, default=1.57)
    w.add_argument("--squeeze", type=float, default=0.25,
                   help="close on the sponge with this current cap [A] first; 0 = keep the opening")
    w.add_argument("--max-current", type=float, default=1.2,
                   help="abort if any motor exceeds this while in contact [A] (free motion < 0.6 A)")
    w.add_argument("--sponge", type=float, nargs=3, default=[0.05, 0.05, 0.10],
                   metavar=("FRONT", "BACK", "WIDTH"),
                   help="sponge outline on the plate around the gripper centre: radial reach "
                        "outwards / inwards and full width [m]; must stay on config plate")
    for sp in (c, g, s, p, w):
        sp.add_argument("--dry-run", action="store_true")
        sp.add_argument("--no-camera", action="store_true")
        sp.add_argument("--yes", action="store_true")
        sp.add_argument("--tag", default=None)
    a = ap.parse_args(argv)

    def run(rob: Robot):
        if a.cmd == "calibrate-gripper":
            res = rob.gripper_calibrate(a.open_direction)
            print(f"  calibration: {res}")
        elif a.cmd == "goto":
            rob.move_to(a.xyz, a.pitch)
            rob.hold(a.hold)
            print(f"  target {np.round([*a.xyz, a.pitch], 4)}  measured {np.round(rob.pose(), 4)}")
        elif a.cmd == "square":
            cx, cy, h = *a.centre, a.size / 2
            corners = [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h), (cx - h, cy - h)]
            rob.move_to([*corners[0], a.z], a.pitch)
            for xy in corners[1:]:
                rob.move_line([*xy, a.z], a.pitch)
                rob.hold(0.3)
                print(f"  corner {np.round([*xy, a.z], 3)}  measured {np.round(rob.pose()[:3], 4)}")
        elif a.cmd == "pick-place":
            pick_place(rob, a.pick, a.place, a.z_grasp, a.z_above, a.pitch, a.current)
        elif a.cmd == "wipe":
            wipe(rob, a.centre, a.size, a.z, a.z_above, a.pitch, a.pattern, a.spacing, a.loops,
                 a.speed, a.squeeze, a.max_current, a.sponge)

    try:
        if a.dry_run:
            with Robot(tag="dry", dry_run=True) as rob:
                run(rob)
            print("dry run: all motions planned and checked OK")
            return 0
        if not a.yes and input("The arm will MOVE. Clear the workspace. Type 'go': ").strip() != "go":
            return 1
        with Robot(tag=a.tag or a.cmd, camera=not a.no_camera) as rob:
            run(rob)
        return 0
    except IKError as ex:   # refused while planning; on hardware the arm has returned to rest
        print(f"REFUSED: {ex}")
        return 2
    except SafetyAbort as ex:   # the arm has returned to rest
        print(f"ABORTED: {ex}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
