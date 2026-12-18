"""Camera-to-plate calibration with the arm as the reference.

    python -m omx.camcal capture [--yes]        gripper (pointing down) visits known xy points,
                                                one camera frame per point -> data/<run>/cal_*.jpg
    python -m omx.camcal fit <run> <pixels.json>  pixels.json = {"cal_0": [u, v], ...}
                                                -> config/camera_plate.yaml (homography px -> m)

The homography maps image pixels to (x, y) in the robot base frame on the plane at the
calibration height; for objects lying on the plate the parallax error is small for a camera
mounted high above the plate (re-run after moving the camera).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from .arm import ROOT

CAL_FILE = ROOT / "config" / "camera_plate.yaml"
POINTS = [(0.12, -0.08), (0.20, -0.08), (0.20, 0.08), (0.12, 0.08), (0.17, 0.0)]
Z_CAL = 0.04


PLAN2 = {   # (z, points) - chosen outside the sponge keep-out (2026-11-18 layout)
    0.04: [(0.12, 0.10), (0.20, 0.10), (0.21, 0.05), (0.11, 0.05), (0.08, -0.10)],
    0.09: [(0.12, 0.08), (0.19, 0.08), (0.19, 0.045), (0.14, 0.05), (0.08, -0.10)],
}
PLAN_WIDE = {  # empty plate: spread over the whole workspace (better conditioned camera fit)
    0.04: [(0.12, 0.10), (0.21, 0.06), (0.21, -0.06), (0.12, -0.10), (0.17, 0.0), (0.10, 0.0)],
    0.09: [(0.12, 0.09), (0.19, 0.06), (0.19, -0.06), (0.12, -0.09), (0.15, 0.0)],
}
APPROACH_Z = 0.07


def capture2(yes: bool, obstacles: list[dict], dry: bool = False, plan: dict | None = None) -> int:
    """Both calibration heights in one session, gripper closed, keep-out boxes respected."""
    import cv2
    from .kinematics import IKError
    from .session import Robot
    if not dry and not yes and input("The arm will MOVE. Type 'go': ").strip() != "go":
        return 1
    with Robot(tag="camcal2", dry_run=dry) as rob:
        for o in obstacles:
            rob.add_obstacle(**o)
        rob.gripper_close(current_A=0.15)
        poses = {}
        for z, pts in (plan or PLAN2).items():
            for k, (x, y) in enumerate(pts):
                name = f"z{int(round(z * 100)):02d}_{k}"
                above = max(z, APPROACH_Z)
                try:
                    rob.move_to([x, y, above], 1.57)
                except IKError as ex:
                    if "keep-out" not in str(ex):
                        raise
                    print("    direct transit blocked by keep-out -> crossing at 9.5 cm")
                    p = rob.pose() if rob.dry else rob.kin.fk(rob.q_cmd)
                    rob.move_line([p[0], p[1], 0.095], 1.57)
                    rob.move_to([x, y, 0.095], 1.57)
                    rob.move_line([x, y, above], 1.57)
                if above > z:
                    rob.move_line([x, y, z], 1.57)
                rob.hold(1.0, "camcal_snap")
                if not dry:
                    cv2.imwrite(str(rob.out / f"cal_{name}.jpg"), rob.cam.last_frame)
                poses[name] = (rob.pose().round(4).tolist() if not dry else [x, y, z, 1.57])
                print(f"  {name}: target ({x}, {y}, {z})  measured {poses[name]}", flush=True)
                if above > z:
                    rob.move_line([x, y, above], 1.57)
        if not dry:
            (rob.out / "cal_poses.json").write_text(json.dumps(poses, indent=1))
    return 0


def capture(yes: bool, z: float = Z_CAL) -> int:
    import cv2
    from .session import Robot
    if not yes and input("The arm will MOVE. Type 'go': ").strip() != "go":
        return 1
    with Robot(tag=f"camcal_z{int(round(z * 100))}") as rob:
        rob.gripper_open()
        poses = {}
        for k, (x, y) in enumerate(POINTS):
            rob.move_to([x, y, z + 0.04], 1.57)
            rob.move_line([x, y, z], 1.57)
            rob.hold(1.0, "camcal_snap")
            cv2.imwrite(str(rob.out / f"cal_{k}.jpg"), rob.cam.last_frame)
            poses[f"cal_{k}"] = rob.pose().round(4).tolist()
            print(f"  cal_{k}: target ({x}, {y}, {z})  measured {poses[f'cal_{k}']}")
            rob.move_line([x, y, z + 0.04], 1.57)
        (rob.out / "cal_poses.json").write_text(json.dumps(poses, indent=1))
    return 0


def fit(run: Path, pixels: Path) -> int:
    import cv2
    poses = json.loads((run / "cal_poses.json").read_text())
    px = json.loads(pixels.read_text())
    names = [n for n in poses if n in px]
    src = np.array([px[n] for n in names], np.float64)
    dst = np.array([poses[n][:2] for n in names], np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    pred = cv2.perspectiveTransform(src[None], H)[0]
    err = np.linalg.norm(pred - dst, axis=1) * 1e3
    for n, e in zip(names, err):
        print(f"  {n}: residual {e:.1f} mm")
    CAL_FILE.write_text(yaml.safe_dump(dict(
        H_pixel_to_xy=H.tolist(), z_plane=Z_CAL, run=run.name, residual_mm=err.round(2).tolist(),
        image_size=[1280, 720]), sort_keys=False))
    print(f"-> {CAL_FILE}")
    return 0


def pixel_to_xy(u: float, v: float) -> np.ndarray:
    H = np.array(yaml.safe_load(CAL_FILE.read_text())["H_pixel_to_xy"])
    p = H @ np.array([u, v, 1.0])
    return p[:2] / p[2]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--yes", action="store_true")
    c.add_argument("--z", type=float, default=Z_CAL)
    c2 = sub.add_parser("capture2")
    c2.add_argument("--yes", action="store_true")
    c2.add_argument("--dry-run", action="store_true")
    c2.add_argument("--wide", action="store_true", help="empty plate: use the wide point layout")
    c2.add_argument("--obstacle", nargs=6, action="append", default=[],
                    metavar=("NAME", "X0", "X1", "Y0", "Y1", "ZTOP"))
    f = sub.add_parser("fit")
    f.add_argument("run", type=Path)
    f.add_argument("pixels", type=Path)
    a = ap.parse_args()
    if a.cmd == "capture2":
        obs = [dict(name=o[0], x=(float(o[1]), float(o[2])), y=(float(o[3]), float(o[4])), ztop=float(o[5]))
               for o in a.obstacle]
        sys.exit(capture2(a.yes, obs, a.dry_run, PLAN_WIDE if a.wide else None))
    sys.exit(capture(a.yes, a.z) if a.cmd == "capture" else fit(a.run, a.pixels))
