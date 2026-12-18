"""Open/closed frames of the gripper (pointing down) at a free spot, for measuring the opening.
Run from robotarm/:  .venv\\Scripts\\python.exe tools\\measure_gripper.py"""
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx.session import Robot  # noqa: E402

POSE = [0.17, 0.0, 0.08]
with Robot(tag="measure_gripper", dry_run="--dry-run" in sys.argv) as rob:
    rob.add_obstacle("sponge", (0.10, 0.20), (0.07, 0.15), 0.05)
    rob.add_obstacle("wood", (0.09, 0.21), (-0.14, -0.10), 0.012)
    rob.move_to(POSE, 1.57)
    for name, act in (("open", lambda: rob.gripper_open(1.0)), ("closed", lambda: rob.gripper_close(0.15))):
        print(" ", name, act())
        rob.hold(1.0, f"snap_{name}")
        if not rob.dry:
            cv2.imwrite(str(rob.out / f"gripper_{name}.jpg"), rob.cam.last_frame)
    rob.gripper_open(0.5)
