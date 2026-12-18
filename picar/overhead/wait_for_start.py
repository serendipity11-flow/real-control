"""Show the camera view with the start box and wait until the car stands in it.

Exits 0 when the car has been within the tolerances of the start pose for 1.5 s, 1 on a key press
or after the time limit.  Usage: wait_for_start.py X Y HEADING_DEG LABEL
"""
import math
import sys
import time

import cv2
import numpy as np

from tracker import Calibration, Camera, Tracker, draw, show

x0, y0, heading = float(sys.argv[1]), float(sys.argv[2]), math.radians(float(sys.argv[3]))
label = sys.argv[4] if len(sys.argv) > 4 else ""
cal = Calibration.load()
camera = None
for attempt in range(8):                    # the previous program may still be letting go of the camera
    try:
        camera = Camera(cal.camera_index, tuple(cal.image_size))
        break
    except RuntimeError:
        time.sleep(1.0)
if camera is None:
    print("camera did not open", file=sys.stderr)
    sys.exit(2)
tracker = Tracker(cal)
inv = np.linalg.inv(np.asarray(cal.homography, dtype=np.float64))
c, s = math.cos(heading), math.sin(heading)
box = np.array([[x0 + a * c - w * s, y0 + a * s + w * c] for a, w in ((-0.13, -0.085), (0.10, -0.085), (0.10, 0.085), (-0.13, 0.085))])
box_px = np.int32(cv2.perspectiveTransform(box.reshape(-1, 1, 2), inv))
tip = np.int32(cv2.perspectiveTransform(np.array([[[x0, y0]], [[x0 + 0.2 * c, y0 + 0.2 * s]]]), inv)).reshape(2, 2)
good_since, started, code = None, time.monotonic(), 1
try:
    while time.monotonic() - started < 900:
        t, frame = camera.read()
        if frame is None:
            continue
        pose = tracker.update(frame)
        ok = False
        if pose is not None:
            off = math.hypot(pose.x - x0, pose.y - y0)
            turn = abs((pose.theta - heading + math.pi) % (2 * math.pi) - math.pi)
            ok = off < 0.03 and turn < math.radians(8)
            status = f"off by {off * 100:.0f} cm, {math.degrees(turn):.0f} deg" + ("  -- good, hold still" if ok else "")
        else:
            status = "car not seen"
        good_since = (good_since or time.monotonic()) if ok else None
        colour = (0, 255, 0) if ok else (0, 160, 255)
        cv2.polylines(frame, [box_px], True, colour, 3)
        cv2.arrowedLine(frame, tuple(int(v) for v in tip[0]), tuple(int(v) for v in tip[1]), colour, 3, tipLength=0.25)
        key = show("overhead control (any key except SPACE stops)",
                   draw(frame, pose, cal, (label, "carry the car back onto the box, nose along the arrow", status, "any key: stop the series")))
        if key not in (-1, 255, 32):
            break
        if good_since is not None and time.monotonic() - good_since > 1.5:
            code = 0
            break
finally:
    camera.close()
    cv2.destroyAllWindows()
sys.exit(code)
