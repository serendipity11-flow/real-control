#!/usr/bin/env python3
"""One-time calibration of the overhead camera.

  calibrate.py floor --world "0,0 1.5,0 1.5,1.0 0,1.0"
      Click the floor marks in that order (4 or more).  Their measured positions
      in metres define the world frame (use a right-handed layout: x to the
      right, y away from you as seen in the image).
  calibrate.py floor --distance 1.0
      Simpler: click two points 1.0 m apart.  Scale only; assumes the camera
      looks straight down.  Origin = bottom-left image corner.
  calibrate.py car
      Car parked in view: measures the cap/strip geometry used for heading.
      Close-up it uses the strip's own axis; from a high camera pass the car's
      true heading instead, e.g. --heading-deg 0 with the car pointing along +x.
"""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

from tracker import DEFAULT_CALIBRATION, Calibration, Camera, Tracker, draw, wrap


def parse_points(text):
    return [tuple(float(v) for v in item.split(",")) for item in text.split()]


def click_points(frame, count, title):
    scale = min(1.0, 1280 / frame.shape[1])
    shown = cv2.resize(frame, None, fx=scale, fy=scale)
    points = []

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < count:
            points.append((x / scale, y / scale))
            cv2.drawMarker(shown, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
            cv2.putText(shown, str(len(points)), (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.namedWindow(title)
    cv2.setMouseCallback(title, on_mouse)
    while len(points) < count:
        cv2.imshow(title, shown)
        if cv2.waitKey(20) & 0xFF == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
            raise SystemExit("cancelled")
    cv2.imshow(title, shown)
    cv2.waitKey(400)
    cv2.destroyAllWindows()
    return points


def grab(cal, image=None):
    if image:
        frame = cv2.imread(image)
        if frame is None:
            raise SystemExit(f"cannot read {image}")
        return frame
    camera = Camera(cal.camera_index, tuple(cal.image_size))
    try:
        return camera.read()[1]
    finally:
        camera.close()


def floor(args):
    cal = Calibration.load(args.calibration) if args.keep and Path(args.calibration).exists() else Calibration()
    cal.camera_index = args.camera
    frame = grab(cal, args.image)
    h, w = frame.shape[:2]
    cal.image_size = [w, h]
    if args.distance:
        px = parse_points(args.pixels) if args.pixels else click_points(frame, 2, "click two points")
        scale = args.distance / math.dist(px[0], px[1])
        cal.homography = [[scale, 0, 0], [0, -scale, h * scale], [0, 0, 1]]
        error = 0.0
    else:
        world = parse_points(args.world)
        if len(world) < 4:
            raise SystemExit("--world needs at least four points")
        px = parse_points(args.pixels) if args.pixels else click_points(frame, len(world), "click the floor marks in order")
        H, _ = cv2.findHomography(np.array(px), np.array(world))
        cal.homography = H.tolist()
        error = float(np.abs(cal.to_world(px, floor=True) - np.array(world)).max())
    corners = cal.to_world([[0, 0], [w, 0], [w, h], [0, h]], floor=True)
    right, down = corners[1] - corners[0], corners[3] - corners[0]
    if right[0] * down[1] - right[1] * down[0] > 0:
        raise SystemExit("world frame is mirrored (left-handed) relative to the image; "
                         "re-enter the marks so that x->y turns counter-clockwise as seen from above")
    xs, ys = np.sort(corners[:, 0]), np.sort(corners[:, 1])
    cal.area = [round(float(xs[1] + args.inset), 3), round(float(ys[1] + args.inset), 3),
                round(float(xs[2] - args.inset), 3), round(float(ys[2] - args.inset), 3)]
    cal.save(args.calibration)
    print(f"scale {cal.metres_per_pixel() * 1000:.2f} mm/pixel, worst mark error {error * 1000:.1f} mm")
    print(f"visible floor about {xs[2] - xs[1]:.2f} x {ys[2] - ys[1]:.2f} m; drivable area {cal.area}")
    if min(cal.area[2] - cal.area[0], cal.area[3] - cal.area[1]) < 1.0:
        print("WARNING: drivable area is under 1 m across. The car needs roughly 0.5 m just to turn round; "
              "raise the camera before driving.")
    cv2.imwrite(str(Path(args.calibration).with_suffix(".jpg")), draw(frame, None, cal))


def car(args):
    cal = Calibration.load(args.calibration)
    cal.bearing_offset_deg = cal.strip_cap_dist_m = cal.pair_dist_m = None     # measure, don't gate on old values
    tracker, rows, frame, spreads = Tracker(cal), [], None, []
    camera = None if args.image else Camera(cal.camera_index, tuple(cal.image_size))
    try:
        for _ in range(1 if args.image else args.frames):
            frame = grab(cal, args.image) if args.image else camera.read()[1]
            # Offset must come from geometry, not from a previously saved value.
            found = tracker._find(frame)
            if found is None:
                continue
            cap, r, strip, axis, length, elong = found
            w_cap, w_strip, w_tip = cal.to_world([cap, strip, strip + axis * max(length, 10)])
            bearing = math.atan2(*(w_cap - w_strip)[::-1])
            if args.heading_deg is not None:
                heading = math.radians(args.heading_deg)
            elif length >= 40 and elong >= 2.0:
                heading = math.atan2(*(w_tip - w_strip)[::-1])
            else:
                continue
            rows.append((math.degrees(wrap(bearing - heading)), float(np.linalg.norm(w_cap - w_strip)), r, length))
            if cal.rear_marker == "pair":
                spreads.append(float(np.linalg.norm(np.subtract(*cal.to_world(list(tracker.pair_px))))))
    finally:
        if camera is not None:
            camera.close()
    total = 1 if args.image else args.frames
    if len(rows) < 0.8 * total:
        raise SystemExit(f"cap+strip resolved in only {len(rows)}/{total} frames. If the camera is high, "
                         "align the car with the +x axis and pass --heading-deg 0.")
    a = np.array(rows)
    offsets = np.degrees(np.unwrap(np.radians(a[:, 0])))
    cal.bearing_offset_deg = round(float(np.median(offsets)), 2)
    cal.strip_cap_dist_m = round(float(np.median(a[:, 1])), 4)
    cal.pair_dist_m = round(float(np.median(spreads)), 4) if spreads else None
    cal.save(args.calibration)
    print(f"bearing offset {cal.bearing_offset_deg:.2f} deg (std {offsets.std():.2f}), "
          f"strip-cap {cal.strip_cap_dist_m * 100:.1f} cm, cap radius {np.median(a[:, 2]):.0f} px, "
          f"strip length {np.median(a[:, 3]):.0f} px, {len(rows)}/{total} frames")
    pose = Tracker(cal).update(frame)
    cv2.imwrite(str(Path(args.calibration).with_suffix(".car.jpg")), draw(frame, pose, cal))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", default=str(DEFAULT_CALIBRATION))
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("floor")
    f.add_argument("--world")
    f.add_argument("--distance", type=float)
    f.add_argument("--pixels", help="skip clicking: pixel coordinates 'x,y x,y ...'")
    f.add_argument("--image", help="use a saved frame instead of the camera")
    f.add_argument("--camera", type=int, default=1)
    f.add_argument("--inset", type=float, default=0.15, help="keep the drivable area this far inside the view (m)")
    f.add_argument("--keep", action="store_true", help="keep car geometry and colours from the existing file")
    c = sub.add_parser("car")
    c.add_argument("--frames", type=int, default=60)
    c.add_argument("--heading-deg", type=float)
    c.add_argument("--image")
    args = parser.parse_args()
    if args.command == "floor":
        if bool(args.world) == bool(args.distance):
            parser.error("give exactly one of --world or --distance")
        floor(args)
    else:
        car(args)


if __name__ == "__main__":
    main()
