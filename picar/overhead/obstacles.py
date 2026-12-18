#!/usr/bin/env python3
"""Find flat obstacles on the floor in the overhead camera image.

An obstacle is anything inside the calibrated square whose colour differs clearly from the
floor: the floor's typical colour is taken from the image itself (median in Lab), so no
colour has to be configured.  The car is masked out using its tracked position.  Each
obstacle is reported as the smallest circle (x, y, radius in metres) round its outline.

  obstacles.py            print what the camera sees now and save obstacles.jpg

Only flat objects are located correctly: the outline of a tall object is projected along the
line of sight and lands too far from the camera.
"""
import math
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def car_shadow(cal, car, behind=0.13, ahead=0.10, half_width=0.085, height=0.11):
    """Outline (floor metres, convex) of what the car covers in the image.  The car is taken as a
    box round the marker's floor point, along its heading; a point at height z appears shifted
    away from the floor point under the lens by the factor H / (H - z).  Without a heading or a
    camera position the box cannot be placed, and a square of the car's length is used."""
    x, y = car[0], car[1]
    if len(car) < 3 or cal.camera_xy_m is None or cal.camera_height_m <= height:
        d = max(behind, ahead) + 0.11
        return np.array([[x - d, y - d], [x + d, y - d], [x + d, y + d], [x - d, y + d]], dtype=np.float32)
    c, s_ = math.cos(car[2]), math.sin(car[2])
    base = np.array([[x + a * c - w * s_, y + a * s_ + w * c] for a in (-behind, ahead) for w in (-half_width, half_width)])
    lens = np.asarray(cal.camera_xy_m, dtype=np.float64)
    top = lens + (base - lens) * cal.camera_height_m / (cal.camera_height_m - height)
    return cv2.convexHull(np.vstack([base, top]).astype(np.float32)).reshape(-1, 2)


def detect(bgr, cal, car=None, chroma=14.0, min_size=0.02, max_size=0.30, car_margin=0.02, border=0.03):
    """Circles [x, y, radius] of the obstacles in a camera frame.

    car: tracked (x, y, heading) of the car or None.  Blobs centred inside what the car covers
    in the image (car_shadow), or within car_margin of it, are the car itself.
    chroma: colour distance from the floor (Lab a/b units) that counts as "not floor".
    """
    h, w = bgr.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    inv = np.linalg.inv(np.asarray(cal.homography, dtype=np.float64))
    # Region searched: the calibrated unit of floor the area lies in, a little enlarged.
    x0, y0, x1, y1 = cal.area
    ring = np.array([[[x0 - border, y0 - border]], [[x1 + border, y0 - border]],
                     [[x1 + border, y1 + border]], [[x0 - border, y1 + border]]], dtype=np.float64)
    region = np.zeros((h, w), np.uint8)
    cv2.fillPoly(region, [np.int32(cv2.perspectiveTransform(ring, inv))], 255)
    floor = lab[region > 0]
    if len(floor) < 100:
        return []
    med = np.median(floor[:, 1:], axis=0)
    dist = np.hypot(lab[..., 1] - med[0], lab[..., 2] - med[1])
    mask = ((dist > chroma) & (region > 0)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    found = []
    shadow = None if car is None else car_shadow(cal, car)
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        world = cal.to_world(contour.reshape(-1, 2).astype(np.float64), floor=True).astype(np.float32)
        (cx, cy), r = cv2.minEnclosingCircle(world)
        if not min_size / 2 <= r <= max_size / 2:
            continue
        if cv2.contourArea(world) < 0.25 * math.pi * r * r:      # a thin streak (cable, shadow edge), not an object
            continue
        if shadow is not None and cv2.pointPolygonTest(shadow, (float(cx), float(cy)), True) > -car_margin:
            continue
        # The blur and the opening eat about half a centimetre off corners.
        found.append([round(float(cx), 3), round(float(cy), 3), round(float(r) + 0.005, 3)])
    return sorted(found)


def main():
    from tracker import Calibration, Camera, Tracker, draw
    cal = Calibration.load()
    camera, tracker = Camera(cal.camera_index, tuple(cal.image_size)), Tracker(cal)
    try:
        for _ in range(30):
            _, frame = camera.read()
            pose = tracker.update(frame) if frame is not None else None
    finally:
        camera.close()
    car = None if pose is None else (pose.x, pose.y, pose.theta)
    found = detect(frame, cal, car)
    print("car:", "not found" if car is None else f"x {car[0]:.3f} y {car[1]:.3f}")
    for x, y, r in found:
        print(f"obstacle at x {x:.3f} y {y:.3f}, radius {r:.3f} m")
    if not found:
        print("no obstacles found")
    cv2.imwrite(str(HERE / "obstacles.jpg"), draw(frame, pose, cal, (), found))


if __name__ == "__main__":
    main()
