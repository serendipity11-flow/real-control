"""Overhead-webcam pose of the car: red cap = position, yellow strip = heading.

Alternative marker layout (calibration "rear_marker": "pair"): a disc and two
smaller patches of the same colour behind it, all at one height.  The midpoint
of the two patches then plays the role of the strip centroid.

World frame: metres on the floor, right-handed (x right, y up when the camera
image is viewed normally), heading counter-clockwise from +x.  The tracked
point is the centre of the red cap.

Heading comes from the direction strip-centroid -> cap-centroid minus a fixed
bearing offset (calibrated once).  That baseline is several times longer than
the strip itself, so it stays usable when the camera is mounted high.  Without
a calibrated offset the strip's own long axis is used (close range only).
"""
from dataclasses import dataclass, field, asdict
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_CALIBRATION = HERE / "calibration.json"


@dataclass
class Calibration:
    homography: list = field(default_factory=lambda: np.eye(3).tolist())   # pixel -> world metres
    image_size: list = field(default_factory=lambda: [1920, 1080])
    area: list = field(default_factory=lambda: [0.0, 0.0, 1.0, 1.0])       # drivable xmin, ymin, xmax, ymax
    bearing_offset_deg: float | None = None     # bearing(strip->cap) - heading, world frame
    strip_cap_dist_m: float | None = None
    cap_hsv: list = field(default_factory=lambda: [[0, 120, 80, 10, 255, 255], [170, 120, 80, 180, 255, 255]])
    strip_hsv: list = field(default_factory=lambda: [[20, 110, 120, 35, 255, 255]])
    camera_index: int = 1
    rear_marker: str = "strip"                  # "strip": yellow strip; "pair": two patches of the cap colour
    pair_dist_m: float | None = None            # "pair": distance between the two rear patches
    rear_hsv: list | None = None                # "pair": looser colour range for the rear patches (None: cap_hsv)
    # Optional parallax correction for markers above the floor (a height of 0 disables it).  The camera
    # sees a raised marker further away than the floor point under it; with the lens height, the floor
    # point under the lens and the marker height, to_world() returns the point under the marker.
    camera_height_m: float = 0.0
    marker_height_m: float = 0.0
    camera_xy_m: list | None = None             # floor point under the lens (None: where the image centre looks)

    @classmethod
    def load(cls, path=DEFAULT_CALIBRATION):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path=DEFAULT_CALIBRATION):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    def to_world(self, pixels, floor=False):
        """Pixels -> metres.  floor=True: the pixels show points on the floor (marks, obstacles);
        otherwise they show the car's markers and the parallax correction applies."""
        pts = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
        world = cv2.perspectiveTransform(pts, np.asarray(self.homography, dtype=np.float64)).reshape(-1, 2)
        if not floor and self.camera_height_m > 0 and self.marker_height_m > 0:
            nadir = self.camera_xy_m
            if nadir is None:
                nadir = cv2.perspectiveTransform(
                    np.array([[[self.image_size[0] / 2, self.image_size[1] / 2]]], dtype=np.float64),
                    np.asarray(self.homography, dtype=np.float64)).reshape(2)
            nadir = np.asarray(nadir, dtype=np.float64)
            world = nadir + (world - nadir) * (1 - self.marker_height_m / self.camera_height_m)
        return world

    def metres_per_pixel(self):
        w, h = self.image_size
        a, b = self.to_world([[w / 2 - 50, h / 2], [w / 2 + 50, h / 2]], floor=True)
        return float(np.linalg.norm(b - a) / 100)


@dataclass
class Pose:
    x: float
    y: float
    theta: float            # rad, world frame
    cap_px: tuple
    cap_r_px: float
    strip_px: tuple
    axis_theta: float | None    # heading from the strip's own long axis, if resolvable
    bearing_offset_deg: float   # measured bearing(strip->cap) - axis heading (nan if no axis)
    strip_cap_dist_m: float


def _mask(hsv, ranges):
    out = None
    for r in ranges:
        m = cv2.inRange(hsv, tuple(r[:3]), tuple(r[3:]))
        out = m if out is None else out | m
    return out


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Tracker:
    def __init__(self, calibration, roi_scale=14.0):
        self.cal = calibration
        self.roi_scale = roi_scale
        self.last = None        # (cap centre px, radius px)
        self.pair_px = None     # "pair" layout: the two rear patches of the last detection
        self.prev = None        # last accepted (x, y, theta)
        self.skipped = 0        # frames since then (not found, or rejected as a jump)
        # Opening removes anything thinner than ~3 mm (jumper wires) without
        # eating the markers when the camera is high and they are only a few pixels.
        k = int(np.clip(round(0.003 / calibration.metres_per_pixel()), 3, 9)) | 1
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def _blobs(self, mask):
        blobs = []
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            if area < 15:
                continue
            m = cv2.moments(c)
            blobs.append((area, np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]), c))
        return sorted(blobs, key=lambda b: -b[0])

    def _find_pair(self, red, rear, origin):
        """Disc = largest solid blob of the marker colour; rear = two smaller blobs of that colour nearby.

        Seen at a slant the disc is an ellipse, so it is judged by solidity, not by how well it fills a circle.
        The rear patches come from their own, looser mask when one is calibrated: lit by the car's LEDs
        or seen edge-on they look paler than the disc, and the triangle test below rejects impostors.
        """
        off = np.asarray(origin, dtype=np.float64)
        blobs = self._blobs(red)
        rear_blobs = blobs if rear is red else self._blobs(rear)
        expected, spread = self.cal.strip_cap_dist_m, self.cal.pair_dist_m
        for i, (area, cap, contour) in enumerate(blobs):
            if area < 60 or area / max(cv2.contourArea(cv2.convexHull(contour)), 1.0) < 0.8:
                continue
            r_eq = math.sqrt(area / math.pi)
            # A rear patch can be mostly hidden behind the disc's post, so it may be far smaller than the disc.
            near = [b for b in rear_blobs if b[0] < area
                    and 1.5 * r_eq <= np.linalg.norm(b[1] - cap) <= 9 * r_eq]
            best = None
            for a in range(len(near)):
                for b in range(a + 1, len(near)):
                    mid = (near[a][1] + near[b][1]) / 2
                    score = -(near[a][0] + near[b][0]) / area       # uncalibrated: the two biggest
                    if expected and spread:     # calibrated: the triangle must have the right shape
                        w_cap, w_mid, w_a, w_b = self.cal.to_world([cap + off, mid + off,
                                                                    near[a][1] + off, near[b][1] + off])
                        e1 = abs(np.linalg.norm(w_cap - w_mid) - expected) / expected
                        e2 = abs(np.linalg.norm(w_a - w_b) - spread) / spread
                        if e1 > 0.35 or e2 > 0.35:
                            continue
                        score = e1 + e2
                    if best is None or score < best[0]:
                        best = (score, mid, near[a][1] + off, near[b][1] + off)
            if best is None:
                continue
            mid, self.pair_px = best[1], best[2:]
            axis = (cap - mid) / max(np.linalg.norm(cap - mid), 1e-9)
            _, r = cv2.minEnclosingCircle(contour)
            return cap + off, r, mid + off, axis, 0.0, 0.0
        return None

    def _find(self, bgr, origin=(0, 0)):
        hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
        red = cv2.morphologyEx(_mask(hsv, self.cal.cap_hsv), cv2.MORPH_OPEN, self.kernel)
        if self.cal.rear_marker == "pair":
            rear = red
            if self.cal.rear_hsv:
                rear = cv2.morphologyEx(_mask(hsv, self.cal.rear_hsv), cv2.MORPH_OPEN, self.kernel)
            return self._find_pair(red, rear, origin)
        best = None
        for c in cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            if area < 40:
                continue
            _, r = cv2.minEnclosingCircle(c)
            fill = area / (math.pi * r * r)
            if fill < 0.45:             # wires and other thin red things
                continue
            if best is None or area * fill > best[0]:
                m = cv2.moments(c)      # centroid: a wire stub shifts it far less than the circle
                best = (area * fill, np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]]), r)
        if best is None:
            return None
        _, cap, r = best
        yellow = cv2.morphologyEx(_mask(hsv, self.cal.strip_hsv), cv2.MORPH_OPEN, self.kernel)
        n, labels, stats, cents = cv2.connectedComponentsWithStats(yellow)
        pick = None
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA]
            d = np.linalg.norm(cents[i] - cap)
            if area < 0.15 * math.pi * r * r or not 2 * r <= d <= 10 * r:
                continue
            if pick is None or area > pick[0]:
                pick = (area, i)
        if pick is None:
            return None
        ys, xs = np.nonzero(labels == pick[1])
        pts = np.c_[xs, ys].astype(np.float64)
        centroid = pts.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov((pts - centroid).T))
        length = 4 * math.sqrt(max(evals[1], 0))        # ~full length of a uniform bar
        elong = math.sqrt(evals[1] / max(evals[0], 1e-9))
        axis = evecs[:, 1]
        if axis @ (cap - centroid) < 0:
            axis = -axis
        off = np.asarray(origin, dtype=np.float64)
        return cap + off, r, centroid + off, axis, length, elong

    def update(self, bgr, max_skip=5):
        """Return a Pose, or None if the cap or strip is not found."""
        found = None
        if self.last is not None:
            (cx, cy), r = self.last
            half = int(max(80, self.roi_scale * r))
            x0, y0 = max(0, int(cx) - half), max(0, int(cy) - half)
            found = self._find(bgr[y0:int(cy) + half, x0:int(cx) + half], (x0, y0))
        if found is None:
            found = self._find(bgr)
        if found is None:
            self.last = None
            self.skipped += 1
            return None
        cap, r, strip, axis, length, elong = found
        self.last = (cap, r)
        w_cap, w_strip, w_tip = self.cal.to_world([cap, strip, strip + axis * max(length, 10)])
        d = w_cap - w_strip
        bearing = math.atan2(d[1], d[0])
        axis_theta = None
        if length >= 40 and elong >= 2.0:
            t = w_tip - w_strip
            axis_theta = math.atan2(t[1], t[0])
        if self.cal.bearing_offset_deg is not None:
            theta = wrap(bearing - math.radians(self.cal.bearing_offset_deg))
        elif axis_theta is not None:
            theta = axis_theta
        else:
            return None
        # A wrong patch taken for a marker shows up as a one-frame jump no car can make (it moves under
        # 1 cm and 2 degrees per frame).  Drop such frames; after a few in a row, believe the new pose.
        if self.prev is not None and self.skipped < max_skip and (
                math.hypot(w_cap[0] - self.prev[0], w_cap[1] - self.prev[1]) > 0.04 * (self.skipped + 1)
                or abs(wrap(theta - self.prev[2])) > math.radians(15) * (self.skipped + 1)):
            self.skipped += 1
            return None
        self.prev, self.skipped = (float(w_cap[0]), float(w_cap[1]), theta), 0
        offset = math.degrees(wrap(bearing - axis_theta)) if axis_theta is not None else float("nan")
        return Pose(float(w_cap[0]), float(w_cap[1]), theta, tuple(cap), float(r), tuple(strip),
                    axis_theta, offset, float(np.linalg.norm(d)))


class Camera:
    """Latest-frame webcam reader with capture timestamps (time.monotonic seconds)."""
    def __init__(self, index=1, size=(1920, 1080)):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {index} did not open")
        # Order matters on the Brio 105: size first, then MJPG, and no FPS request.
        # Any other order silently falls back to uncompressed YUY2 at 5 fps.
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(15):
            self.cap.read()

    def read(self):
        ok, frame = self.cap.read()
        return (time.monotonic(), frame) if ok else (time.monotonic(), None)

    def close(self):
        self.cap.release()


def draw(bgr, pose, cal, extra=(), obstacles=(), path=None):
    """Annotate a frame in place: cap, strip, heading arrow, drivable area, obstacle circles,
    and a planned path (floor points, metres)."""
    inv = np.linalg.inv(np.asarray(cal.homography, dtype=np.float64))
    x0, y0, x1, y1 = cal.area
    corners = cv2.perspectiveTransform(
        np.array([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]], dtype=np.float64), inv)
    cv2.polylines(bgr, [np.int32(corners)], True, (0, 200, 255), 2)
    turn = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    for ox, oy, r in obstacles:
        ring = np.stack([ox + r * np.cos(turn), oy + r * np.sin(turn)], axis=1).reshape(-1, 1, 2)
        cv2.polylines(bgr, [np.int32(cv2.perspectiveTransform(ring, inv))], True, (0, 0, 255), 2)
    if path is not None and len(path) > 1:
        line = cv2.perspectiveTransform(np.asarray(path, dtype=np.float64).reshape(-1, 1, 2), inv)
        cv2.polylines(bgr, [np.int32(line)], False, (255, 160, 0), 2)
        cv2.circle(bgr, tuple(int(v) for v in line[-1, 0]), 7, (255, 160, 0), -1)
    if pose is not None:
        c = tuple(int(v) for v in pose.cap_px)
        cv2.circle(bgr, c, int(pose.cap_r_px) + 4, (0, 255, 0), 2)
        cv2.circle(bgr, tuple(int(v) for v in pose.strip_px), 5, (255, 0, 255), -1)
        ahead = cv2.perspectiveTransform(np.array([[[
            pose.x + 0.15 * math.cos(pose.theta), pose.y + 0.15 * math.sin(pose.theta)]]]), inv).reshape(2)
        # The arrow lies on the floor, from the point under the marker (which is where x, y are).
        under = cv2.perspectiveTransform(np.array([[[pose.x, pose.y]]]), inv).reshape(2)
        cv2.arrowedLine(bgr, tuple(int(v) for v in under), tuple(int(v) for v in ahead), (255, 255, 0), 3, tipLength=0.25)
        text = f"x={pose.x:.3f} y={pose.y:.3f} m  heading={math.degrees(pose.theta):.1f} deg"
    else:
        text = "CAR NOT FOUND"
    for i, line in enumerate((text,) + tuple(extra)):
        cv2.putText(bgr, line, (20, 40 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(bgr, line, (20, 40 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return bgr


_raised = set()


def _raise(window):
    """Once per window: keep it above other windows.

    It deliberately does not take keyboard focus: SPACE arms the car, so keys
    typed into another program must never land here by surprise.
    """
    _raised.add(window)
    try:
        cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
    except Exception:       # an OpenCV build without the property
        pass


def show(window, bgr, max_width=1280):
    """Display a frame (scaled down) and return the pressed key, or -1."""
    if bgr.shape[1] > max_width:
        s = max_width / bgr.shape[1]
        bgr = cv2.resize(bgr, None, fx=s, fy=s)
    cv2.imshow(window, bgr)
    if window not in _raised:
        _raise(window)
    key = cv2.waitKey(1) & 0xFF
    return key if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1 else 27     # closed = stop


def main():
    """Live preview: python tracker.py [--seconds 20] [--save out.jpg]"""
    import argparse
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--calibration", default=str(DEFAULT_CALIBRATION))
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--save")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    cal = Calibration.load(args.calibration)
    cam, tracker = Camera(cal.camera_index, tuple(cal.image_size)), Tracker(cal)
    rows, frame, pose = [], None, None
    started = time.monotonic()
    try:
        while time.monotonic() - started < args.seconds:
            t, frame = cam.read()
            if frame is None:
                continue
            pose = tracker.update(frame)
            rows.append((t, pose))
            if not args.no_window and show("overhead tracker (q quits)", draw(frame.copy(), pose, cal)) in (27, ord("q")):
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()
    found = [p for _, p in rows if p is not None]
    print(f"{len(found)}/{len(rows)} frames tracked, {len(rows) / max(rows[-1][0] - rows[0][0], 1e-9):.1f} fps")
    if found:
        a = np.array([[p.x, p.y, math.degrees(p.theta), p.cap_r_px, p.strip_cap_dist_m] for p in found])
        a[:, 2] = np.degrees(np.unwrap(np.radians(a[:, 2])))
        for name, col in zip(("x m", "y m", "heading deg", "cap radius px", "strip-cap m"), a.T):
            print(f"  {name:14s} mean={col.mean():9.4f} std={col.std():.4f}")
    if args.save and frame is not None:
        cv2.imwrite(args.save, draw(frame, pose, cal))


if __name__ == "__main__":
    main()
