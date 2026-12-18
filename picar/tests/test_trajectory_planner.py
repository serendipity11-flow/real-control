"""Geometric acceptance checks for the offline planner; never imports hardware.

Fixtures are synthetic centimetre-scale vehicles, not PiCar calibration. The
collision oracle below is independent of the planner's footprint/checker code.
"""
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from trajectory_planner import (
    BypassPlan, Obstacle, PlanningError, Pose, Segment, VehicleGeometry,
    plan_bypass,
)


def body_polygon(vehicle, pose):
    """Rear-axle pose to an independently computed oriented body rectangle."""
    c, s = math.cos(pose.heading_rad), math.sin(pose.heading_rad)
    return [(pose.x_cm + x * c - y * s, pose.y_cm + x * s + y * c)
            for x, y in ((-vehicle.rear_extent_cm, -vehicle.width_cm / 2),
                         (vehicle.front_extent_cm, -vehicle.width_cm / 2),
                         (vehicle.front_extent_cm, vehicle.width_cm / 2),
                         (-vehicle.rear_extent_cm, vehicle.width_cm / 2))]


def obstacle_polygon(obstacle):
    return [(obstacle.x_min_cm, obstacle.y_min_cm),
            (obstacle.x_max_cm, obstacle.y_min_cm),
            (obstacle.x_max_cm, obstacle.y_max_cm),
            (obstacle.x_min_cm, obstacle.y_max_cm)]


def edges(polygon):
    return zip(polygon, polygon[1:] + polygon[:1])


def polygons_overlap(a, b):
    # Separating-axis theorem, including edge/corner contact as overlap.
    for polygon in (a, b):
        for start, end in edges(polygon):
            nx, ny = start[1] - end[1], end[0] - start[0]
            ap = [x * nx + y * ny for x, y in a]
            bp = [x * nx + y * ny for x, y in b]
            if max(ap) < min(bp) or max(bp) < min(ap):
                return False
    return True


def point_segment_distance(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    t = max(0.0, min(1.0, ((point[0] - start[0]) * dx
                           + (point[1] - start[1]) * dy) / (dx * dx + dy * dy)))
    return math.hypot(point[0] - start[0] - t * dx,
                      point[1] - start[1] - t * dy)


def polygon_distance(a, b):
    if polygons_overlap(a, b):
        return 0.0
    return min(point_segment_distance(p, start, end)
               for points, boundary in ((a, b), (b, a))
               for p in points for start, end in edges(boundary))


def pose_along(segment, distance):
    """Independent exact integration at constant curvature, in distance units."""
    start, curvature = segment.start, segment.curvature_per_cm
    heading = start.heading_rad + curvature * distance
    if curvature == 0:
        x = start.x_cm + distance * math.cos(start.heading_rad)
        y = start.y_cm + distance * math.sin(start.heading_rad)
    else:
        x = start.x_cm + (math.sin(heading) - math.sin(start.heading_rad)) / curvature
        y = start.y_cm + (math.cos(start.heading_rad) - math.cos(heading)) / curvature
    return Pose(x, y, heading)


class TrajectoryPlannerTests(unittest.TestCase):
    def setUp(self):
        self.vehicle = VehicleGeometry(14, 18, 6, 25, 25)
        self.obstacle = Obstacle(65, 90, -10, 10)

    def plan(self, *, vehicle=None, obstacle=None, side="right", **changes):
        options = dict(clearance_cm=3, max_heading_deg=60, sample_step_cm=0.5)
        options.update(changes)
        return plan_bypass(vehicle or self.vehicle, obstacle or self.obstacle,
                           side=side, **options)

    def assert_pose_close(self, actual, expected):
        for field in ("x_cm", "y_cm", "heading_rad"):
            self.assertAlmostEqual(getattr(actual, field), getattr(expected, field), places=7)

    def assert_geometrically_safe(self, plan, vehicle, obstacle):
        boundary = obstacle_polygon(obstacle)
        previous = Pose(0, 0, 0)
        for segment in plan.segments:
            self.assertGreater(segment.length_cm, 0)
            self.assert_pose_close(segment.start, previous)
            self.assert_pose_close(pose_along(segment, segment.length_cm), segment.end)
            # Deliberately denser than the planner's requested sampling and
            # independent of plan.poses, so a missed swept corner is detectable.
            count = max(1, math.ceil(segment.length_cm / 0.1))
            for index in range(count + 1):
                pose = pose_along(segment, segment.length_cm * index / count)
                distance = polygon_distance(body_polygon(vehicle, pose), boundary)
                self.assertGreaterEqual(distance + 1e-7, plan.clearance_cm,
                                        f"unsafe body sweep at {pose}: distance={distance}")
                self.assertLessEqual(abs(pose.heading_rad), math.radians(60) + 1e-8)
            previous = segment.end

    def test_right_and_left_paths_are_mirrored_and_clear_the_whole_body(self):
        # An off-centre obstacle catches accidental use of width alone.
        obstacle = Obstacle(65, 90, -8, 12)
        mirror = Obstacle(65, 90, -12, 8)
        right = self.plan(obstacle=obstacle)
        left = self.plan(obstacle=mirror, side="left")
        self.assertIsInstance(right, BypassPlan)
        self.assertEqual(len(right.segments), len(left.segments))
        self.assertGreater(right.lateral_offset_cm, 0)
        self.assertAlmostEqual(right.lateral_offset_cm, -left.lateral_offset_cm, places=7)
        for a, b in zip(right.segments, left.segments):
            self.assertAlmostEqual(a.length_cm, b.length_cm, places=7)
            self.assertAlmostEqual(a.curvature_per_cm, -b.curvature_per_cm, places=7)
            self.assert_pose_close(a.end, Pose(b.end.x_cm, -b.end.y_cm, -b.end.heading_rad))
        self.assert_geometrically_safe(right, self.vehicle, obstacle)
        self.assert_geometrically_safe(left, self.vehicle, mirror)

    def test_counter_arc_restores_heading_before_parallel_pass(self):
        plan = self.plan()
        arcs = [s for s in plan.segments if s.curvature_per_cm != 0]
        self.assertEqual(len(arcs), 2)
        self.assertGreater(arcs[0].curvature_per_cm, 0)
        self.assertLess(arcs[1].curvature_per_cm, 0)
        self.assertAlmostEqual(arcs[-1].end.heading_rad, 0, places=9)
        # This scene has enough approach space to complete the offset before
        # even the front of the car enters the obstacle's longitudinal band.
        self.assertLess(max(x for x, _ in body_polygon(self.vehicle, arcs[-1].end)),
                        self.obstacle.x_min_cm - plan.clearance_cm)
        for straight in (s for s in plan.segments if s.curvature_per_cm == 0):
            self.assertAlmostEqual(straight.start.heading_rad, 0, places=9,
                                   msg="straight travel must be parallel, not diagonal")
            self.assertAlmostEqual(straight.start.y_cm, straight.end.y_cm, places=9)
        self.assert_geometrically_safe(plan, self.vehicle, self.obstacle)

    def test_asymmetric_turning_radii_need_unequal_arc_lengths(self):
        vehicle = VehicleGeometry(14, 18, 6, 25, 40)
        plan = self.plan(vehicle=vehicle, obstacle=Obstacle(85, 110, -10, 10))
        arcs = [s for s in plan.segments if s.curvature_per_cm != 0]
        self.assertEqual(len(arcs), 2)
        self.assertNotAlmostEqual(arcs[0].length_cm, arcs[1].length_cm)
        self.assertAlmostEqual(arcs[0].length_cm / arcs[1].length_cm, 25 / 40, places=8)
        yaw_changes = [s.length_cm * s.curvature_per_cm for s in arcs]
        self.assertAlmostEqual(yaw_changes[0], -yaw_changes[1], places=9)
        self.assertAlmostEqual(plan.segments[-1].end.heading_rad, 0, places=9)
        self.assert_geometrically_safe(plan, vehicle, Obstacle(85, 110, -10, 10))

    def test_success_requires_rear_body_past_obstacle_far_face(self):
        short = self.plan()
        obstacle = Obstacle(65, 140, -10, 10)
        long = self.plan(obstacle=obstacle)
        for plan, obs in ((short, self.obstacle), (long, obstacle)):
            final = plan.segments[-1].end
            self.assertAlmostEqual(final.heading_rad, 0, places=9)
            self.assertGreaterEqual(min(x for x, _ in body_polygon(self.vehicle, final)),
                                    obs.x_max_cm + plan.clearance_cm - 1e-7)
        self.assertAlmostEqual(long.segments[-1].end.x_cm - short.segments[-1].end.x_cm,
                               50, places=7)
        self.assert_geometrically_safe(long, self.vehicle, obstacle)

    def test_narrow_heading_limit_cannot_supply_required_lateral_offset(self):
        # At 20 degrees the two radii can produce only 3.02 cm of offset,
        # while this obstacle/body/clearance combination requires 20 cm.
        self.assertLess(50 * (1 - math.cos(math.radians(20))), 20)
        with self.assertRaises(PlanningError):
            self.plan(max_heading_deg=20)

    def test_close_obstacle_is_rejected_even_though_start_pose_is_clear(self):
        obstacle = Obstacle(25, 40, -10, 10)
        self.assertGreater(polygon_distance(body_polygon(self.vehicle, Pose(0, 0, 0)),
                                           obstacle_polygon(obstacle)), 3)
        with self.assertRaises(PlanningError):
            self.plan(obstacle=obstacle)

    def test_swept_corner_collision_is_rejected_with_clear_segment_endpoints(self):
        # A narrow obstacle intersects a moving body corner between arc
        # endpoints. A centreline check or endpoint-only checker would miss it.
        obstacle = Obstacle(21, 21.1, -15, -5)
        clearance = 2.5
        angle = math.acos(1 - (obstacle.y_max_cm + self.vehicle.width_cm / 2
                               + clearance) / 50)
        origin = Pose(0, 0, 0)
        arc1 = Segment("right_arc", 25 * angle, 1 / 25, origin, origin)
        end1 = pose_along(arc1, arc1.length_cm)
        arc2 = Segment("left_arc", 25 * angle, -1 / 25, end1, end1)
        end2 = pose_along(arc2, arc2.length_cm)
        boundary = obstacle_polygon(obstacle)
        for endpoint in (origin, end1, end2):
            self.assertGreaterEqual(polygon_distance(body_polygon(self.vehicle, endpoint),
                                                    boundary) + 1e-9, clearance)
        samples = [pose_along(arc1, arc1.length_cm * i / 1000) for i in range(1001)]
        self.assertTrue(any(polygons_overlap(body_polygon(self.vehicle, p), boundary)
                            for p in samples), "fixture must contain a real body collision")
        # A coarse output sampling request must never waive the swept check.
        with self.assertRaises(PlanningError):
            self.plan(obstacle=obstacle, clearance_cm=clearance, sample_step_cm=1000)

    def test_old_diagonal_before_counter_has_extra_lateral_drift(self):
        # Dimensionless analytic regression; these are not physical PiCar data.
        radius, theta, diagonal = 1.0, math.radians(30), 1.0
        early_counter_offset = 2 * radius * (1 - math.cos(theta))
        delayed_counter_offset = early_counter_offset + diagonal * math.sin(theta)
        self.assertAlmostEqual(early_counter_offset, 0.2679491924311226)
        self.assertAlmostEqual(delayed_counter_offset, 0.7679491924311226)
        # Same heading restored in both cases, different occupied side corridor.
        self.assertLess(early_counter_offset, 0.45)
        self.assertGreater(delayed_counter_offset, 0.45)
        plan = self.plan()
        self.assertTrue(all(abs(s.start.heading_rad) < 1e-8
                            for s in plan.segments if s.curvature_per_cm == 0))

    def test_invalid_options_are_rejected(self):
        changes = ({"side": "up"}, {"clearance_cm": -1},
                   {"clearance_cm": float("nan")}, {"max_heading_deg": 0},
                   {"max_heading_deg": 60.01}, {"max_heading_deg": float("inf")},
                   {"max_heading_deg": True}, {"sample_step_cm": 0},
                   {"sample_step_cm": float("nan")})
        for values in changes:
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.plan(**values)

    def test_nonfinite_or_nonpositive_vehicle_geometry_is_rejected(self):
        names = ("width_cm", "front_extent_cm", "rear_extent_cm",
                 "right_radius_cm", "left_radius_cm")
        valid = dict(zip(names, (14, 18, 6, 25, 25)))
        for name in names:
            for value in (float("nan"), float("inf"), -1, True):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.plan(vehicle=VehicleGeometry(**{**valid, name: value}))
        for name in ("width_cm", "right_radius_cm", "left_radius_cm"):
            with self.subTest(name=name, value=0), self.assertRaises(ValueError):
                self.plan(vehicle=VehicleGeometry(**{**valid, name: 0}))

    def test_invalid_obstacle_bounds_are_rejected(self):
        for bounds in ((90, 65, -10, 10), (65, 90, 10, -10),
                       (float("nan"), 90, -10, 10),
                       (65, float("inf"), -10, 10)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                self.plan(obstacle=Obstacle(*bounds))

    def test_sampling_work_is_bounded(self):
        with self.assertRaises(ValueError):
            self.plan(sample_step_cm=1e-12)


if __name__ == "__main__":
    unittest.main()
