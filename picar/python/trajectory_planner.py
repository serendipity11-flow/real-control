"""Offline forward-only obstacle bypass geometry; never commands hardware.

Coordinates are centimetres about the initial rear axle: x is forward, y is
right, and positive heading turns right. Radii are *measured effective turning
radii*, not servo command angles. A plan assumes perfect tracking and known
static obstacle geometry. It does not estimate either from a sonar reading.
"""

from dataclasses import dataclass
import math


MAX_SAMPLES = 100_000


class PlanningError(ValueError):
    """The requested bypass cannot be certified within the supplied geometry."""


@dataclass(frozen=True)
class VehicleGeometry:
    width_cm: float
    front_extent_cm: float
    rear_extent_cm: float
    right_radius_cm: float
    left_radius_cm: float


@dataclass(frozen=True)
class Obstacle:
    x_min_cm: float
    x_max_cm: float
    y_min_cm: float
    y_max_cm: float


@dataclass(frozen=True)
class Pose:
    x_cm: float
    y_cm: float
    heading_rad: float


@dataclass(frozen=True)
class Segment:
    kind: str
    length_cm: float
    curvature_per_cm: float
    start: Pose
    end: Pose


@dataclass(frozen=True)
class BypassPlan:
    side: str
    lateral_offset_cm: float
    max_heading_rad: float
    segments: tuple[Segment, ...]
    poses: tuple[Pose, ...]
    clearance_cm: float
    sample_step_cm: float
    assumptions: tuple[str, ...]


def _number(name, value, *, positive=False, nonnegative=False):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be nonnegative")


def _validate_vehicle(vehicle):
    if not isinstance(vehicle, VehicleGeometry):
        raise ValueError("vehicle must be VehicleGeometry")
    for name in ("width_cm", "front_extent_cm", "right_radius_cm", "left_radius_cm"):
        _number(name, getattr(vehicle, name), positive=True)
    _number("rear_extent_cm", vehicle.rear_extent_cm, nonnegative=True)


def _validate_obstacle(obstacle):
    if not isinstance(obstacle, Obstacle):
        raise ValueError("obstacle must be Obstacle")
    for name in ("x_min_cm", "x_max_cm", "y_min_cm", "y_max_cm"):
        _number(name, getattr(obstacle, name))
    if obstacle.x_min_cm >= obstacle.x_max_cm or obstacle.y_min_cm >= obstacle.y_max_cm:
        raise ValueError("obstacle must have strictly increasing x and y bounds")


def _finite_geometry(*values):
    if not all(math.isfinite(value) for value in values):
        raise ValueError("derived geometry exceeds finite numeric range")


def _corners(vehicle, pose):
    cosine, sine = math.cos(pose.heading_rad), math.sin(pose.heading_rad)
    half_width = vehicle.width_cm / 2
    return tuple(
        (pose.x_cm + x * cosine - y * sine,
         pose.y_cm + x * sine + y * cosine)
        for x, y in ((vehicle.front_extent_cm, half_width),
                     (-vehicle.rear_extent_cm, half_width),
                     (-vehicle.rear_extent_cm, -half_width),
                     (vehicle.front_extent_cm, -half_width))
    )


def footprint_corners(vehicle, pose):
    """Return the four body corners in order, useful for offline plotting."""
    _validate_vehicle(vehicle)
    if not isinstance(pose, Pose):
        raise ValueError("pose must be Pose")
    for name in ("x_cm", "y_cm", "heading_rad"):
        _number(name, getattr(pose, name))
    result = _corners(vehicle, pose)
    _finite_geometry(*(coordinate for point in result for coordinate in point))
    return result


def _overlaps(vehicle, pose, obstacle, expand_x, expand_y):
    """Separating-axis test for an oriented body and expanded axis-aligned box.

    Touching the expanded box is conservatively treated as overlap. The planner
    adds a tiny numeric guard to its target offset and endpoint.
    """
    cosine, sine = math.cos(pose.heading_rad), math.sin(pose.heading_rad)
    body_offset = (vehicle.front_extent_cm - vehicle.rear_extent_cm) / 2
    body_half_length = vehicle.front_extent_cm / 2 + vehicle.rear_extent_cm / 2
    body_half_width = vehicle.width_cm / 2
    obstacle_x = obstacle.x_min_cm / 2 + obstacle.x_max_cm / 2
    obstacle_y = obstacle.y_min_cm / 2 + obstacle.y_max_cm / 2
    obstacle_half_x = obstacle.x_max_cm / 2 - obstacle.x_min_cm / 2 + expand_x
    obstacle_half_y = obstacle.y_max_cm / 2 - obstacle.y_min_cm / 2 + expand_y
    dx = pose.x_cm + body_offset * cosine - obstacle_x
    dy = pose.y_cm + body_offset * sine - obstacle_y
    _finite_geometry(body_half_length, obstacle_half_x, obstacle_half_y, dx, dy)
    for ax, ay in ((1.0, 0.0), (0.0, 1.0), (cosine, sine), (-sine, cosine)):
        body_radius = (body_half_length * abs(ax * cosine + ay * sine)
                       + body_half_width * abs(-ax * sine + ay * cosine))
        obstacle_radius = obstacle_half_x * abs(ax) + obstacle_half_y * abs(ay)
        distance = abs(dx * ax + dy * ay)
        _finite_geometry(body_radius, obstacle_radius, distance, body_radius + obstacle_radius)
        if distance > body_radius + obstacle_radius:
            return False
    return True


def _advance(pose, length, curvature):
    angle = length * curvature
    half_angle = angle / 2
    # This form avoids subtracting nearly equal sine/cosine values on short arcs.
    sinc = math.sin(half_angle) / half_angle if half_angle else 1.0
    chord = length * sinc
    result = Pose(pose.x_cm + chord * math.cos(pose.heading_rad + half_angle),
                  pose.y_cm + chord * math.sin(pose.heading_rad + half_angle),
                  pose.heading_rad + angle)
    _finite_geometry(result.x_cm, result.y_cm, result.heading_rad)
    return result


def _sample_counts(segments, sample_step):
    counts = []
    total = 1
    for segment in segments:
        quotient = segment.length_cm / sample_step
        if not math.isfinite(quotient) or quotient > MAX_SAMPLES - total:
            raise ValueError(f"sample count exceeds work limit of {MAX_SAMPLES}")
        count = max(1, math.ceil(quotient))
        total += count
        if total > MAX_SAMPLES:
            raise ValueError(f"sample count exceeds work limit of {MAX_SAMPLES}")
        counts.append(count)
    return counts


def _checked_poses(vehicle, obstacle, segments, clearance, sample_step, numeric_guard):
    counts = _sample_counts(segments, sample_step)
    poses = [Pose(0.0, 0.0, 0.0)]
    body_radius = math.hypot(max(vehicle.front_extent_cm, vehicle.rear_extent_cm),
                             vehicle.width_cm / 2)
    for segment, count in zip(segments, counts):
        step = segment.length_cm / count
        half_step = step / 2
        for index in range(count):
            middle = _advance(segment.start, (index + 0.5) * step,
                              segment.curvature_per_cm)
            half_heading = abs(segment.curvature_per_cm) * half_step
            # At any time in this interval the rear axle moves by at most
            # half_step along x. Since all headings stay within +/-60 degrees,
            # max |sin(heading)| occurs at one of the interval's heading ends.
            # This tighter y bound is zero during the parallel straight.
            max_sine = max(abs(math.sin(middle.heading_rad - half_heading)),
                           abs(math.sin(middle.heading_rad + half_heading)))
            rotation_bound = 2 * body_radius * math.sin(half_heading / 2)
            expansion_x = clearance + half_step + rotation_bound + numeric_guard
            expansion_y = (clearance + half_step * max_sine
                           + rotation_bound + numeric_guard)
            # The complete moving body lies inside the midpoint rectangle plus
            # these coordinate bounds. Separation from the correspondingly
            # expanded obstacle therefore certifies the entire interval, not
            # just its sampled endpoints. Failure is conservative: a coarse
            # sample step can reject a feasible path, but cannot certify a path
            # by skipping over an obstacle between poses.
            if _overlaps(vehicle, middle, obstacle, expansion_x, expansion_y):
                raise PlanningError(
                    f"swept footprint clearance cannot be certified during {segment.kind}; "
                    "insufficient room for this path or sample step too coarse"
                )
            endpoint = (segment.end if index + 1 == count else
                        _advance(segment.start, (index + 1) * step,
                                 segment.curvature_per_cm))
            poses.append(endpoint)
    return tuple(poses)


def plan_bypass(vehicle, obstacle, side, clearance_cm, max_heading_deg, sample_step_cm):
    """Plan and conservatively validate one static-obstacle, forward-only bypass.

    All physical inputs are required. The plan starts turning immediately, uses
    opposite arcs to reach the smallest side offset clearing the obstacle and
    body width (plus a floating-point guard), then drives parallel until the
    entire body passes the obstacle's far face. It restores heading, not lane.

    The two radii may differ: both arcs change heading by the same magnitude,
    so their lengths are generally different. A single obstacle is represented;
    this function makes no claim about unmodeled walls or side clearance.

    ``ValueError`` rejects invalid/numerically unrepresentable inputs or more
    than MAX_SAMPLES poses. ``PlanningError`` rejects overlap, heading limits,
    or a swept path that cannot be certified. Smaller sample steps can reduce
    conservatism, without replacing missing physical measurements.
    """
    _validate_vehicle(vehicle)
    _validate_obstacle(obstacle)
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    _number("clearance_cm", clearance_cm, nonnegative=True)
    _number("max_heading_deg", max_heading_deg, positive=True)
    if max_heading_deg > 60:
        raise ValueError("max_heading_deg must be at most 60 degrees")
    _number("sample_step_cm", sample_step_cm, positive=True)

    scale = max(1.0, vehicle.width_cm, vehicle.front_extent_cm, vehicle.rear_extent_cm,
                vehicle.right_radius_cm, vehicle.left_radius_cm,
                abs(obstacle.x_min_cm), abs(obstacle.x_max_cm),
                abs(obstacle.y_min_cm), abs(obstacle.y_max_cm), clearance_cm)
    numeric_guard = 64 * math.ulp(scale)
    origin = Pose(0.0, 0.0, 0.0)
    if _overlaps(vehicle, origin, obstacle, clearance_cm + numeric_guard,
                 clearance_cm + numeric_guard):
        raise PlanningError("initial vehicle footprint overlaps obstacle or required clearance")

    sign = 1 if side == "right" else -1
    side_edge = obstacle.y_max_cm if sign > 0 else -obstacle.y_min_cm
    offset = max(0.0, side_edge + vehicle.width_cm / 2 + clearance_cm + 4 * numeric_guard)
    radius_sum = vehicle.right_radius_cm + vehicle.left_radius_cm
    final_x = max(0.0, obstacle.x_max_cm + vehicle.rear_extent_cm
                  + clearance_cm + 4 * numeric_guard)
    _finite_geometry(offset, radius_sum, final_x)
    max_angle = math.radians(max_heading_deg)
    allowed_offset = radius_sum * (2 * math.sin(max_angle / 2) ** 2)
    if offset > allowed_offset:
        raise PlanningError("required lateral offset exceeds maximum heading bound")
    # h = (R_right + R_left) * (1 - cos(theta)); this inverse is stable near zero.
    angle = 2 * math.asin(math.sqrt((offset / radius_sum) / 2))
    segments = []
    current = origin
    if offset > 0:
        first_radius = vehicle.right_radius_cm if sign > 0 else vehicle.left_radius_cm
        second_radius = vehicle.left_radius_cm if sign > 0 else vehicle.right_radius_cm
        first_length = first_radius * angle
        second_length = second_radius * angle
        first_curvature = sign / first_radius
        second_curvature = -sign / second_radius
        _finite_geometry(first_length, second_length, first_curvature, second_curvature)
        first_end = _advance(origin, first_length, first_curvature)
        second_end = Pose(radius_sum * math.sin(angle), sign * offset, 0.0)
        _finite_geometry(second_end.x_cm, second_end.y_cm)
        segments.append(Segment("right_arc" if sign > 0 else "left_arc",
                                first_length, first_curvature, origin, first_end))
        segments.append(Segment("left_arc" if sign > 0 else "right_arc",
                                second_length, second_curvature, first_end, second_end))
        current = second_end
    parallel_length = max(0.0, final_x - current.x_cm)
    if parallel_length > 0:
        end = Pose(current.x_cm + parallel_length, current.y_cm, 0.0)
        segments.append(Segment("parallel", parallel_length, 0.0, current, end))
    poses = _checked_poses(vehicle, obstacle, segments, clearance_cm,
                           sample_step_cm, numeric_guard)
    return BypassPlan(
        side=side, lateral_offset_cm=sign * offset, max_heading_rad=angle,
        segments=tuple(segments), poses=poses, clearance_cm=clearance_cm,
        sample_step_cm=sample_step_cm,
        assumptions=(
            "Offline geometric plan only; no hardware execution or localization.",
            "Perfect rear-axle bicycle-model tracking with measured effective turning radii.",
            "Known static rectangular obstacle and vehicle footprint in the initial rear-axle frame.",
            "Only the supplied obstacle is checked; surrounding free space is not observed.",
            "Clearance must include measurement and tracking uncertainty; no uncertainty is inferred.",
            "Steering changes are ideal; speed, braking, and steering-transition dynamics are not modeled.",
            "Original heading is restored at a lateral offset; original lane is not restored.",
            "Continuous swept bounds are conservative; coarse sampling may reject a feasible path.",
        ),
    )
