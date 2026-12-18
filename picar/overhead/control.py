"""Controllers and the supervised run loop shared by collect.py and drive.py."""
from collections import deque
import math

import numpy as np
import torch

from model import DT, RunLog


class Route:
    """Polyline with arc-length parametrisation."""
    def __init__(self, points):
        self.p = np.asarray(points, dtype=np.float64)
        seg = np.linalg.norm(np.diff(self.p, axis=0), axis=1)
        keep = np.r_[True, seg > 1e-6]
        self.p = self.p[keep]
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))]
        self.length = float(self.s[-1])

    def at(self, s):
        s = np.clip(s, 0.0, self.length)
        return np.stack([np.interp(s, self.s, self.p[:, 0]), np.interp(s, self.s, self.p[:, 1])], axis=-1)

    def project(self, point, s_prev=0.0, back=0.05, ahead=0.6):
        grid = np.arange(max(0.0, s_prev - back), min(self.length, s_prev + ahead) + 1e-9, 0.005)
        d = np.linalg.norm(self.at(grid) - np.asarray(point), axis=1)
        return max(s_prev, float(grid[int(np.argmin(d))]))

    @classmethod
    def circle(cls, centre, radius, start_angle=0.0, turns=1.0, clockwise=False):
        a = start_angle + (-1 if clockwise else 1) * np.linspace(0, 2 * math.pi * turns, int(200 * turns) + 1)
        return cls(np.stack([centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)], axis=1))

    @classmethod
    def figure8(cls, centre, radius):
        a = np.linspace(0, 2 * math.pi, 201)
        left = np.stack([centre[0] - radius + radius * np.cos(a), centre[1] + radius * np.sin(a)], axis=1)
        b = math.pi - a
        right = np.stack([centre[0] + radius + radius * np.cos(b), centre[1] + radius * np.sin(b)], axis=1)
        return cls(np.concatenate([left, right[1:]]))


def pursuit_steer(pose, target, wheelbase=0.10, steer_sign=-1.0, limit=25.0):
    """Model-free pure pursuit: steering (deg) that arcs the car through target."""
    x, y, th = pose
    dx, dy = target[0] - x, target[1] - y
    ld = max(math.hypot(dx, dy), 1e-3)
    alpha = (math.atan2(dy, dx) - th + math.pi) % (2 * math.pi) - math.pi
    if abs(alpha) > math.pi / 2:        # target behind: sin(alpha) -> 0 would drive straight away from it
        return float(steer_sign * math.copysign(limit, alpha))
    curvature = 2 * math.sin(alpha) / ld
    return float(np.clip(steer_sign * math.degrees(math.atan(curvature * wheelbase)), -limit, limit))


class Estimator:
    """Speed and steering state in the same convention the model was trained with."""
    def __init__(self):
        self.poses = deque(maxlen=64)       # (t, x, y, theta) valid samples
        self.commands = deque(maxlen=16)    # (motor, steer) per control tick, newest last
        self.last_valid_t = None

    def update(self, t, pose):
        if pose is not None:
            self.poses.append((t,) + tuple(pose))
            self.last_valid_t = t

    def lost_for(self, t):
        return math.inf if self.last_valid_t is None else t - self.last_valid_t

    @property
    def pose(self):
        return self.poses[-1][1:]

    def speed(self):
        t1, x1, y1, th = self.poses[-1]
        for t0, x0, y0, _ in reversed(self.poses):
            if t1 - t0 >= DT * 0.9:
                return max(0.0, ((x1 - x0) * math.cos(th) + (y1 - y0) * math.sin(th)) / (t1 - t0))
        return 0.0

    def steering(self, delay):
        return self.commands[-delay - 1][1] if len(self.commands) > delay else 0.0

    def history(self, delay):
        """The last `delay` commands sent: they are still on their way to the wheels."""
        past = list(self.commands)[-delay:] if delay else []
        return [(0.0, 0.0)] * (delay - len(past)) + past


# The car as seen by the obstacle term: circles of radius BODY_RADIUS centred on the body axis at
# these distances ahead of the tracked marker (m).  Estimated from the car's outline, not measured.
BODY_OFFSETS = (-0.11, -0.04, 0.04)
BODY_RADIUS = 0.09


def obstacle_gap(pose, obstacles, body=BODY_OFFSETS):
    """Smallest distance (m) from a body-circle centre to the surface of any obstacle (x, y, radius).
    The car touches an obstacle when this drops to the body radius."""
    x, y, th = pose
    return min((math.hypot(x + o * math.cos(th) - ox, y + o * math.sin(th) - oy) - r
                for o in body for ox, oy, r in obstacles), default=math.inf)


class MPPI:
    """Sampling MPC on the learned model: follow a route, stay inside the area, keep clear of
    circular obstacles [(x, y, radius), ...] given in the tracker's floor coordinates.

    The route may run straight through an obstacle; the obstacle term pushes the car round it.
    clearance is the extra room kept beyond touching.  With obstacles the default horizon is
    longer, because the car needs about 0.3 m of warning to steer round one."""
    def __init__(self, model, area, motor=(8.0, 12.0), steer_limit=25.0, horizon=None, samples=400,
                 sigma=(1.0, 9.0), margin=0.05, seed=0, obstacles=(), clearance=0.05,
                 body=BODY_OFFSETS, body_radius=BODY_RADIUS, planned=False, particles=1, risk=0.25):
        """planned: the route already goes round the obstacles (plan.py).  The controller then
        keeps to it: it adds candidates that steer along the route, and drops the swerve
        candidates, which would let it choose the other side of an obstacle on its own.

        particles, risk: with a stochastic model (model.FlowCarModel) every candidate is rolled out
        `particles` times with different noise.  Route, progress and area costs are averaged over
        them; the obstacle cost is the average over the worst `risk` fraction of them, so the car
        keeps more room where the model is less sure of its own prediction.  particles=1 uses the
        model's mean prediction, as for a deterministic model."""
        self.planned = planned
        self.particles = particles if getattr(model, "stochastic", False) else 1
        self.worst = max(1, math.ceil(risk * self.particles))
        self.model, self.area, self.margin = model, area, margin
        self.obstacles = torch.tensor(obstacles, dtype=torch.float32).reshape(-1, 3)
        self.body = torch.tensor(body, dtype=torch.float32)
        self.body_radius, self.clearance = body_radius, clearance
        horizon = horizon or (20 if len(self.obstacles) else 12)
        self.low = torch.tensor([motor[0], -steer_limit])
        self.high = torch.tensor([motor[1], steer_limit])
        self.sigma = torch.tensor(sigma)
        self.horizon, self.samples = horizon, samples
        self.gen = torch.Generator().manual_seed(seed)
        self.U = torch.stack([torch.full((horizon,), sum(motor) / 2), torch.zeros(horizon)], dim=1)
        # Swerve candidates: steer one way for a while, then another.  Noise around the previous
        # plan cannot get from "pass on the left" to "pass on the right"; these can.
        levels = (-steer_limit, -steer_limit / 2, 0.0, steer_limit / 2, steer_limit)
        self.swerves = torch.tensor([[a] * n + [b] * (horizon - n) for a in levels for b in levels
                                     for n in (horizon // 4, horizon // 2, 3 * horizon // 4)])

    def warm_up(self, pose, route):
        """Run the controller twice and forget it.  The first calls compile the model rollout and the
        route-following candidates, which takes a second or two: that must happen before the car is
        armed, not on the first control step."""
        nominal, generator = self.U.clone(), self.gen.get_state()
        for _ in range(2):
            self.control(pose, 0.0, 0.0, [(0.0, 0.0)] * self.model.delay, route, 0.0)
        self.U = nominal
        self.gen.set_state(generator)

    @torch.no_grad()
    def control(self, pose, v, d, history, route, s0):
        K, H = self.samples, self.horizon
        eps = torch.randn(K, H, 2, generator=self.gen) * self.sigma
        eps[0] = 0
        eps[1:K // 4] = eps[1:K // 4, :1].expand(-1, H, -1)       # some constant-offset candidates
        U = torch.maximum(torch.minimum(self.U + eps, self.high), self.low)
        if self.planned:
            guides = self._follow(pose, v, d, history, route)
            U[K - len(guides):, :, 1] = guides
            U[K - len(guides):, :, 0] = self.U[:, 0]
        elif len(self.obstacles):
            U[K - len(self.swerves):, :, 1] = self.swerves
        cmds = U
        if history:
            cmds = torch.cat([torch.tensor(history, dtype=torch.float32).expand(K, -1, -1), U], dim=1)
        P, N = self.particles, K * self.particles
        start = torch.tensor(pose, dtype=torch.float32).expand(N, 3)
        if P > 1:
            # The same noise draws for every candidate: candidates are then compared on equal
            # terms, and the difference between two of them is not blurred by sampling luck.
            noise = torch.randn(P, cmds.shape[1], 3, generator=self.gen).repeat(K, 1, 1)
            poses, _, _ = self.model.rollout(start, torch.full((N,), float(v)), torch.full((N,), float(d)),
                                             cmds.repeat_interleave(P, dim=0), noise)
        else:
            poses, _, _ = self.model.rollout(start, torch.full((N,), float(v)), torch.full((N,), float(d)), cmds)
        xy = poses[..., :2]
        grid = np.arange(max(0.0, s0 - 0.1), min(route.length, s0 + 1.2) + 1e-9, 0.01)
        pts = torch.tensor(route.at(grid), dtype=torch.float32)
        dist, idx = torch.cdist(xy.reshape(-1, 2), pts).min(dim=1)
        dist, idx = dist.reshape(N, -1), idx.reshape(N, -1)
        progress = torch.tensor(grid, dtype=torch.float32)[idx[:, -1]] - s0
        x0, y0, x1, y1 = self.area
        m = self.margin
        outside = (torch.relu(x0 + m - xy[..., 0]) + torch.relu(xy[..., 0] - x1 + m)
                   + torch.relu(y0 + m - xy[..., 1]) + torch.relu(xy[..., 1] - y1 + m))
        path_cost = ((dist / 0.03) ** 2).mean(dim=1) - 20 * progress + 1e4 * (outside ** 2).sum(dim=1)
        cost = path_cost.reshape(K, P).mean(dim=1) + 0.5 * ((U[:, 1:, 1] - U[:, :-1, 1]) / 25.0).pow(2).sum(dim=1)
        if len(self.obstacles):
            heading = torch.stack([poses[..., 2].cos(), poses[..., 2].sin()], dim=-1)
            body = xy[:, :, None, :] + self.body[:, None] * heading[:, :, None, :]          # N, steps, body, 2
            gap = (torch.cdist(body.reshape(N, -1, 2), self.obstacles[:, :2]) - self.obstacles[:, 2]) \
                .reshape(N, xy.shape[1], -1).min(dim=2).values                              # N, steps
            hit = 2e4 * torch.relu(self.body_radius + self.clearance - gap).pow(2).sum(dim=1) \
                + 500 * (gap < self.body_radius).sum(dim=1)
            cost = cost + hit.reshape(K, P).topk(self.worst, dim=1).values.mean(dim=1)
        # Temperature: a tenth of the spread between the best and the typical candidate, but never
        # more than one cost unit.  Near obstacles most candidates collide and the spread is in the
        # thousands; without the cap, good candidates on both sides of an obstacle would be averaged
        # into a path through it.
        scale = ((cost.median() - cost.min()) * 0.1).clamp(min=1e-6, max=1.0)
        w = torch.softmax(-(cost - cost.min()) / scale, dim=0)
        self.U = (w[:, None, None] * U).sum(dim=0)
        motor, steer = self.U[0].tolist()
        self.U = torch.cat([self.U[1:], self.U[-1:]], dim=0)
        return steer, motor


def _follow(self, pose, v, d, history, route, looks=(0.10, 0.15, 0.22), gains=(0.8, 1.0, 1.25)):
    """Steering sequences that follow the route: the model is driven forward under pure pursuit
    (aim at the route point `look` metres ahead), once per combination of look-ahead and gain.
    Random steering noise rarely stays inside a gap a few centimetres wide for a whole horizon;
    these candidates do, and the cost then picks among them and the noisy ones as usual."""
    model, H = self.model, self.horizon
    G = len(looks) * len(gains)
    look = torch.tensor(looks).repeat_interleave(len(gains))
    gain = torch.tensor(gains).repeat(len(looks))
    p = torch.tensor(pose, dtype=torch.float32).expand(G, 3)
    v, d = torch.full((G,), float(v)), torch.full((G,), float(d))
    for motor, steer in history:                    # commands already on their way to the wheels
        p, v, d = model.step(p, v, d, torch.tensor([motor, steer]).expand(G, 2))
    if getattr(route, "_grid_points", None) is None:        # the route does not change during a run
        route._grid_points = torch.tensor(route.at(np.arange(0.0, route.length + 1e-9, 0.01)), dtype=torch.float32)
    pts = route._grid_points
    k_s, d0, low, high = model.k_s.item(), model.d0.item(), self.low[1].item(), self.high[1].item()
    ahead = torch.round(look / 0.01).long()         # look-ahead in grid points; past the end, the end

    def pursue(p, v, d, pts, motors):
        out = []
        for t in range(H):
            target = pts[(torch.cdist(p[:, :2], pts).argmin(dim=1) + ahead).clamp(max=pts.shape[0] - 1)]
            dx, dy = target[:, 0] - p[:, 0], target[:, 1] - p[:, 1]
            alpha = torch.atan2(dy, dx) - p[:, 2]
            alpha = torch.atan2(alpha.sin(), alpha.cos())
            curvature = gain * 2 * alpha.sin() / torch.hypot(dx, dy).clamp(min=0.03)
            steer = (torch.rad2deg(torch.atan(curvature * model.wheelbase)) / k_s - d0).clamp(low, high)
            out.append(steer)
            p, v, d = model.step(p, v, d, torch.stack([motors[t].expand(G), steer], dim=1))
        return torch.stack(out, dim=1)

    # Traced once per controller (TorchScript): the loop is many tiny operations, and their
    # per-call overhead is most of its cost.
    if getattr(self, "_pursue", None) is None:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                self._pursue = torch.jit.trace(pursue, (p, v, d, pts, self.U[:, 0].clone()), check_trace=False)
            except Exception:
                self._pursue = pursue
    return self._pursue(p, v, d, pts, self.U[:, 0].clone())


MPPI._follow = _follow


def inside(area, pose, margin=0.0):
    x0, y0, x1, y1 = area
    return x0 + margin <= pose[0] <= x1 - margin and y0 + margin <= pose[1] <= y1 - margin


def run_session(rig, policy, area, log_path, max_seconds=30.0, lost_s=0.4, confirm=False, tail_s=0.8,
                wait_s=120.0, restart_on_latch=False):
    """Drive under supervision.  policy(t, estimator) -> (steer, motor, done) is called every DT.

    Stops on: policy done, time limit, tracking lost, car outside the area, the
    car side disarming (sonar stop, watchdog, deadline), or any key except SPACE.
    Returns the stop reason (lowercase, protocol-safe).

    Before arming it waits up to wait_s for the operator.  With restart_on_latch
    it instead returns "overhead_car_latched" once the car has sat still inside
    the area for 2 s while the car side is latched off (typically a hand passed
    the sonar while placing it), so the caller can restart the daemon.
    """
    log, est = RunLog(log_path), Estimator()
    steer = motor = 0.0
    result = "overhead_aborted"
    try:
        # Never arm blind: the car must be tracked, inside the area, and (real car) confirmed.
        good, t_begin, key, anchor, still_since = 0, None, -1, None, None
        while True:
            t, pose = rig.read()
            t_begin = t if t_begin is None else t_begin
            est.update(t, pose)
            log.row(t, pose, 0.0, 0.0, False)
            good = good + 1 if pose is not None and inside(area, pose) else 0
            if good == 0 or anchor is None or math.dist(pose[:2], anchor) > 0.01:
                anchor, still_since = (None if good == 0 else pose[:2]), t
            status = rig.status()
            latched = bool(status.get("latched") or status.get("fault"))
            if confirm and restart_on_latch and latched and good and t - still_since > 2.0:
                return "overhead_car_latched"
            lines = ("press SPACE to arm and start, any other key to cancel",
                     f"car: {status['reason']}  sonar {status['distance_cm']:.0f} cm",
                     "place the car inside the outline, hands clear" if latched or not good else "") if confirm else ()
            key = rig.show(lines)
            if confirm and key not in (-1, 255):
                if key != 32:
                    return "overhead_cancelled"
                if good >= 10:
                    break
            elif not confirm and good >= 10:
                break
            if t - t_begin > (wait_s if confirm else 5):
                return "overhead_not_ready"
        ok, reason = rig.arm()
        if not ok:
            print(f"arm refused: {reason}")
            return "overhead_arm_refused"
        result, t0, next_control = "overhead_time_limit", None, None
        while True:
            t, pose = rig.read()
            t0 = t if t0 is None else t0
            est.update(t, pose)
            log.row(t, pose, steer, motor, rig.armed)
            if not rig.armed:
                result = "overhead_car_stopped"
                print(f"car side stopped: {rig.status()['reason']}")
                break
            if est.lost_for(t) > lost_s:
                result = "overhead_tracking_lost"
                break
            if pose is not None and not inside(area, pose):
                result = "overhead_left_area"
                break
            if t - t0 > max_seconds:
                break
            if next_control is None or t >= next_control:
                steer, motor, done = policy(t, est)
                if done:
                    result = "overhead_done"
                    break
                est.commands.append((motor, steer))
                rig.send(steer, motor)
                next_control = t + DT if next_control is None or t - next_control > DT else next_control + DT
            key = rig.show((f"steer {steer:+.1f} deg  motor {motor:.1f}  v {est.speed():.2f} m/s",
                            "any key except SPACE stops"))
            # SPACE arms, so it never stops: held a moment too long it auto-repeats, and the repeats
            # queue up and arrive seconds later.  Every other key stops the run.
            if key not in (-1, 255, 32):
                result = "overhead_operator_stop"
                break
    finally:
        rig.stop(result)
        try:
            t_end = None
            while True:                 # record the coast-down
                t, pose = rig.read()
                t_end = t if t_end is None else t_end
                log.row(t, pose, 0.0, 0.0, False)
                rig.show((f"stopped: {result}",))
                if t - t_end > tail_s:
                    break
        finally:
            log.close()
    return result
