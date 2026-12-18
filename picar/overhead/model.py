"""Car model: kinematic bicycle with actuator lags, plus a neural-network residual.

Discrete step DT.  Internal state: pose (x, y, theta) of the tracked point (cap
centre), forward speed v and actual steering angle d (deg).  Inputs: the
*effective* command (motor, steering_deg) for that step; the caller applies the
transport delay by shifting the command sequence (see windows()).

  nominal     d'  = d + a_s (steer - d)                      steering servo lag
              v'  = v + a_v (v_ss(motor) - v)                drive lag, v_ss = b0 + b1*motor
              w   = v' tan(k_s (d' + d0)) / L                yaw rate
              v_y = a w                                      cap sits a metres ahead of the rear axle
  residual    (dv, dw, dvy) = scale * MLP(v, d, motor, steer)
              v' += dv,  w += g dw,  v_y += g dvy,  g = tanh(v'/0.03)  (no turning at rest)

The MLP sees only body-frame quantities, so what it learns holds at any position
and heading.  Its output layer starts at zero: before training the model is the
nominal one.
"""
import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

DT = 0.1
STEER_SCALE = 25.0
MOTOR_SCALE = 12.0
SPEED_SCALE = 0.2


class CarModel(nn.Module):
    def __init__(self, wheelbase=0.10, steer_sign=-1.0, hidden=32, delay=1):
        super().__init__()
        self.wheelbase = wheelbase
        self.delay = delay                      # whole steps between sending a command and its effect
        # Raw parameters are O(1) so one learning rate suits all of them.
        self.p_b0 = nn.Parameter(torch.tensor(0.5))     # b0 = 0.1 p_b0   (m/s)
        self.p_b1 = nn.Parameter(torch.tensor(1.0))     # b1 = 0.01 p_b1  (m/s per motor unit)
        self.log_tau_v = nn.Parameter(torch.tensor(math.log(0.3)))
        self.log_tau_s = nn.Parameter(torch.tensor(math.log(0.1)))
        self.k_s = nn.Parameter(torch.tensor(float(steer_sign)))    # sign: +steer = right = clockwise
        self.d0 = nn.Parameter(torch.tensor(0.0))                   # steering trim, deg
        self.p_a = nn.Parameter(torch.tensor(0.5))      # a = 0.1 p_a     (m)
        self.net = nn.Sequential(nn.Linear(4, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 3))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("out_scale", torch.tensor([0.05, 0.5, 0.05]))
        self.use_residual = True

    b0 = property(lambda self: 0.1 * self.p_b0)
    b1 = property(lambda self: 0.01 * self.p_b1)
    a = property(lambda self: 0.1 * self.p_a)

    def nominal_parameters(self):
        return [self.p_b0, self.p_b1, self.log_tau_v, self.log_tau_s, self.k_s, self.d0, self.p_a]

    def v_ss(self, motor):
        # Not clamped here (a clamp would kill the gradient); speed itself is clamped in step().
        return torch.where(motor > 0.5, self.b0 + self.b1 * motor, torch.zeros_like(motor))

    def step(self, pose, v, d, cmd):
        motor, steer = cmd[..., 0], cmd[..., 1]
        d_new = d + (1 - torch.exp(-DT / self.log_tau_s.exp())) * (steer - d)
        v_new = v + (1 - torch.exp(-DT / self.log_tau_v.exp())) * (self.v_ss(motor) - v)
        if self.use_residual:
            r = self.net(torch.stack([v / SPEED_SCALE, d / STEER_SCALE, motor / MOTOR_SCALE,
                                      steer / STEER_SCALE], dim=-1)) * self.out_scale
        else:
            r = torch.zeros(v.shape + (3,), dtype=v.dtype, device=v.device)
        v_new = (v_new + r[..., 0]).clamp(min=0.0)
        gate = torch.tanh(v_new / 0.03)
        w = v_new * torch.tan(torch.deg2rad(self.k_s * (d_new + self.d0))) / self.wheelbase + gate * r[..., 1]
        vy = self.a * w + gate * r[..., 2]
        mid = pose[..., 2] + 0.5 * w * DT
        x = pose[..., 0] + (v_new * torch.cos(mid) - vy * torch.sin(mid)) * DT
        y = pose[..., 1] + (v_new * torch.sin(mid) + vy * torch.cos(mid)) * DT
        return torch.stack([x, y, pose[..., 2] + w * DT], dim=-1), v_new, d_new

    def rollout(self, pose, v, d, cmds):
        """cmds: (B, T, 2) effective (motor, steer).  Returns poses (B, T, 3), final v, d."""
        out = []
        for t in range(cmds.shape[1]):
            pose, v, d = self.step(pose, v, d, cmds[:, t])
            out.append(pose)
        return torch.stack(out, dim=1), v, d

    def save(self, path, **meta):
        torch.save(dict(state=self.state_dict(), wheelbase=self.wheelbase, delay=self.delay,
                        hidden=self.net[0].out_features, use_residual=self.use_residual, dt=DT, meta=meta), path)

    @classmethod
    def load(cls, path):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if abs(blob["dt"] - DT) > 1e-9:
            raise ValueError("model was trained with a different time step")
        model = cls(wheelbase=blob["wheelbase"], hidden=blob["hidden"], delay=blob["delay"])
        model.load_state_dict(blob["state"])
        model.use_residual = blob["use_residual"]
        model.meta = blob.get("meta", {})
        return model.eval()

    def describe(self):
        return (f"v_ss = {self.b0.item():.3f} + {self.b1.item():.4f}*motor m/s, tau_v = {self.log_tau_v.exp().item():.2f} s, "
                f"tau_s = {self.log_tau_s.exp().item():.2f} s, steer gain = {self.k_s.item():+.2f}, "
                f"trim = {self.d0.item():+.2f} deg, cap offset = {self.a.item() * 100:.1f} cm, delay = {self.delay} steps")


class FlowCarModel(nn.Module):
    """NormFlowSDE car model: the single-track step with a stochastic residual.

        r = out_scale * noise_scale * (G(eps; v, d, steer, motor) - G(0; ...)),   eps ~ N(0, I)

    G is a conditional RealNVP transform trained in JAX (nfsde_model.py) and exported by
    nfsde_port.py; this class evaluates the same weights in PyTorch.  A rollout with noise is one
    sample of where the car may go.  The transformed noise is not centred on zero: its mean, which
    depends on speed, steering and command, is the learned correction to the single-track model.
    step() without noise therefore uses the mean residual over a fixed set of noise draws.
    """
    stochastic = True

    def __init__(self, blob):
        super().__init__()
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
        self.wheelbase, self.delay = float(blob["wheelbase"]), int(blob["delay"])
        if abs(float(blob["dt"]) - DT) > 1e-9:
            raise ValueError("model was trained with a different time step")
        self.register_buffer("nominal", f(blob["nominal"]))
        self.register_buffer("scale", f(blob["out_scale"]) * torch.exp(f(blob["log_noise"])))
        self.alpha = float(blob["alpha"])
        self.flips, self.weights = [], []
        for i in range(int(blob["layers"])):
            self.flips.append(bool(blob[f"layer{i}_flip"]))
            self.register_buffer(f"time{i}", f(blob[f"layer{i}_time"]))
            self.weights.append([(f(blob[f"layer{i}_w{j}"]), f(blob[f"layer{i}_b{j}"])) for j in range(3)])
        half = torch.randn(3, 3, generator=torch.Generator().manual_seed(0))
        self.register_buffer("mean_eps", torch.cat([half, -half]))      # antithetic pairs: less sampling error
        self.source = str(blob["source"]) if "source" in blob else ""
        self._traced = {}

    k_s = property(lambda self: self.nominal[4])
    d0 = property(lambda self: self.nominal[5])
    a = property(lambda self: 0.1 * self.nominal[6])

    def _flow(self, eps, state, ctx):
        for i, flip in enumerate(self.flips):
            keep, move = (eps[..., 1:], eps[..., :1]) if flip else (eps[..., :1], eps[..., 1:])
            time = getattr(self, f"time{i}").expand(eps.shape[:-1] + (-1,))
            h = torch.cat([keep, state, ctx, time], dim=-1)
            (w0, b0), (w1, b1), (w2, b2) = self.weights[i]
            raw = torch.tanh(torch.tanh(h @ w0.T + b0) @ w1.T + b1) @ w2.T + b2
            shift, log_scale = raw.chunk(2, dim=-1)
            move = move * torch.exp(self.alpha * torch.tanh(log_scale)) + shift
            eps = torch.cat([move, keep], dim=-1) if flip else torch.cat([keep, move], dim=-1)
        return eps

    def residual(self, v, d, motor, steer, eps):
        state = torch.stack([v / SPEED_SCALE, d / STEER_SCALE, steer / STEER_SCALE], dim=-1)
        ctx = (motor / MOTOR_SCALE)[..., None]
        # G(eps) and G(0) in one pass: the evaluation is dominated by per-call overhead
        both = self._flow(torch.cat([eps, torch.zeros_like(eps)]), torch.cat([state, state]), torch.cat([ctx, ctx]))
        moved, centre = both.chunk(2)
        return self.scale * (moved - centre)

    def mean_residual(self, v, d, motor, steer):
        e = self.mean_eps.reshape((-1,) + (1,) * v.dim() + (3,)).expand((-1,) + v.shape + (3,))
        grow = lambda a: a.expand((len(self.mean_eps),) + a.shape)
        return self.residual(grow(v), grow(d), grow(motor), grow(steer), e).mean(dim=0)

    def step(self, pose, v, d, cmd, eps=None):
        p_b0, p_b1, log_tau_v, log_tau_s, k_s, d0, p_a = self.nominal.unbind()
        motor, steer = cmd[..., 0], cmd[..., 1]
        d_new = d + (1 - torch.exp(-DT / log_tau_s.exp())) * (steer - d)
        v_ss = torch.where(motor > 0.5, 0.1 * p_b0 + 0.01 * p_b1 * motor, torch.zeros_like(motor))
        v_new = v + (1 - torch.exp(-DT / log_tau_v.exp())) * (v_ss - v)
        r = self.mean_residual(v, d, motor, steer) if eps is None else self.residual(v, d, motor, steer, eps)
        v_new = (v_new + r[..., 0]).clamp(min=0.0)
        gate = torch.tanh(v_new / 0.03)
        w = v_new * torch.tan(torch.deg2rad(k_s * (d_new + d0))) / self.wheelbase + gate * r[..., 1]
        vy = 0.1 * p_a * w + gate * r[..., 2]
        mid = pose[..., 2] + 0.5 * w * DT
        x = pose[..., 0] + (v_new * torch.cos(mid) - vy * torch.sin(mid)) * DT
        y = pose[..., 1] + (v_new * torch.sin(mid) + vy * torch.cos(mid)) * DT
        return torch.stack([x, y, pose[..., 2] + w * DT], dim=-1), v_new, d_new

    def rollout(self, pose, v, d, cmds, eps=None):
        """cmds (B, T, 2); eps (B, T, 3) standard normal draws, or None for the mean prediction.

        Sampled rollouts of a given length are traced once (TorchScript) and reused: the controller
        calls this with thousands of paths every 0.1 s, and tracing removes about a third of the time."""
        if eps is not None and not torch.is_grad_enabled():
            steps = cmds.shape[1]
            if steps not in self._traced:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        self._traced[steps] = torch.jit.trace(
                            lambda p, a, b, c, e: self._rollout(p, a, b, c, e), (pose, v, d, cmds, eps), check_trace=False)
                    except Exception:           # tracing is an optimisation only
                        self._traced[steps] = None
            if self._traced[steps] is not None:
                return self._traced[steps](pose, v, d, cmds, eps)
        return self._rollout(pose, v, d, cmds, eps)

    def _rollout(self, pose, v, d, cmds, eps=None):
        out = []
        for t in range(cmds.shape[1]):
            pose, v, d = self.step(pose, v, d, cmds[:, t], None if eps is None else eps[:, t])
            out.append(pose)
        return torch.stack(out, dim=1), v, d

    def describe(self):
        p_b0, p_b1, log_tau_v, log_tau_s, k_s, d0, p_a = (x.item() for x in self.nominal)
        return (f"NormFlowSDE noise on single-track drift: v_ss = {0.1 * p_b0:.3f} + {0.01 * p_b1:.4f}*motor m/s, "
                f"steer gain = {k_s:+.2f}, trim = {d0:+.2f} deg, cap offset = {10 * p_a:.1f} cm, delay = {self.delay} steps")


def load_model(path):
    """A saved car model: .pt = deterministic CarModel, .npz = NormFlowSDE FlowCarModel."""
    if str(path).endswith(".npz"):
        return FlowCarModel(np.load(path, allow_pickle=False)).eval()
    return CarModel.load(path)


# ---------------------------------------------------------------- run logs

LOG_FIELDS = ["t", "x", "y", "theta", "valid", "steer", "motor", "armed"]


class RunLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.stream)
        self.writer.writerow(LOG_FIELDS)

    def row(self, t, pose, steer, motor, armed):
        x, y, th = pose if pose is not None else (0.0, 0.0, 0.0)
        self.writer.writerow([f"{t:.4f}", f"{x:.5f}", f"{y:.5f}", f"{th:.5f}", int(pose is not None),
                              f"{steer:.2f}", f"{motor:.2f}", int(armed)])

    def close(self):
        self.stream.close()


def load_run(path, max_gap=0.25, lead_s=0.5):
    """Resample one run log to the model grid.  Returns dict of arrays (pose NaN where unknown).

    Only the part from lead_s before arming is used.  Before that the car is waiting for the
    operator and may be carried by hand, which would look like motion with the motors off.
    A log that never armed gives None.
    """
    raw = np.genfromtxt(path, delimiter=",", names=True, invalid_raise=False)
    if raw.size < 5:
        return None
    armed_rows = np.nonzero(raw["armed"] > 0.5)[0]
    if armed_rows.size == 0:
        return None
    raw = raw[raw["t"] >= raw["t"][armed_rows[0]] - lead_s]
    if raw.size < 5:
        return None
    t = raw["t"]
    grid = np.arange(t[0], t[-1], DT)
    ok = raw["valid"] > 0.5
    tv = t[ok]
    if tv.size < 5:
        return None
    th = np.unwrap(raw["theta"][ok])
    idx = np.clip(np.searchsorted(tv, grid), 1, tv.size - 1)
    covered = (tv[idx] - tv[idx - 1] <= max_gap) & (grid >= tv[0]) & (grid <= tv[-1])
    pose = np.stack([np.interp(grid, tv, raw["x"][ok]), np.interp(grid, tv, raw["y"][ok]),
                     np.interp(grid, tv, th)], axis=1)
    pose[~covered] = np.nan
    hold = np.clip(np.searchsorted(t, grid, side="right") - 1, 0, t.size - 1)   # zero-order hold
    armed = raw["armed"][hold] > 0.5
    cmd = np.stack([raw["motor"][hold] * armed, raw["steer"][hold]], axis=1)
    return dict(pose=pose, cmd=cmd, name=Path(path).name)


def windows(runs, horizon, delay, min_travel=0.01):
    """Cut rollout windows.  Each: v0, d0, effective commands (T,2), target poses (T,3) in the start frame."""
    v0s, d0s, cmds, targets, groups = [], [], [], [], []
    for g, run in enumerate(runs):
        pose, cmd = run["pose"], run["cmd"]
        for k in range(delay + 1, len(pose) - horizon):
            seg = pose[k - 1:k + horizon + 1]
            if np.isnan(seg).any():
                continue
            eff = cmd[k - delay:k - delay + horizon]            # command acting on step k+t is cmd[k+t-delay]
            if np.linalg.norm(seg[-1, :2] - seg[1, :2]) < min_travel and eff[:, 0].max() < 0.5:
                continue                                        # parked: nothing to learn
            x, y, th = pose[k]
            c, s = math.cos(th), math.sin(th)
            rel = pose[k + 1:k + horizon + 1] - pose[k]
            targets.append(np.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1], rel[:, 2]], axis=1))
            step = pose[k, :2] - pose[k - 1, :2]
            v0s.append(max(0.0, (step[0] * c + step[1] * s) / DT))
            d0s.append(cmd[k - delay - 1, 1])
            cmds.append(eff)
            groups.append((g, k))
    if not v0s:
        raise ValueError("no usable windows: too little tracked motion in the logs")
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    return dict(v0=f(v0s), d0=f(d0s), cmd=f(cmds), target=f(targets), group=np.asarray(groups))


def rollout_error(model, data):
    """Per-step position error (m) and heading error (rad), shape (N, T) each."""
    zero = torch.zeros(len(data["v0"]), 3)
    poses, _, _ = model.rollout(zero, data["v0"], data["d0"], data["cmd"])
    pos = torch.linalg.norm(poses[..., :2] - data["target"][..., :2], dim=-1)
    return pos, poses[..., 2] - data["target"][..., 2]


def loss_fn(model, data, sigma_pos=0.01, sigma_heading=math.radians(2.0)):
    pos, heading = rollout_error(model, data)
    return ((pos / sigma_pos) ** 2).mean() + ((heading / sigma_heading) ** 2).mean()
