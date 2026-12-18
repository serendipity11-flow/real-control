"""Joint-space reference plans (rest -> centre -> experiment -> centre -> rest) and checks."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .arm import Arm


@dataclass
class Plan:
    t: np.ndarray              # (N,) s, uniform grid starting at 0
    q: np.ndarray              # (N, 4) rad, arm joints
    seg: np.ndarray            # (N,) segment label
    info: dict = field(default_factory=dict)
    check_derivatives: bool = True


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x ** 3 * (10 - 15 * x + 6 * x ** 2)  # quintic, zero vel/acc at ends


def envelope(t, total, fade):
    if fade <= 0:
        return np.ones_like(t)
    return smoothstep(t / fade) * smoothstep((total - t) / fade)


def quintic(q0, q1, T, dt):
    t = np.arange(0.0, T, dt)
    return q0 + (q1 - q0) * smoothstep(t / T)[:, None]


def fourier_deviation(t, period, harmonics, amp, rng):
    """Swevers excitation d_j(t) = sum_l a/(wl) sin(wl t) - b/(wl) cos(wl t), scaled to amp_j."""
    wf = 2 * np.pi / period
    l = np.arange(1, harmonics + 1)
    tp = np.linspace(0, period, 4000, endpoint=False)
    D = np.empty((len(t), len(amp)))
    coef = []
    for j, A in enumerate(amp):
        a, b = rng.normal(size=harmonics) / l, rng.normal(size=harmonics) / l
        f = lambda tt: (a / (wf * l) * np.sin(wf * l * tt[:, None])
                        - b / (wf * l) * np.cos(wf * l * tt[:, None])).sum(1)
        s = A / np.abs(f(tp)).max()
        D[:, j] = s * f(t)
        coef.append({"a": (s * a).tolist(), "b": (s * b).tolist()})
    return D, coef


def _wrap(arm: Arm, cfg: dict, q_rest, centre, core_q, core_seg, dt, info, deriv=True) -> Plan:
    Ta = cfg["safety"]["approach_time"]
    parts = [("approach", quintic(q_rest, centre, Ta, dt)), (None, core_q),
             ("return", quintic(centre, q_rest, Ta, dt)),
             ("rest", np.repeat(q_rest[None], int(0.5 / dt), 0))]
    q = np.concatenate([p for _, p in parts])
    seg = np.concatenate([np.asarray(core_seg, dtype=object) if lab is None
                          else np.full(len(p), lab, dtype=object) for lab, p in parts])
    return Plan(np.arange(len(q)) * dt, q, seg, info, deriv)


def build_plan(mode: str, arm: Arm, cfg: dict, q_rest: np.ndarray, dt: float,
               overrides: dict | None = None) -> Plan:
    e = dict(cfg["experiments"][mode], **(overrides or {}))
    centre = np.asarray(cfg["poses"]["centre"], float)
    names = [j.name for j in arm.joints]

    if mode == "fourier":
        T, P, fade = e["period"], e["periods"], e["fade"]
        total = 2 * fade + P * T
        t = np.arange(0.0, total, dt)
        last_err = None
        for seed in range(e["seed"], e["seed"] + e["seed_tries"]):
            D, coef = fourier_deviation(t - fade, T, e["harmonics"], e["amplitude"],
                                        np.random.default_rng(seed))
            core = centre + envelope(t, total, fade)[:, None] * D
            seg = np.where(t < fade, "fade_in", np.where(t >= fade + P * T, "fade_out", "excite"))
            plan = _wrap(arm, cfg, q_rest, centre, core, seg.astype(object), dt,
                         dict(e, mode=mode, seed=seed, coefficients=coef))
            ok, last_err = check_plan(plan, arm, cfg)
            if ok:
                return plan
        raise ValueError(f"no safe Fourier seed in {e['seed_tries']} tries; last: {last_err}")

    if mode in ("chirp", "prbs"):
        j = names.index(e["joint"])
        t = np.arange(0.0, e["duration"], dt)
        if mode == "chirp":
            f0, f1, Tt = e["f0"], e["f1"], e["duration"]
            f = f0 + (f1 - f0) * t / Tt
            phase = 2 * np.pi * (f0 * t + 0.5 * (f1 - f0) / Tt * t ** 2)
            s = cfg["safety"]
            w = 2 * np.pi * f
            A = np.minimum.reduce([np.full_like(t, e["amplitude"]),
                                   0.8 * s["max_joint_speed"] / w, 0.8 * s["max_joint_acc"] / w ** 2])
            d = A * np.sin(phase) * envelope(t, Tt, e["fade"])
            info = dict(mode=mode, **e)
            deriv = True
        else:
            rng = np.random.default_rng(e["seed"])
            d = np.zeros_like(t)
            steps = []
            n0 = int(1.0 / dt)                     # 1 s at centre before/after the steps
            k = n0
            while k < len(t) - n0:
                n = int(rng.uniform(e["min_dwell"], e["max_dwell"]) / dt)
                lvl = rng.choice([-1.0, 1.0]) * e["amplitude"]
                d[k:min(k + n, len(t) - n0)] = lvl
                steps.append([float(t[k]), lvl])
                k += n
            info = dict(mode=mode, steps=steps, **e)
            deriv = False
        core = np.repeat(centre[None], len(t), 0)
        core[:, j] += d
        plan = _wrap(arm, cfg, q_rest, centre, core, np.full(len(t), "excite", object), dt, info, deriv)
        ok, err = check_plan(plan, arm, cfg)
        if not ok:
            raise ValueError(err)
        return plan

    raise ValueError(f"unknown mode {mode}")


def check_plan(plan: Plan, arm: Arm, cfg: dict) -> tuple[bool, str]:
    s = cfg["safety"]
    q = plan.q
    if (q < arm.lo - 1e-9).any() or (q > arm.hi + 1e-9).any():
        j = np.argmax(((q < arm.lo) | (q > arm.hi)).any(0))
        return False, f"joint limit exceeded on {arm.joints[j].name}"
    dt = plan.t[1] - plan.t[0]
    stats = {}
    if plan.check_derivatives:
        v = np.gradient(q, dt, axis=0)
        a = np.gradient(v, dt, axis=0)
        stats.update(max_speed=np.abs(v).max(0).round(3).tolist(), max_acc=np.abs(a).max(0).round(2).tolist())
        if np.abs(v).max() > s["max_joint_speed"]:
            return False, f"speed {np.abs(v).max():.2f} rad/s > {s['max_joint_speed']}"
        if np.abs(a).max() > s["max_joint_acc"]:
            return False, f"acceleration {np.abs(a).max():.1f} rad/s^2 > {s['max_joint_acc']}"
    m = np.isin(plan.seg, ["fade_in", "excite", "fade_out"])
    fk = arm.fk_rz(q[m])
    stats.update(min_tip_height=float(fk["tip"][:, 1].min()), min_wrist_height=float(fk["wrist"][:, 1].min()),
                 min_tip_radius=float(fk["tip"][:, 0].min()))
    plan.info["check"] = stats
    if stats["min_tip_height"] < s["min_tip_height"]:
        return False, f"tip height {stats['min_tip_height']:.3f} m < {s['min_tip_height']}"
    if stats["min_wrist_height"] < s["min_wrist_height"]:
        return False, f"wrist height {stats['min_wrist_height']:.3f} m < {s['min_wrist_height']}"
    if stats["min_tip_radius"] < s["min_tip_radius"]:
        return False, f"tip radius {stats['min_tip_radius']:.3f} m < {s['min_tip_radius']}"
    return True, "ok"
