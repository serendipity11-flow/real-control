"""Servo position-loop gain tuning test.

    python -m omx.tune [--yes] [--dry-run]      run all gain sets
    python -m omx.tune --analyse data/<run>     re-analyse a finished run

Each gain set tracks the same slow 4-joint sine around the ready pose (all joints at once,
phase-shifted), so stick-slip, lag and overshoot can be compared. Gains are raw Dynamixel units:
Kp = P/128, Ki = I/65536, Kd = D/16 (PWM per encoder tick); FF1/FF2 = velocity/acceleration
feedforward (act on the servo's internal profile trajectory).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .session import Robot
from .trajectories import envelope

GAIN_SETS = {
    "A_default":   {"P": 800,  "I": 0,   "D": 0},
    "B_I":         {"P": 800,  "I": 300, "D": 0},
    "C_I_D":       {"P": 800,  "I": 300, "D": 400},
    "D_hiP_I_D":   {"P": 1500, "I": 300, "D": 400},
    "E_I_FF1":     {"P": 800,  "I": 300, "D": 0, "FF1": 200},
    "A_repeat":    {"P": 800,  "I": 0,   "D": 0},
}
_OTHERS = {"joint2": {"P": 800, "I": 300, "D": 0}, "joint3": {"P": 800, "I": 300, "D": 0},
           "joint4": {"P": 800, "I": 300, "D": 0}}
# Round 2: base joint only (4.5 Hz limit cycle in round 1), other joints at the round-1 winner.
GROUPS = {
    "all": GAIN_SETS,
    "joint1": {
        "J1_ref":        {"joint1": {"P": 800, "I": 300, "D": 0}, **_OTHERS},
        "J1_P400":       {"joint1": {"P": 400, "I": 150, "D": 0}, **_OTHERS},
        "J1_D1500":      {"joint1": {"P": 800, "I": 300, "D": 1500}, **_OTHERS},
        "J1_P400_D1000": {"joint1": {"P": 400, "I": 150, "D": 1000}, **_OTHERS},
        "J1_P250_I0":    {"joint1": {"P": 250, "I": 0, "D": 0}, **_OTHERS},
    },
}
RESET = {"FF1": 0, "FF2": 0}
AMP = np.array([0.20, 0.15, 0.15, 0.20])
FREQ = 0.15
PHASE = np.array([0.0, 0.5, 1.0, 1.5]) * np.pi
CYCLES, FADE = 2, 1.5


def sine_plan(centre, dt):
    T = CYCLES / FREQ + 2 * FADE
    t = np.arange(0, T, dt)
    w = envelope(t, T, FADE)[:, None]
    return centre + w * AMP * np.sin(2 * np.pi * FREQ * t[:, None] + PHASE), t


def analyse(run: Path, sets: dict = GAIN_SETS) -> dict:
    with open(run / "joints.csv") as f:
        rows = list(csv.DictReader(f))
    res = {}
    for name in sets:
        r = [x for x in rows if x["seg"] == f"tune_{name}"]
        if not r:
            continue
        t = np.array([float(x["t"]) for x in r])
        keep = (t - t[0] > FADE) & (t[-1] - t > FADE)          # skip fade-in/out
        out = {}
        for j in range(1, 5):
            qc = np.array([float(x[f"joint{j}_q_cmd"]) for x in r])
            q = np.array([float(x[f"joint{j}_q"]) for x in r])
            v = np.array([float(x[f"joint{j}_dq"]) for x in r])
            vc = np.gradient(qc, t)
            e = (q - qc)[keep]
            mov = keep & (np.abs(vc) > 0.2 * np.abs(vc).max())
            stuck = float(((np.abs(v) < 0.03) & mov).sum() / max(1, mov.sum()))
            # roughness: rms of measured-minus-commanded velocity (stick-slip / buzz)
            rough = float(np.sqrt(np.mean((v - vc)[keep] ** 2)))
            over = float(np.abs(v[keep]).max() / np.abs(vc[keep]).max())
            # limit-cycle amplitude: rms of the error after removing its slow (>0.5 s) trend
            k = max(1, int(0.5 / np.median(np.diff(t))))
            slow = np.convolve(q - qc, np.ones(k) / k, mode="same")
            osc = float(np.sqrt(np.mean(((q - qc) - slow)[keep] ** 2)))
            out[f"joint{j}"] = dict(stuck=round(stuck, 3), err_rms=round(float(np.sqrt(np.mean(e ** 2))), 4),
                                    err_max=round(float(np.abs(e).max()), 4), bias=round(float(e.mean()), 4),
                                    vel_rough=round(rough, 4), peak_vel_ratio=round(over, 2),
                                    osc_rms=round(osc, 4))
        res[name] = out
    print(f"\n{'set':12s} " + "  ".join(f"{'joint' + str(j):>34s}" for j in range(1, 5)))
    print(f"{'':12s} " + "  ".join(f"{'stuck  e_rms  bias  rough   osc':>34s}" for _ in range(4)))
    for name, out in res.items():
        cells = [f"{o['stuck']:5.0%} {o['err_rms']:6.3f} {o['bias']:+6.3f} {o['vel_rough']:6.3f} {o['osc_rms']:5.4f}"
                 for o in out.values()]
        print(f"{name:14s} " + "  ".join(f"{c:>34s}" for c in cells))
    tag = "" if sets is GAIN_SETS else "_" + next(iter(sets)).split("_")[0].lower()
    (run / f"tuning_results{tag}.json").write_text(json.dumps(dict(gain_sets=sets, results=res), indent=1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--analyse", type=Path)
    ap.add_argument("--group", choices=list(GROUPS), default="all")
    a = ap.parse_args(argv)
    sets = GROUPS[a.group]
    if a.analyse:
        analyse(a.analyse, sets)
        return 0
    if not a.dry_run and not a.yes and input("The arm will MOVE. Type 'go': ").strip() != "go":
        return 1
    with Robot(tag="tune", camera=not a.no_camera, dry_run=a.dry_run) as rob:
        Q, t = sine_plan(rob.q_cmd.copy(), rob.dt)
        print(f"  each set: {t[-1]:.1f} s sine, amplitudes {AMP} rad at {FREQ} Hz")
        for name, g in sets.items():
            rob.move_joints(Q[0], T=1.0, seg="tune_settle")
            if any(k.startswith("joint") for k in g):
                rob.set_gains({j: {**RESET, **v} for j, v in g.items()})
            else:
                rob.set_gains({**RESET, **g})
            rob.hold(1.0, seg="tune_settle")
            print(f"  {name}: {g}", flush=True)
            rob.follow(Q, seg=f"tune_{name}")
        run = None if a.dry_run else rob.out
    if run is not None:
        analyse(run, sets)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
