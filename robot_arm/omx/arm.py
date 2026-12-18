"""Configuration, unit conversion and planar kinematics of the OpenManipulator-X."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .dxl import A_PER_UNIT, DUTY_PER_UNIT, RAD_PER_TICK, RAD_S_PER_UNIT

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "omx.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class Motor:
    name: str
    id: int
    zero_tick: int
    sign: int
    lo: float = -np.inf
    hi: float = np.inf


class Arm:
    """Motors = 4 arm joints followed by the gripper (state vector order)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.joints = [Motor(j["name"], j["id"], j["zero_tick"], j["sign"], j["min"], j["max"])
                       for j in cfg["joints"]]
        g = cfg["gripper"]
        self.gripper = Motor(g["name"], g["id"], g["zero_tick"], g["sign"])
        self.motors = self.joints + [self.gripper]
        self.ids = [m.id for m in self.motors]
        self.names = [m.name for m in self.motors]
        self._zero = np.array([m.zero_tick for m in self.motors], float)
        self._sign = np.array([m.sign for m in self.motors], float)
        self.lo = np.array([m.lo for m in self.joints])
        self.hi = np.array([m.hi for m in self.joints])

    # raw (n_motors, 8) -> SI dict of (n_motors,) arrays
    def to_si(self, raw: np.ndarray) -> dict[str, np.ndarray]:
        return dict(
            tick_ms=raw[:, 0], moving=raw[:, 1],
            pwm=raw[:, 2] * DUTY_PER_UNIT * self._sign,
            current=raw[:, 3] * A_PER_UNIT * self._sign,
            dq=raw[:, 4] * RAD_S_PER_UNIT * self._sign,
            q=(raw[:, 5] - self._zero) * RAD_PER_TICK * self._sign,
            voltage=raw[:, 6] * 0.1, temp=raw[:, 7],
        )

    def ticks(self, q_all: np.ndarray) -> dict[int, int]:
        t = np.rint(self._zero + np.asarray(q_all) * self._sign / RAD_PER_TICK).astype(int)
        return dict(zip(self.ids, t.tolist()))

    # ---- planar FK in the arm plane: points (radial r, height z) -------------
    def fk_rz(self, q: np.ndarray) -> dict[str, np.ndarray]:
        k = self.cfg["kinematics"]
        q = np.atleast_2d(q)
        q2, q3, q4 = q[:, 1], q[:, 2], q[:, 3]

        def rot(th, v):  # rotation about +y: positive tilts +z towards +r (forward/down)
            return np.stack([v[0] * np.cos(th) + v[1] * np.sin(th),
                             -v[0] * np.sin(th) + v[1] * np.cos(th)], -1)

        p2 = np.broadcast_to(np.asarray(k["joint2_offset"], float), (len(q), 2))
        elbow = p2 + rot(q2, k["link2"])
        wrist = elbow + rot(q2 + q3, k["link3"])
        tip = wrist + rot(q2 + q3 + q4, k["link4"])
        return dict(shoulder=p2, elbow=elbow, wrist=wrist, tip=tip)

    def tip_xyz(self, q: np.ndarray) -> np.ndarray:
        q = np.atleast_2d(q)
        rz = self.fk_rz(q)["tip"]
        return np.stack([rz[:, 0] * np.cos(q[:, 0]), rz[:, 0] * np.sin(q[:, 0]), rz[:, 1]], -1)
