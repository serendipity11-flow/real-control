"""Forward / inverse kinematics of the OpenManipulator-X (4 DOF).

Task-space pose = (x, y, z, pitch): gripper centre point in the base frame [m] (z above the
plate) and tool pitch [rad] below horizontal (0 = pointing forward, pi/2 = pointing down).
pitch = q2 + q3 + q4 for this arm. The IK returns the elbow-up branch.
"""
from __future__ import annotations

import numpy as np


class IKError(ValueError):
    pass


class Kinematics:
    def __init__(self, cfg: dict):
        k = cfg["kinematics"]
        self.r0, self.z0 = k["joint2_offset"]
        (a2, b2), (a3, b3), (a4, b4) = k["link2"], k["link3"], k["link4"]
        self.L2, self.phi2 = np.hypot(a2, b2), np.arctan2(b2, a2)   # elevation of link2 at q=0
        self.L3, self.phi3 = np.hypot(a3, b3), np.arctan2(b3, a3)
        self.L4, self.phi4 = np.hypot(a4, b4), np.arctan2(b4, a4)
        self.lo = np.array([j["min"] for j in cfg["joints"]], float)
        self.hi = np.array([j["max"] for j in cfg["joints"]], float)

    # ------------------------------------------------------------------ FK
    def points_rz(self, q) -> dict[str, np.ndarray]:
        """Planar points (radial, z) of shoulder, elbow, wrist, tip; each (N, 2)."""
        q = np.atleast_2d(np.asarray(q, float))
        q2, q3, q4 = q[:, 1], q[:, 2], q[:, 3]
        sh = np.tile([self.r0, self.z0], (len(q), 1))
        a2 = self.phi2 - q2
        a3 = self.phi3 - (q2 + q3)
        a4 = self.phi4 - (q2 + q3 + q4)
        el = sh + self.L2 * np.stack([np.cos(a2), np.sin(a2)], -1)
        wr = el + self.L3 * np.stack([np.cos(a3), np.sin(a3)], -1)
        tp = wr + self.L4 * np.stack([np.cos(a4), np.sin(a4)], -1)
        return dict(shoulder=sh, elbow=el, wrist=wr, tip=tp)

    def fk(self, q) -> np.ndarray:
        """(N, 4) or (4,) pose [x, y, z, pitch]."""
        q_in = np.asarray(q, float)
        q = np.atleast_2d(q_in)
        tp = self.points_rz(q)["tip"]
        pose = np.stack([tp[:, 0] * np.cos(q[:, 0]), tp[:, 0] * np.sin(q[:, 0]), tp[:, 1],
                         q[:, 1] + q[:, 2] + q[:, 3] - self.phi4], -1)
        return pose[0] if q_in.ndim == 1 else pose

    # ------------------------------------------------------------------ IK
    def ik(self, x: float, y: float, z: float, pitch: float, q1_ref: float = 0.0,
           check_limits: bool = True) -> np.ndarray:
        r = np.hypot(x, y)
        q1 = np.arctan2(y, x) if r > 1e-6 else q1_ref
        a4 = self.phi4 - (pitch + self.phi4)            # tool elevation = -pitch
        wr, wz = r - self.L4 * np.cos(a4), z - self.L4 * np.sin(a4)
        a, b = wr - self.r0, wz - self.z0
        c = (a * a + b * b - self.L2 ** 2 - self.L3 ** 2) / (2 * self.L2 * self.L3)
        if abs(c) > 1.0:
            raise IKError(f"unreachable: wrist at r={wr:.3f}, z={wz:.3f} "
                          f"(distance {np.hypot(a, b):.3f} m from shoulder, max {self.L2 + self.L3:.3f})")
        g = np.arccos(c)                                 # elbow-up branch
        alpha = np.arctan2(b, a) - np.arctan2(-self.L3 * np.sin(g), self.L2 + self.L3 * np.cos(g))
        beta = alpha - g
        q2 = self.phi2 - alpha
        q3 = self.phi3 - beta - q2
        q4 = pitch + self.phi4 - q2 - q3
        q = (np.array([q1, q2, q3, q4]) + np.pi) % (2 * np.pi) - np.pi
        if check_limits:
            bad = (q < self.lo) | (q > self.hi)
            if bad.any():
                j = int(np.argmax(bad))
                raise IKError(f"joint{j + 1} = {q[j]:.3f} rad outside [{self.lo[j]}, {self.hi[j]}] "
                              f"for pose ({x:.3f}, {y:.3f}, {z:.3f}, pitch {pitch:.2f})")
        return q
