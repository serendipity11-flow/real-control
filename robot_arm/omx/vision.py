"""Camera model helpers (config/camera_model.yaml, from omx.camcal capture2 + DLT fit).

    from omx.vision import Camera
    cam = Camera()
    cam.project([[0.18, 0.0, 0.0]])          # robot point (x, y, physical z) -> pixel (u, v)
    cam.pixel_to_xy(640, 400, h=0.0)         # pixel -> (x, y) on the horizontal plane z = h
"""
from __future__ import annotations

import numpy as np
import yaml

from .arm import ROOT

MODEL_FILE = ROOT / "config" / "camera_model.yaml"


class Camera:
    def __init__(self, path=MODEL_FILE):
        m = yaml.safe_load(open(path))
        self.P = np.array(m["P"], float)
        self.d = float(m["rail_above_gripper_centre_m"])
        self.meta = m

    def project(self, X) -> np.ndarray:
        """Physical robot-frame points (N, 3) -> pixels (N, 2)."""
        X = np.atleast_2d(np.asarray(X, float)).copy()
        X[:, 2] -= self.d
        h = (self.P @ np.c_[X, np.ones(len(X))].T).T
        return h[:, :2] / h[:, 2:]

    def pixel_to_xy(self, u: float, v: float, h: float = 0.0) -> np.ndarray:
        """Intersect the pixel's viewing ray with the horizontal plane at physical height h."""
        P, z = self.P, h - self.d
        A = np.array([[P[0, 0] - u * P[2, 0], P[0, 1] - u * P[2, 1]],
                      [P[1, 0] - v * P[2, 0], P[1, 1] - v * P[2, 1]]])
        b = -np.array([(P[0, 2] - u * P[2, 2]) * z + P[0, 3] - u * P[2, 3],
                       (P[1, 2] - v * P[2, 2]) * z + P[1, 3] - v * P[2, 3]])
        return np.linalg.solve(A, b)
