"""Quaternion helpers (w, x, y, z), thin wrappers around MuJoCo's mju_* functions."""

from __future__ import annotations

import mujoco
import numpy as np


def multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty(4)
    mujoco.mju_mulQuat(out, a, b)
    return out


def from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    out = np.empty(4)
    mujoco.mju_axisAngle2Quat(out, np.asarray(axis, float), angle)
    return out


def orientation_error(desired: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Rotation vector (axis times angle, world frame) that turns `actual` into `desired`."""
    inverse, out = np.empty(4), np.empty(3)
    mujoco.mju_negQuat(inverse, actual)
    mujoco.mju_quat2Vel(out, multiply(desired, inverse), 1.0)  # takes the short way round
    return out
