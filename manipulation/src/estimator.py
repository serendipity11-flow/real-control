"""Contact-state estimator interface and a threshold-based default.

A learned estimator (for example one based on NormFlowSDE) can be plugged in by implementing
`ContactEstimator` and passing it to `run_episode`. The per-episode .npz logs hold its inputs and the ground truth.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class ContactEstimator(Protocol):
    def reset(self) -> None: ...

    def update(self, q: np.ndarray, dq: np.ndarray, wrench: np.ndarray, tau: np.ndarray) -> dict:
        """Return e.g. {"in_contact": bool, "phase": str, "uncertainty": float}."""
        ...


class ThresholdEstimator:
    """Contact is declared when the low-pass filtered wrist force exceeds a threshold."""

    def __init__(self, threshold: float, cutoff_hz: float, timestep: float) -> None:
        self._threshold = threshold
        self._alpha = 1.0 - np.exp(-2.0 * np.pi * cutoff_hz * timestep)
        self._force = np.zeros(3)

    def reset(self) -> None:
        self._force = np.zeros(3)

    def update(self, q: np.ndarray, dq: np.ndarray, wrench: np.ndarray, tau: np.ndarray) -> dict:
        self._force = self._force + self._alpha * (wrench[:3] - self._force)
        magnitude = float(np.linalg.norm(self._force))
        in_contact = magnitude > self._threshold
        # Heuristic, not a calibrated probability: 1 at the threshold, towards 0 far away from it.
        uncertainty = float(np.exp(-abs(magnitude - self._threshold) / self._threshold))
        return {"in_contact": in_contact, "phase": "contact" if in_contact else "free", "uncertainty": uncertainty}
