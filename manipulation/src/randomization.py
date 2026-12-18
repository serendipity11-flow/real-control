"""Per-episode randomization of the hole pose and the friction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import Config


@dataclass(frozen=True)
class EpisodeParameters:
    """What is different in this episode. The controllers and the task never see these values."""

    seed: int
    clearance: float
    hole_offset: tuple[float, float]
    hole_yaw: float
    friction: float


def sample_episode(config: Config, seed: int, clearance: float) -> EpisodeParameters:
    """The same seed gives the same hole pose and friction for every controller and clearance."""
    ranges = config.randomization
    dx, dy, yaw, friction = np.random.default_rng(seed).uniform(-1.0, 1.0, size=4).tolist()
    return EpisodeParameters(
        seed=seed,
        clearance=clearance,
        hole_offset=(dx * ranges.position_error, dy * ranges.position_error),
        hole_yaw=float(np.deg2rad(yaw * ranges.yaw_error_deg)),
        friction=config.scene.friction * (1.0 + friction * ranges.friction_fraction),
    )
