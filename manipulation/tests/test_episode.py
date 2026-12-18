from dataclasses import replace
from pathlib import Path

import numpy as np

from src.config import Config, TaskConfig
from src.episode import run_episode
from src.estimator import ThresholdEstimator
from src.randomization import sample_episode


def test_sampling_is_reproducible_and_within_range() -> None:
    config = Config()
    for seed in range(50):
        a = sample_episode(config, seed, 0.0005)
        assert a == sample_episode(config, seed, 0.0005)
        assert max(map(abs, a.hole_offset)) <= 0.002
        assert abs(a.hole_yaw) <= np.deg2rad(2.0)
        assert 0.32 <= a.friction <= 0.48


def test_impedance_episode_succeeds_is_deterministic_and_logged(tmp_path: Path) -> None:
    config = Config()
    parameters = sample_episode(config, 1000, 0.001)
    result = run_episode(config, "impedance", parameters, tmp_path / "log.npz")
    assert result.success and result.final_depth_mm >= 25.0
    assert result.max_penetration_mm < 0.1
    assert run_episode(config, "impedance", parameters) == result
    log = np.load(tmp_path / "log.npz")
    assert log["q"].shape == log["tau"].shape == (len(log["time"]), 7)
    assert log["wrench"].shape[1] == 6 and log["in_contact"].any()


def test_force_limit_ends_the_episode() -> None:
    config = Config(task=replace(TaskConfig(), force_limit=3.0, contact_force=2.0))
    result = run_episode(config, "impedance", sample_episode(config, 1001, 0.0005))
    assert not result.success and result.failure_reason == "force_limit"


def test_threshold_estimator() -> None:
    estimator = ThresholdEstimator(threshold=4.0, cutoff_hz=50.0, timestep=0.001)
    q = np.zeros(7)
    assert not estimator.update(q, q, np.zeros(6), q)["in_contact"]
    for _ in range(100):
        estimate = estimator.update(q, q, np.array([0.0, 0.0, 10.0, 0.0, 0.0, 0.0]), q)
    assert estimate["in_contact"] and estimate["phase"] == "contact"
    estimator.reset()
    assert not estimator.update(q, q, np.zeros(6), q)["in_contact"]


def test_a_position_held_peg_can_trigger_the_drop_detection() -> None:
    task = TaskConfig()
    assert task.drop_distance < task.press_depth
