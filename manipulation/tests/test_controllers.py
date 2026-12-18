import mujoco
import numpy as np
import pytest

from src.config import Config
from src.controllers import Setpoint, make_controller
from src.robot import HOME, InverseKinematics, Robot, build_model, tool_down


def simulate_step(name: str, frictionless: bool) -> tuple[np.ndarray, np.ndarray]:
    """Response of the peg tip height to a 20 mm upward step in free space, and the applied torques."""
    config = Config()
    robot = Robot(build_model(config.scene))
    if frictionless:
        robot.model.dof_frictionloss[:] = 0.0
    start = np.array([0.5, 0.0, 0.15])
    robot.reset(InverseKinematics(robot.model).solve(start, tool_down(0.0), HOME))
    controller = make_controller(name, config, robot)
    controller.reset(robot)
    goal = start + [0.0, 0.0, 0.02]
    setpoint = Setpoint(goal, tool_down(0.0), np.array(config.task.stiffness_free), np.zeros(3))
    heights, torques = [], []
    for _ in range(2000):
        mujoco.mj_step1(robot.model, robot.data)
        torques.append(controller.compute(robot, setpoint))
        robot.data.ctrl[:] = torques[-1]
        mujoco.mj_step2(robot.model, robot.data)
        heights.append(robot.tip_position[2] - start[2])
    return np.array(heights), np.array(torques)


def test_impedance_step_settles_without_oscillation() -> None:
    height, _ = simulate_step("impedance", frictionless=True)
    assert height.max() < 0.02 * 1.02  # less than 2 % overshoot
    np.testing.assert_allclose(height[-500:], 0.02, atol=2e-4)


@pytest.mark.parametrize("name", ["impedance", "position"])
def test_torques_respect_the_limits(name: str) -> None:
    _, torque = simulate_step(name, frictionless=False)
    assert np.all(np.abs(torque) <= [87, 87, 87, 87, 12, 12, 12])


def test_unknown_controller_is_rejected() -> None:
    config = Config()
    with pytest.raises(ValueError):
        make_controller("nope", config, Robot(build_model(config.scene)))
