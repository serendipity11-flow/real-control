import mujoco
import numpy as np
import pytest

from src.config import SceneConfig
from src.robot import HOME, InverseKinematics, Robot, build_model, tool_down
from src.rotations import orientation_error


@pytest.fixture()
def robot() -> Robot:
    robot = Robot(build_model(SceneConfig()))
    robot.reset(HOME)
    return robot


def test_jacobian_matches_finite_differences(robot: Robot) -> None:
    q = HOME + np.array([0.1, -0.2, 0.15, 0.1, -0.1, 0.2, 0.3])
    robot.reset(q)
    jacobian, position, quaternion = robot.jacobian(), robot.tip_position.copy(), robot.tip_quaternion
    step = 1e-6
    for joint in range(7):
        robot.reset(q + step * np.eye(7)[joint])
        linear = (robot.tip_position - position) / step
        angular = orientation_error(robot.tip_quaternion, quaternion) / step
        np.testing.assert_allclose(jacobian[:, joint], [*linear, *angular], atol=1e-5)


def test_inverse_kinematics_reaches_the_target(robot: Robot) -> None:
    target, yaw = np.array([0.5, 0.05, 0.1]), 0.1
    robot.reset(InverseKinematics(robot.model).solve(target, tool_down(yaw), HOME))
    np.testing.assert_allclose(robot.tip_position, target, atol=1e-6)
    np.testing.assert_allclose(orientation_error(tool_down(yaw), robot.tip_quaternion), 0.0, atol=1e-6)


def test_gravity_compensation_holds_the_pose(robot: Robot) -> None:
    robot.model.dof_frictionloss[:] = 0.0  # joint friction alone must not be what holds the arm
    for _ in range(2000):
        mujoco.mj_step1(robot.model, robot.data)
        robot.data.ctrl[:] = robot.bias_forces()
        mujoco.mj_step2(robot.model, robot.data)
    np.testing.assert_allclose(robot.q, HOME, atol=1e-6)


def test_external_wrench_is_zero_in_free_space_and_measures_a_push(robot: Robot) -> None:
    applied = np.array([3.0, -2.0, 5.0])
    for push in (np.zeros(3), applied):
        robot.reset(HOME)
        robot.data.xfrc_applied[robot.model.body("peg").id, :3] = push
        for _ in range(1500):
            mujoco.mj_step1(robot.model, robot.data)
            robot.data.ctrl[:] = robot.bias_forces() + 400.0 * (HOME - robot.q) - 40.0 * robot.dq
            mujoco.mj_step2(robot.model, robot.data)
        np.testing.assert_allclose(robot.external_wrench()[:3], push, atol=0.05)
