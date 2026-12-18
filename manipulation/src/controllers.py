"""Cartesian impedance controller and the stiff position-control baseline.

Both map a `Setpoint` from the task to seven joint torques.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.config import Config, ImpedanceConfig, PositionConfig
from src.robot import InverseKinematics, Robot, pose_error


@dataclass
class Setpoint:
    """Reference for the peg tip. The position controller uses only `position` and `quaternion`."""

    position: np.ndarray
    quaternion: np.ndarray
    stiffness: np.ndarray  # diagonal of K; 0 turns an axis into pure force control
    force: np.ndarray  # feed-forward force of the peg on the world


class Controller(Protocol):
    def reset(self, robot: Robot) -> None: ...

    def compute(self, robot: Robot, setpoint: Setpoint) -> np.ndarray: ...


class ImpedanceController:
    """tau = J^T (K (x_d - x) - D x_dot + f) + bias + null-space torque.

    D_i = 2 zeta sqrt(K_i m_i), where m_i is the effective mass of the arm along axis i (diagonal of the
    task-space inertia). This keeps the damping ratio close to zeta on every axis, whatever the arm posture.
    """

    def __init__(self, config: ImpedanceConfig) -> None:
        self.config = config
        self._q_rest = np.zeros(0)

    def reset(self, robot: Robot) -> None:
        self._q_rest = robot.q.copy()

    def compute(self, robot: Robot, setpoint: Setpoint) -> np.ndarray:
        cfg = self.config
        jac = robot.jacobian()
        mass_inv_jt = np.linalg.solve(robot.mass_matrix(), jac.T)
        task_inertia = np.linalg.inv(jac @ mass_inv_jt)

        # Cartesian spring-damper plus feed-forward force
        stiffness = setpoint.stiffness
        damping = 2.0 * cfg.damping_ratio * np.sqrt(stiffness * np.diag(task_inertia))
        damping = np.where(stiffness > 0.0, damping, cfg.force_axis_damping)
        wrench = stiffness * pose_error(setpoint.position, setpoint.quaternion, robot) - damping * (jac @ robot.dq)
        wrench[:3] += setpoint.force

        # Posture spring, projected so that it produces no acceleration of the peg tip
        posture = cfg.nullspace_stiffness * (self._q_rest - robot.q) - cfg.nullspace_damping * robot.dq
        nullspace = posture - jac.T @ (task_inertia @ (mass_inv_jt.T @ posture))

        torque = jac.T @ wrench + robot.bias_forces() + nullspace
        return np.clip(torque, -robot.torque_limit, robot.torque_limit)


class PositionController:
    """Baseline: inverse kinematics plus a stiff joint-space PD with gravity compensation."""

    def __init__(self, config: PositionConfig, ik: InverseKinematics) -> None:
        self._kp, self._kd = np.array(config.kp), np.array(config.kd)
        self._ik_iterations = config.ik_iterations
        self._ik = ik
        self._q_desired = np.zeros(0)

    def reset(self, robot: Robot) -> None:
        self._q_desired = robot.q.copy()

    def compute(self, robot: Robot, setpoint: Setpoint) -> np.ndarray:
        self._q_desired = self._ik.solve(
            setpoint.position, setpoint.quaternion, self._q_desired, iterations=self._ik_iterations
        )
        torque = self._kp * (self._q_desired - robot.q) - self._kd * robot.dq + robot.bias_forces()
        return np.clip(torque, -robot.torque_limit, robot.torque_limit)


def make_controller(name: str, config: Config, robot: Robot) -> Controller:
    if name == "impedance":
        return ImpedanceController(config.impedance)
    if name == "position":
        return PositionController(config.position, InverseKinematics(robot.model))
    raise ValueError(f"unknown controller: {name}")
