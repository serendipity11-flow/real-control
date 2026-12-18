"""Peg-in-hole state machine: approach, contact, search, insert, done or failed.

The state machine only uses what a real robot would know: the nominal hole pose, its own kinematics and the wrist
force. Both controllers run the same state machine and get the same reference.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

from src.config import Config
from src.controllers import Setpoint
from src.robot import Robot, tool_down
from src.rotations import orientation_error


class Phase(Enum):
    APPROACH = 0
    CONTACT = 1
    SEARCH = 2
    INSERT = 3
    DONE = 4
    FAILED = 5


class PegInHoleTask:
    def __init__(self, config: Config) -> None:
        self.config = config.task
        self.dt = config.scene.timestep
        self.nominal_hole = np.array(config.scene.hole_position)
        self.start_position = self.nominal_hole + [0.0, 0.0, self.config.start_height]
        self._filter = 1.0 - np.exp(-2.0 * np.pi * self.config.force_filter_hz * self.dt)
        self.reset()

    def reset(self) -> None:
        self.phase = Phase.APPROACH
        self.failure_reason = ""
        self.force = np.zeros(3)  # filtered wrist force
        self._time = 0.0
        self._phase_time = 0.0
        self._position = self.start_position.copy()  # reference of the peg tip
        self._yaw = 0.0
        self._surface_z = float(self.nominal_hole[2])  # replaced by the measured contact height
        self._spiral_angle = 0.0
        self._spiral_radius = 0.0
        self._spiral_direction = 1.0

    @property
    def finished(self) -> bool:
        return self.phase in (Phase.DONE, Phase.FAILED)

    def step(self, robot: Robot, wrench: np.ndarray, in_contact: bool) -> Setpoint:
        """Advance by one control period and return the reference for the controller."""
        self._time += self.dt
        self._phase_time += self.dt
        self.force = self.force + self._filter * (wrench[:3] - self.force)

        if self.phase is Phase.APPROACH:
            setpoint = self._approach()
        elif self.phase is Phase.CONTACT:
            setpoint = self._contact(robot, in_contact)
        elif self.phase is Phase.SEARCH:
            setpoint = self._search(robot)
        else:
            setpoint = self._insert(robot)

        # Safety checks come last so that they override the phase logic.
        if np.linalg.norm(self.force) > self.config.force_limit:
            self._fail("force_limit")
        elif self._time > self.config.time_limit:
            self._fail("hole_not_found" if self.phase is Phase.SEARCH else "timeout")
        return setpoint

    # --- phases -------------------------------------------------------------------------------------------------

    def _approach(self) -> Setpoint:
        """Minimum-jerk motion to just above the nominal hole position."""
        cfg = self.config
        s = min(self._phase_time / cfg.approach_time, 1.0)
        blend = s**3 * (10.0 - 15.0 * s + 6.0 * s**2)
        self._position = self.start_position + [0.0, 0.0, blend * (cfg.hover_height - cfg.start_height)]
        if self._phase_time > cfg.approach_time + cfg.settle_time:
            self._enter(Phase.CONTACT)
        return self._setpoint(cfg.stiffness_free)

    def _contact(self, robot: Robot, in_contact: bool) -> Setpoint:
        """Move down slowly until the estimator reports contact; remember the contact height."""
        cfg = self.config
        self._position[2] -= cfg.contact_speed * self.dt
        if self._surface_z - robot.tip_position[2] > cfg.drop_distance:
            self._start_insert(robot)  # lucky: the peg went straight into the hole
        elif in_contact:
            self._surface_z = float(robot.tip_position[2])
            self._position[2] = self._surface_z - cfg.press_depth
            self._enter(Phase.SEARCH)
        elif self._phase_time > cfg.contact_timeout:
            self._fail("no_contact")
        return self._setpoint(cfg.stiffness_contact)

    def _search(self, robot: Robot) -> Setpoint:
        """Press lightly and sweep a spiral outwards and back, with a yaw oscillation, until the peg drops."""
        cfg = self.config
        # Constant path speed; the lower bound on the radius keeps the angular rate finite at the centre.
        turn = cfg.spiral_speed * self.dt / max(self._spiral_radius, cfg.spiral_pitch)
        self._spiral_angle += turn
        self._spiral_radius += self._spiral_direction * cfg.spiral_pitch * turn / (2.0 * np.pi)
        if self._spiral_radius > cfg.spiral_max_radius:
            self._spiral_direction = -1.0
        elif self._spiral_radius < 0.0:
            self._spiral_radius, self._spiral_direction = 0.0, 1.0
            self._spiral_angle += np.deg2rad(cfg.spiral_shift_deg)  # do not retrace the previous sweep
        direction = np.array([np.cos(self._spiral_angle), np.sin(self._spiral_angle)])
        self._position[:2] = self.nominal_hole[:2] + self._spiral_radius * direction
        yaw_phase = 2.0 * np.pi * cfg.yaw_frequency_hz * self._phase_time
        self._yaw = np.deg2rad(cfg.yaw_amplitude_deg) * np.sin(yaw_phase)

        if self._surface_z - robot.tip_position[2] > cfg.drop_distance:
            self._start_insert(robot)
        return self._setpoint(cfg.stiffness_search, cfg.search_force)

    def _insert(self, robot: Robot) -> Setpoint:
        """Push down; the soft lateral and rotational springs let the walls align the peg."""
        cfg = self.config
        target_depth = cfg.success_depth + cfg.depth_margin
        # Height reference for the position controller; the impedance controller pushes with a force instead.
        lowest = self._surface_z - target_depth - cfg.press_depth
        self._position[2] = max(self._position[2] - cfg.insert_speed * self.dt, lowest)
        if self._surface_z - robot.tip_position[2] >= target_depth:
            self._enter(Phase.DONE)
        elif self._phase_time > cfg.insert_timeout:
            self._fail("jammed")
        return self._setpoint(cfg.stiffness_insert, cfg.insert_force)

    # --- helpers ------------------------------------------------------------------------------------------------

    def _setpoint(self, stiffness: tuple[float, ...], press_force: float = 0.0) -> Setpoint:
        return Setpoint(
            position=self._position.copy(),
            quaternion=tool_down(self._yaw),
            stiffness=np.array(stiffness),
            force=np.array([0.0, 0.0, -press_force]),
        )

    def _start_insert(self, robot: Robot) -> None:
        """The peg is in the hole: make its current pose the new reference."""
        self._position = robot.tip_position.copy()
        self._yaw = orientation_error(robot.tip_quaternion, tool_down(0.0))[2]
        self._enter(Phase.INSERT)

    def _enter(self, phase: Phase) -> None:
        self.phase = phase
        self._phase_time = 0.0

    def _fail(self, reason: str) -> None:
        self.failure_reason = reason
        self._enter(Phase.FAILED)
