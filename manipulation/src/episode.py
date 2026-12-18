"""Run one episode: simulation loop, ground truth and logging."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from src.config import Config
from src.controllers import make_controller
from src.estimator import ContactEstimator, ThresholdEstimator
from src.randomization import EpisodeParameters
from src.robot import HOME, InverseKinematics, Robot, build_model, tool_down
from src.task import PegInHoleTask, Phase


@dataclass
class EpisodeResult:
    """One row of the results CSV. Contact forces are the simulator's net peg-environment force (unfiltered)."""

    controller: str
    clearance_mm: float
    seed: int
    success: bool
    failure_reason: str
    insertion_time: float  # s from the start of the episode to success, NaN on failure
    peak_contact_force: float
    mean_contact_force: float  # over the time steps in contact
    peak_wrist_force: float  # filtered wrist force, the signal the force limit acts on
    final_depth_mm: float
    max_penetration_mm: float
    hole_dx_mm: float
    hole_dy_mm: float
    hole_yaw_deg: float
    friction: float


class GroundTruth:
    """Quantities only the simulator knows."""

    def __init__(self, robot: Robot) -> None:
        self._robot = robot
        self._peg = robot.model.geom("peg").id
        self._hole = robot.model.body("hole").id

    def contact(self) -> tuple[np.ndarray, float]:
        """Net contact force on the peg (world frame) and the largest penetration depth."""
        model, data = self._robot.model, self._robot.data
        total, penetration, wrench = np.zeros(3), 0.0, np.empty(6)
        for i in range(data.ncon):
            contact = data.contact[i]
            if self._peg not in (contact.geom1, contact.geom2):
                continue
            mujoco.mj_contactForce(model, data, i, wrench)
            force = contact.frame.reshape(3, 3).T @ wrench[:3]  # acts on geom2
            total += force if contact.geom2 == self._peg else -force
            penetration = max(penetration, -contact.dist)
        return total, penetration

    def depth(self) -> float:
        """Depth of the peg tip below the hole opening (negative above it)."""
        return float(self._robot.data.xpos[self._hole][2] - self._robot.tip_position[2])


StepCallback = Callable[[Robot, PegInHoleTask], None]


def run_episode(
    config: Config,
    controller_name: str,
    parameters: EpisodeParameters,
    log_path: Path | None = None,
    on_step: StepCallback | None = None,
    estimator: ContactEstimator | None = None,
) -> EpisodeResult:
    """Simulate one insertion attempt. Deterministic for given arguments."""
    scene = replace(config.scene, clearance=parameters.clearance)
    model = build_model(scene, parameters.hole_offset, parameters.hole_yaw, parameters.friction)
    robot, task = Robot(model), PegInHoleTask(config)
    truth = GroundTruth(robot)
    robot.reset(InverseKinematics(model).solve(task.start_position, tool_down(0.0), HOME))
    controller = make_controller(controller_name, config, robot)
    controller.reset(robot)
    if estimator is None:
        estimator = ThresholdEstimator(config.task.contact_force, config.task.force_filter_hz, scene.timestep)
    estimator.reset()

    log: dict[str, list] = defaultdict(list)
    torque = np.zeros(model.nu)
    peak_wrist_force = max_penetration = final_depth = 0.0

    while not task.finished:
        mujoco.mj_step1(model, robot.data)
        wrench = robot.external_wrench()  # from the end of the previous step, i.e. one step old
        estimate = estimator.update(robot.q, robot.dq, wrench, torque)
        phase = task.phase
        setpoint = task.step(robot, wrench, estimate["in_contact"])
        torque = controller.compute(robot, setpoint)
        robot.data.ctrl[:] = torque

        # Estimator inputs and kinematics at the current state ...
        final_depth = truth.depth()
        log["time"].append(robot.data.time)
        log["q"].append(robot.q.copy())
        log["dq"].append(robot.dq.copy())
        log["wrench"].append(wrench)
        log["tau"].append(torque)
        log["peg_position"].append(robot.tip_position.copy())
        log["peg_quaternion"].append(robot.tip_quaternion)
        log["reference_position"].append(setpoint.position)
        log["estimated_contact"].append(estimate["in_contact"])
        log["phase"].append(phase.value)
        log["depth"].append(final_depth)

        # ... and the true contact state, which the solver computes in the second half of the step.
        mujoco.mj_step2(model, robot.data)
        contact_force, penetration = truth.contact()
        log["contact_force"].append(contact_force)
        log["in_contact"].append(bool(np.any(contact_force)))
        peak_wrist_force = max(peak_wrist_force, float(np.linalg.norm(task.force)))
        max_penetration = max(max_penetration, penetration)
        if on_step is not None:
            on_step(robot, task)

    arrays = {key: np.asarray(values) for key, values in log.items()}
    force = np.linalg.norm(arrays["contact_force"], axis=1)
    touching = arrays["in_contact"]
    # The task stops on its own depth estimate; success is judged on the true depth.
    success = task.phase is Phase.DONE and final_depth >= config.task.success_depth
    result = EpisodeResult(
        controller=controller_name,
        clearance_mm=parameters.clearance * 1e3,
        seed=parameters.seed,
        success=success,
        failure_reason="" if success else (task.failure_reason or "wrong_depth"),
        insertion_time=float(robot.data.time) if success else float("nan"),
        peak_contact_force=float(force.max()),
        mean_contact_force=float(force[touching].mean()) if touching.any() else 0.0,
        peak_wrist_force=peak_wrist_force,
        final_depth_mm=final_depth * 1e3,
        max_penetration_mm=max_penetration * 1e3,
        hole_dx_mm=parameters.hole_offset[0] * 1e3,
        hole_dy_mm=parameters.hole_offset[1] * 1e3,
        hole_yaw_deg=float(np.rad2deg(parameters.hole_yaw)),
        friction=parameters.friction,
    )
    if log_path is not None:
        save_log(log_path, arrays, result)
    return result


def save_log(path: Path, arrays: dict[str, np.ndarray], result: EpisodeResult) -> None:
    """One compressed .npz per episode: time series (single precision) plus the result row as meta_* entries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    series = {k: v.astype(np.float32) if v.dtype == np.float64 and k != "time" else v for k, v in arrays.items()}
    meta = {f"meta_{key}": value for key, value in asdict(result).items()}
    np.savez_compressed(path, **series, **meta, phase_names=[phase.name for phase in Phase])
