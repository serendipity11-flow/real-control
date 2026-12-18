"""Model loading and the model quantities the controllers need."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from src.config import SceneConfig
from src.rotations import from_axis_angle, multiply, orientation_error

SCENE_XML = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"
N_JOINTS = 7
Z_AXIS = np.array([0.0, 0.0, 1.0])
# Elbow-up posture with the flange pointing down; start value for IK.
HOME = np.array([0.0, 0.0, 0.0, -np.pi / 2, 0.0, np.pi / 2, -np.pi / 4])
TOOL_DOWN = np.array([0.0, 1.0, 0.0, 0.0])  # peg axis along -z, peg faces parallel to world x and y


def build_model(
    scene: SceneConfig,
    hole_offset: tuple[float, float] = (0.0, 0.0),
    hole_yaw: float = 0.0,
    friction: float | None = None,
) -> mujoco.MjModel:
    """Compile the scene. `hole_offset` and `hole_yaw` move the true hole away from its nominal pose."""
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    spec.option.timestep = scene.timestep
    spec.option.impratio = scene.impratio

    half_peg = scene.peg_width / 2
    peg = spec.geom("peg")
    peg.size = [half_peg, half_peg, scene.peg_length / 2]
    peg.pos = [0, 0, scene.peg_length / 2]
    peg.mass = scene.peg_mass
    spec.site("peg_tip").pos = [0, 0, scene.peg_length]

    # Two long walls (x) and two short walls (y) between them, so that no wall boxes overlap.
    half_hole, outer, half_depth = half_peg + scene.clearance, scene.block_half_width, scene.hole_depth / 2
    thick, centre = (outer - half_hole) / 2, (outer + half_hole) / 2
    for name, sign in (("wall_px", 1), ("wall_nx", -1)):
        spec.geom(name).size = [thick, outer, half_depth]
        spec.geom(name).pos = [sign * centre, 0, -half_depth]
    for name, sign in (("wall_py", 1), ("wall_ny", -1)):
        spec.geom(name).size = [half_hole, thick, half_depth]
        spec.geom(name).pos = [0, sign * centre, -half_depth]
    half_floor = scene.hole_floor_thickness / 2
    spec.geom("hole_floor").size = [outer, outer, half_floor]
    spec.geom("hole_floor").pos = [0, 0, -scene.hole_depth - half_floor]

    hole = spec.body("hole")
    hole.pos = np.array(scene.hole_position) + [*hole_offset, 0.0]
    hole.quat = from_axis_angle(Z_AXIS, hole_yaw)

    sliding = scene.friction if friction is None else friction
    for geom in [peg, *hole.geoms]:
        geom.condim = 4
        geom.friction = [sliding, scene.torsional_friction, scene.rolling_friction]
        geom.solref = scene.solref
        geom.solimp = scene.solimp
    return spec.compile()


class Robot:
    """The arm with the peg as end effector. All Cartesian quantities are in the world frame."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self._tip = model.site("peg_tip").id
        self._ft_site = model.site("wrist_ft").id
        self._peg_mass = float(model.body("peg").mass[0])
        self._peg_com = model.body("peg").ipos.copy()  # relative to the F/T site
        self.torque_limit = model.actuator_ctrlrange[:, 1].copy()

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[:N_JOINTS]

    @property
    def dq(self) -> np.ndarray:
        return self.data.qvel[:N_JOINTS]

    @property
    def tip_position(self) -> np.ndarray:
        return self.data.site_xpos[self._tip]

    @property
    def tip_quaternion(self) -> np.ndarray:
        out = np.empty(4)
        mujoco.mju_mat2Quat(out, self.data.site_xmat[self._tip])
        return out

    def jacobian(self) -> np.ndarray:
        """6x7 Jacobian of the peg tip: linear velocity on top, angular velocity below."""
        linear, angular = np.empty((3, self.model.nv)), np.empty((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, linear, angular, self._tip)
        return np.vstack([linear, angular])

    def mass_matrix(self) -> np.ndarray:
        mass = np.empty((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, self.data, mass)
        return mass

    def bias_forces(self) -> np.ndarray:
        """Gravity, Coriolis and centrifugal joint torques."""
        return self.data.qfrc_bias[:N_JOINTS]

    def external_wrench(self) -> np.ndarray:
        """Contact wrench acting on the peg (force, torque about the wrist), from the wrist sensor.

        The sensor reports what the tool applies to the peg. In quasi-static motion this balances the peg weight
        and the contact wrench, so contact = -sensor - weight. Peg inertia is not compensated.
        """
        rotation = self.data.site_xmat[self._ft_site].reshape(3, 3)
        force = rotation @ self.data.sensor("wrist_force").data
        torque = rotation @ self.data.sensor("wrist_torque").data
        weight = self._peg_mass * self.model.opt.gravity
        return np.concatenate([-force - weight, -torque - np.cross(rotation @ self._peg_com, weight)])

    def reset(self, q: np.ndarray) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:N_JOINTS] = q
        mujoco.mj_forward(self.model, self.data)


class InverseKinematics:
    """Damped least-squares IK for the peg tip on a private copy of the state."""

    def __init__(self, model: mujoco.MjModel, damping: float = 1e-4) -> None:
        self._robot = Robot(model)
        self._damping = damping

    def solve(
        self,
        position: np.ndarray,
        quaternion: np.ndarray,
        q_start: np.ndarray,
        iterations: int = 50,
        tolerance: float = 1e-7,
    ) -> np.ndarray:
        robot = self._robot
        q = np.array(q_start, float)
        for _ in range(iterations):
            robot.data.qpos[:N_JOINTS] = q
            mujoco.mj_kinematics(robot.model, robot.data)
            mujoco.mj_comPos(robot.model, robot.data)  # needed by mj_jacSite
            error = pose_error(position, quaternion, robot)
            if np.linalg.norm(error) < tolerance:
                break
            jac = robot.jacobian()
            q = q + jac.T @ np.linalg.solve(jac @ jac.T + self._damping * np.eye(6), error)
        return q


def pose_error(position: np.ndarray, quaternion: np.ndarray, robot: Robot) -> np.ndarray:
    """6-D error (desired minus actual): position difference and rotation vector."""
    return np.concatenate([position - robot.tip_position, orientation_error(quaternion, robot.tip_quaternion)])


def tool_down(yaw: float) -> np.ndarray:
    """Peg pointing down, rotated by `yaw` about the world z axis."""
    return multiply(from_axis_angle(Z_AXIS, yaw), TOOL_DOWN)
