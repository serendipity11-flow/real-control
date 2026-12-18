"""All parameters of the simulation, the controllers, the task and the evaluation.

Units are SI (m, rad, N, Nm, s) unless the name says otherwise. Vectors over the six Cartesian axes are
ordered (x, y, z, rot x, rot y, rot z) in the world frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field

Vec = tuple[float, ...]


@dataclass(frozen=True)
class SceneConfig:
    """Geometry and contact parameters."""

    timestep: float = 0.001
    peg_width: float = 0.020
    peg_length: float = 0.050
    peg_mass: float = 0.15
    hole_depth: float = 0.030
    clearance: float = 0.0005  # per side
    block_half_width: float = 0.04
    hole_floor_thickness: float = 0.02
    hole_position: Vec = (0.5, 0.0, 0.05)  # nominal centre of the hole opening
    friction: float = 0.4  # nominal sliding friction, peg and hole
    torsional_friction: float = 0.002
    rolling_friction: float = 0.0001  # unused with condim 4
    solref: Vec = (0.004, 1.0)
    solimp: Vec = (0.2, 0.98, 0.0001, 0.5, 2.0)  # low dmin: gradual onset, otherwise the contact chatters
    impratio: float = 10.0  # > 1 reduces slip in the elliptic friction cone


@dataclass(frozen=True)
class ImpedanceConfig:
    """Cartesian impedance controller."""

    damping_ratio: float = 1.0
    # Damping of an axis whose stiffness is zero (pure force control), N s/m.
    force_axis_damping: float = 150.0
    nullspace_stiffness: float = 10.0
    nullspace_damping: float = 4.0


@dataclass(frozen=True)
class PositionConfig:
    """Stiff joint-space PD baseline."""

    kp: Vec = (4500.0, 4500.0, 3500.0, 3500.0, 1500.0, 1500.0, 1500.0)
    kd: Vec = (130.0, 130.0, 100.0, 100.0, 22.0, 22.0, 22.0)
    ik_iterations: int = 5  # per control step, warm-started


@dataclass(frozen=True)
class TaskConfig:
    """Phases, thresholds and per-phase impedance gains."""

    time_limit: float = 60.0
    force_limit: float = 60.0  # on the filtered wrist force
    force_filter_hz: float = 50.0
    success_depth: float = 0.025
    depth_margin: float = 0.0005  # go this much deeper, because the measured contact height is not exact

    # Approach
    start_height: float = 0.05  # above the hole opening
    hover_height: float = 0.005
    approach_time: float = 1.5
    settle_time: float = 0.5

    # Contact
    contact_speed: float = 0.01
    contact_force: float = 4.0
    contact_timeout: float = 5.0

    # Search: Archimedean spiral in x-y with a superposed yaw oscillation
    search_force: float = 8.0
    spiral_pitch: float = 0.0005
    spiral_speed: float = 0.010
    spiral_max_radius: float = 0.005
    spiral_shift_deg: float = 137.5  # start angle changes by this much from sweep to sweep (golden angle)
    yaw_amplitude_deg: float = 2.5
    yaw_frequency_hz: float = 3.0
    drop_distance: float = 0.0004  # must be smaller than press_depth, or a position-held peg never "drops"

    # Insert
    insert_force: float = 15.0
    insert_speed: float = 0.02
    insert_timeout: float = 6.0

    # Depth below the measured contact height that a position controller is asked to hold during the search.
    # (It cannot command a force; the impedance controller ignores this value.)
    press_depth: float = 0.001

    stiffness_free: Vec = (1500.0, 1500.0, 1500.0, 80.0, 80.0, 80.0)
    stiffness_contact: Vec = (2500.0, 2500.0, 400.0, 80.0, 80.0, 80.0)
    stiffness_search: Vec = (3000.0, 3000.0, 0.0, 80.0, 80.0, 200.0)
    stiffness_insert: Vec = (300.0, 300.0, 0.0, 15.0, 15.0, 15.0)


@dataclass(frozen=True)
class RandomizationConfig:
    """Uniform ranges, drawn once per episode from the episode seed."""

    position_error: float = 0.002  # +- in x and y
    yaw_error_deg: float = 2.0
    friction_fraction: float = 0.2


@dataclass(frozen=True)
class EvaluationConfig:
    episodes: int = 50
    base_seed: int = 100  # gains and thresholds were tuned on seeds 1000-1023
    clearances: Vec = (0.0002, 0.0005, 0.001)
    controllers: tuple[str, ...] = ("impedance", "position")


@dataclass(frozen=True)
class Config:
    scene: SceneConfig = field(default_factory=SceneConfig)
    impedance: ImpedanceConfig = field(default_factory=ImpedanceConfig)
    position: PositionConfig = field(default_factory=PositionConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
