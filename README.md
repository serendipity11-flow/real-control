# Real control: learning-based control on real and simulated robots

Four robotics projects from 2026: a robot car driven by MPC on a learned model, a study of a
learned imitation policy, a robot arm data and state-estimation bench, and contact-rich
manipulation in simulation. A fifth folder applies the same machine-learning tools to chip design.
Each folder is self-contained, with its own README.

| Folder | What it is | Where it ran |
| --- | --- | --- |
| [`case_studies/`](case_studies/) | Two short case-study reports (PDF) | |
| [`picar/`](picar/) | SunFounder PiCar-X: target approach, obstacle avoidance, and overhead-camera MPC with a learned car model | Physical car (Raspberry Pi) and Windows PC |
| [`robot_arm/`](robot_arm/) | ROBOTIS OpenManipulator-X: data recording for identification, state estimation and optimal control | Physical arm with an overhead camera |
| [`manipulation/`](manipulation/) | Franka FR3 peg-in-hole: Cartesian impedance control compared with position control | MuJoCo simulation only |
| [`chip_design/`](chip_design/) | Open-source chip design flow (OpenROAD, SkyWater 130 nm): a PPA sweep, a calibrated surrogate, design-space search, and the sign-off checks of one layout | SLURM cluster, in a container |

## Case studies

- **[Learned-model MPC on a real robot car](case_studies/mpc_robot_car/mpc_robot_car_case_study.pdf)**
  ([LaTeX source](case_studies/mpc_robot_car/mpc_robot_car_case_study.tex)).
  Two MPC controllers on the PiCar-X: one uses a single-track model with a neural-network
  correction; the other uses NormFlowSDE, a stochastic model with learned noise. Both completed a
  four-obstacle course in 3 of 3 runs without contact. The stochastic controller kept slightly
  more clearance, as simulation had predicted. Code: [`picar/overhead/`](picar/overhead/),
  details in [`picar/OVERHEAD.md`](picar/OVERHEAD.md).
- **[When a deterministic policy is enough: ODE Policy on LIBERO](case_studies/ode_policy/ode_policy_case_study.pdf)**.
  ODE Policy (Jia et al., arXiv:2611.01729) uses one random draw per action chunk. Five samplers
  for that draw were fitted to the same frozen policy: a Gaussian, a Gaussian mixture, a
  normalizing flow, flow matching and diffusion. On LIBERO, all of them reach the same success
  rate as the deterministic policy with no draw: 91.8–93.0 % against 92.8 %. Only the report is
  included here.

## Projects

### `picar/`: PiCar-X robot car
The Python daemon on the Pi owns the hardware and safety. The C++17 or PC-side controllers send
it commands.

1. **Target approach.** The car follows a coloured target and stops on the ultrasonic sensor.
   See [`README.md`](picar/README.md).
2. **Obstacle avoidance.** A timed dogleg manoeuvre and a geometric planner. See
   [`AVOIDANCE.md`](picar/AVOIDANCE.md).
3. **Overhead-camera MPC.** A webcam tracks the car; the PC plans a route and runs MPC on a
   learned model. See [`OVERHEAD.md`](picar/OVERHEAD.md).

The wire protocol and the hardware evidence are in [`PROTOCOL.md`](picar/PROTOCOL.md) and
[`VERIFICATION.md`](picar/VERIFICATION.md).

### `robot_arm/`: OpenManipulator-X
- Dynamixel bus driver and safety-checked trajectories: Fourier, chirp, PRBS and Cartesian tasks.
- Overhead-camera calibration.
- A wipe-task series.
- Analysis scripts for state estimation and wipe conditions.

Raw recordings in `data/` are not included. See [`robot_arm/README.md`](robot_arm/README.md).

### `manipulation/`: peg-in-hole with impedance control
- A torque-level Cartesian impedance controller, written from scratch.
- A spiral search and a contact estimator.
- 150 randomized MuJoCo tasks, run on a SLURM cluster.

At 0.2 mm clearance per side, impedance control succeeded in 42 of 50 trials and position
control in 23. See [`manipulation/README.md`](manipulation/README.md) and the
[report](manipulation/report/peg_in_hole_report.pdf).

### `chip_design/`: PPA surrogate and design-space search on an open chip flow
- A small digital block (`gcd`) goes from Verilog to a routed layout with OpenROAD-flow-scripts, 35 times, over clock period × core utilization.
- A Gaussian-process surrogate predicts slack, area and power, checked for calibration.
- Constrained Bayesian optimization finds the best feasible setting in a median of 14 tool runs, against 20 for random search.
- The best layout (2.8 ns, 60 %) passes logic equivalence, timing, DRC and LVS with the open tools, and computes correctly in gate-level simulation, also with the real gate delays from an SDF file. Checked afterwards at a slow corner (slow transistors, −40 °C, 1.40 V), the same layout fails timing at 2.8 ns and needs a 12.8 ns clock; STA and timing simulation agree on this. Hold passes at the fast corner (+0.344 ns). Rerunning the flow with the slow corner as its target gives a 12 ns layout that passes sign-off and both setup and hold at all three corners.

See [`chip_design/README.md`](chip_design/README.md), which also explains how to tell whether a chip design is good.

## License

- **Code:** MIT, see [`LICENSE`](LICENSE).
- **Reports, figures, photos, videos and data:** CC BY 4.0, see [`LICENSE-docs.md`](LICENSE-docs.md).
- **Third-party material** keeps its own license, see
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). In particular, the Franka FR3 model in
  `manipulation/assets/franka_fr3/` is derived from MuJoCo Menagerie under Apache-2.0, and the
  chip layout in `chip_design/signoff/` contains SkyWater sky130 standard cells under Apache-2.0.
