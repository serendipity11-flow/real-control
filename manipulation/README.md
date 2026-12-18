# Peg-in-hole with Cartesian impedance control

A simulated Franka FR3 inserts a square peg into a tight hole whose exact position and yaw it does not know. It feels
its way: touch the surface, search in a spiral, and let the peg align itself while pushing it in. The project compares
a torque-level **Cartesian impedance controller**, written from scratch, with a **stiff position controller** on the
same 150 randomized tasks in MuJoCo.

| ![Impedance control: inserted](report/figures/impedance_end.png) | ![Position control: force limit](report/figures/position_end.png) |
|---|---|
| Impedance control: inserted ([video](results/videos/impedance_0.2mm_seed139.mp4)) | Position control: stopped at the force limit ([video](results/videos/position_0.2mm_seed139.mp4)) |

**In short:** at 0.2 mm clearance per side, impedance control succeeds in 42 of 50 trials and position control in 23.
At 0.5 and 1.0 mm both succeed almost always and position control is faster, but its peak contact force is about 75 %
higher. Full analysis: **[report (PDF, 4 pages)](report/peg_in_hole_report.pdf)**.

## Task

- **Peg and hole:** 20 x 20 x 50 mm peg, 30 mm deep hole, clearance 0.2, 0.5 or 1.0 mm per side.
- **Unknown to the robot:** hole position (up to ±2 mm in x and y), yaw (up to ±2°) and friction (±20 %).
- **Available to the robot:** the nominal hole pose, its joint measurements and a wrist force/torque sensor.
- **Success:** at least 25 mm deep within 60 s. Exceeding 60 N at the wrist ends the trial as a failure.

## Repository

```
assets/    scene and torque-actuated FR3 model (derived from MuJoCo Menagerie)
src/       robot model, controllers, task state machine, randomization, contact estimator, logging
scripts/   run one episode, evaluate, analyze, plot, render videos
tests/     Jacobian, inverse kinematics, gravity compensation, step response, full episodes
slurm/     container build and job scripts for the cluster runs
results/   result tables, figures, videos
report/    technical report
```

Start reading with [src/controllers.py](src/controllers.py) and [src/task.py](src/task.py). All parameters are in
[src/config.py](src/config.py).

## Results

**All results are from simulation (MuJoCo 4.2.0). Nothing was run on a real robot.**

Both controllers run the same state machine on the same 50 randomized holes per clearance (seeds 100–149).
Gains and thresholds were tuned for both controllers on separate seeds (1000–1023).

| Clearance per side | Controller | Success | 95 % CI | Median time to success | Median peak contact force | Failures |
|---|---|---|---|---|---|---|
| 0.2 mm | impedance | **42/50 (84 %)** | 71–92 % | 24.0 s | **31 N** | 7 hole not found, 1 time-out |
| 0.2 mm | position | 23/50 (46 %) | 33–60 % | 33.9 s | 48 N | 20 hole not found, 7 force limit |
| 0.5 mm | impedance | 50/50 (100 %) | 93–100 % | 10.5 s | **26 N** | – |
| 0.5 mm | position | 49/50 (98 %) | 90–100 % | 6.1 s | 46 N | 1 force limit |
| 1.0 mm | impedance | 50/50 (100 %) | 93–100 % | 7.5 s | **25 N** | – |
| 1.0 mm | position | 49/50 (98 %) | 90–100 % | 4.7 s | 43 N | 1 force limit |

What this shows:

- **Tight fit (0.2 mm):** impedance control succeeds clearly more often. On 22 holes only impedance control succeeded,
  on 3 only position control did.
- **Looser fits (0.5 and 1.0 mm):** the success rates are practically equal, and position control is faster. The
  advantage of impedance control there is force: its median peak contact force is a little over half as large. The
  difference comes from the first contact and the search; during insertion it pushes harder than position control.
- **Limits of the impedance controller:** it still fails in 8 of 50 episodes at 0.2 mm. A square peg with that clearance
  only fits if the yaw error is below about 1.2°, so position and yaw must be right at the same moment, and the search
  does not always get there within 60 s.

![Success rate](results/figures/success_rate.png)

![Peak contact force](results/figures/peak_force.png)

![Wrist force over time](results/figures/force_over_time.png)

The force curves show, for each controller, the episode closest to its median peak force (0.5 mm clearance, so the two
seeds differ). Insertion times: [histogram](results/figures/insertion_time.png). All numbers:
[summary.csv](results/summary.csv).

**Videos** (same hole, 0.2 mm clearance, seed 139, chosen because it shows the difference; it is not an average case):

- [Impedance control: inserted after 6.5 s, peak contact force 24 N](results/videos/impedance_0.2mm_seed139.mp4)
- [Position control: stopped at the 60 N force limit](results/videos/position_0.2mm_seed139.mp4)

## How it works

- **Impedance controller** ([src/controllers.py](src/controllers.py)):
  `tau = J^T (K (x_d - x) - D x_dot + f) + bias + null-space torque`. While searching and inserting, the vertical
  stiffness is zero and the peg is pushed with a constant force (8 N, then 15 N).
- **Damping:** `D = 2 zeta sqrt(K m)`, with `m` the effective mass of the arm along each axis. Without `m`, the damping
  ratio would depend on the arm posture.
- **Search:** a spiral (pitch 0.5 mm, radius up to 5 mm) combined with a ±2.5° yaw oscillation. It sweeps out and back
  until the peg drops, and starts each sweep at a different angle.
- **Baseline:** inverse kinematics and a stiff joint-space PD. It gets the same search and contact detection. Since it
  cannot command a force, it holds the peg reference 1 mm below the measured surface; this value gave it the best
  overall success rate on the tuning seeds.

## Contact parameters

| Parameter | Value |
|---|---|
| Time step, integrator | 1 ms, `implicitfast` |
| Friction cone, `condim`, `impratio` | elliptic, 4, 10 |
| Sliding friction | 0.4 ± 20 % per episode |
| `solref` | 0.004, 1 |
| `solimp` | 0.2, 0.98, 0.0001, 0.5, 2 |
| Largest penetration in all 300 episodes | 0.085 mm |

The low first `solimp` value matters. With 0.95, the contact switched on and off every few milliseconds and produced
force spikes several times larger than the actual pressing force.

## Run it

```
pip install -r requirements.txt
python -m pytest
python scripts/evaluate.py        # 300 episodes; about 2 minutes on 16 cores; writes about 1 GB of logs (--no-logs to skip)
python scripts/make_plots.py
python scripts/analyze.py         # statistics used in the report (needs the logs)
python scripts/run_episode.py --controller impedance --clearance-mm 0.5 --seed 100 --video out.mp4
```

On Linux without a display, set `MUJOCO_GL=egl` or `osmesa` for videos. The published results were computed in a
container on a SLURM cluster, CPU only: see [slurm/](slurm/), with exact package versions in
[slurm/requirements.lock.txt](slurm/requirements.lock.txt).

## Limitations

- The Menagerie FR3 model has no hand. The peg is fixed to the flange through a simple cylindrical mount, so there is
  no grasp that could slip.
- The sensors are ideal (no noise, no delay beyond one time step), and the height of the hole is not randomized.
- The contact forces depend on the contact parameters above. Compare them between the controllers; do not read them as
  predictions for real hardware.
- `ThresholdEstimator` detects contact for the state machine. A learned estimator can replace it through the
  `estimator` argument of `run_episode`; its `uncertainty` output is a heuristic, not a calibrated probability.

## Third-party material

The robot model in `assets/franka_fr3` is derived from the
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `franka_fr3` model (Apache-2.0, see
[its license](assets/franka_fr3/LICENSE)). The changes are listed at the top of
[fr3_torque_peg.xml](assets/franka_fr3/fr3_torque_peg.xml).
