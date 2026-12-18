# Overhead-camera control of the PiCar-X with a learned car model

A webcam above the floor tracks the car. A controller on the Windows PC plans a route round
obstacles it sees in the camera image and drives the car along it through the Pi daemon, using
a model of the car learned from its own driving data. Two models can be used: a single-track
(bicycle) model with a neural-network correction, and the same single-track model with
NormFlowSDE noise, which also predicts how uncertain its own prediction is.

```
 webcam ─> tracker ─> car pose ─┐
   (PC)    obstacles ─> planner ─┴─> MPC on the learned model ──┐
                         (PC)              (PC)                 │ steering, motor (10 Hz)
                                                                v
        Pi: overhead_daemon.py  <── SSH tunnel ──  rig.PiLink
            caps, watchdog, sonar stop, 60 s deadline
```

**Status (2026-11-16).** Everything below has run on the physical car. Both controllers drove
the same four-obstacle course three times each without touching an obstacle (see "Results").
Nothing runs on the Pi except the daemon: the model, the planner and the controller are on the PC.

## Files

| File | Runs on | Purpose |
| --- | --- | --- |
| `python/overhead_safety.py`, `python/overhead_daemon.py`, `overhead.json` | Pi | Hardware daemon and its interlock for an external controller |
| `tools/tcp_unix_relay.py` | Pi | Fallback only, if SSH cannot forward the Unix socket |
| `overhead/tracker.py` | PC | Webcam, marker detection, pixel-to-floor mapping, preview |
| `overhead/calibrate.py` | PC | Floor marks and car marker geometry |
| `overhead/obstacles.py` | PC | Finds flat obstacles on the floor in the camera image |
| `overhead/plan.py` | PC | Drivable route round the obstacles (hybrid A*) |
| `overhead/model.py` | PC | The two car models; run-log format |
| `overhead/control.py` | PC | MPC (MPPI), pure pursuit, supervised run loop |
| `overhead/rig.py` | PC | Pi link, real rig, simulator |
| `overhead/collect.py`, `train.py`, `drive.py` | PC | Collect data, fit the model, drive |
| `overhead/report.py`, `compare.py` | PC | Figure for one run; comparison of several runs |
| `overhead/compare_series.sh`, `wait_for_start.py` | PC | A series of runs from the same start |
| `overhead/nfsde_export.py`, `nfsde_model.py`, `nfsde_port.py` | PC | Train and export the NormFlowSDE model |
| `tests/test_overhead_pc.py` | PC | 28 tests of the PC side against a simulator |

Three Python environments are used, all on the PC:

| Environment | For | Contents |
| --- | --- | --- |
| `picar_target\.venv-overhead` | everything that touches the car | Python 3.12, NumPy, OpenCV, CPU PyTorch (`overhead/requirements.txt`) |
| `picar_target\.venv-nfsde` | training the NormFlowSDE model | JAX 0.10.0, Equinox 0.13.7, Diffrax 0.7.2, Optax 0.2.8, and the other packages the NormFlowSDE repository imports |
| the plotting environment | `report.py`, `compare.py` | NumPy, Matplotlib |

Commands below are run from `picar_target\overhead` with `..\.venv-overhead\Scripts\python.exe`
unless another environment is named.

## The car as the camera sees it

- **Markers.** An orange disc on a post and two smaller orange strips behind it, all at the same
  height. The disc gives the position; the direction from the midpoint of the strips to the disc
  gives the heading. The tracker requires the three to form the calibrated triangle, accepts a
  paler orange for the strips (they are lit by the car's LEDs), and drops any frame whose pose
  jumps further than the car can move (4 cm or 15 degrees in one frame).
- **Height correction.** The disc is 9.9 cm above the floor and the camera looks at a slant, so
  the disc appears further from the camera than the floor point under it. With the lens height
  (1.36 m), the floor point under the lens and the disc height in `calibration.json`, the tracker
  reports the floor point under the disc. Obstacles, the route and the car are then in one frame.
  The lens position was solved from the four floor marks; the solved height agrees with the
  measured one within 1 cm.
- **Coordinates.** Metres on the floor. The four floor marks are the corners of a 1 m square:
  yellow (0, 0), blue (1, 0), pink (1, 1), green (0, 1).

If the camera moves, redo the floor calibration (and check the car calibration). A shift of a
few pixels matters: 8 pixels is about 1 cm.

## The models

State: pose of the floor point under the disc, forward speed `v`, steering angle `d`. One step
is 0.1 s. Commands act one step late (fitted transport delay).

- **Single-track part** (7 fitted numbers): first-order steering and drive lags, steady speed
  `v_ss = b0 + b1*motor`, yaw rate `v*tan(k*(d + trim))/L`, and the sideways motion of the disc
  from sitting ahead of the rear axle.
- **Current model** (`model.pt`, `CarModel`): single-track plus a small MLP on `(v, d, motor,
  steer)` that corrects speed, yaw rate and sideways velocity. Deterministic.
- **NormFlowSDE model** (`flowcar.npz`, `FlowCarModel`): single-track as a fixed drift, plus
  noise drawn every step and passed through a conditional RealNVP transform from the NormFlowSDE
  repository. One rollout is one sample of where the car may go. The transformed noise is not
  centred on zero: its mean, which depends on speed, steering and command, is the learned
  correction to the single-track model, and its scatter is the uncertainty. No separate
  correction network is needed.

Training cuts the logs into 1.5 s windows and rolls the model forward from each window's start
with the logged commands. The current model minimises position and heading error; the
NormFlowSDE model minimises the energy score of its sampled paths, which rewards a spread that
matches the real scatter. Every fifth run is held out whole (`train.py --holdout runs`).

Held-out error at 1.5 s, 116 windows from six runs (30 runs, two minutes of driving in all):

| Model | Position | Heading | Truth inside its 90 % interval |
| --- | --- | --- | --- |
| Single-track alone | 2.4 cm | 3.7 deg | – |
| Single-track + network | 1.4 cm | 2.2 deg | – |
| Single-track + NormFlowSDE noise (3 seeds) | 1.3–1.4 cm | 1.9–2.0 deg | 85–92 % |

Both learned models are limited by the amount of data: the best checkpoints come early in
training. The checkpoint is chosen on the same held-out windows that are reported.

## Planning and control

1. **Obstacles** (`obstacles.py`). Anything inside the area whose colour differs clearly from
   the floor's typical colour (taken from the image itself) is an obstacle, reported as the
   smallest circle round its outline. The car is masked out with the outline of a box round it
   as the camera sees it. Only flat objects are located correctly.
2. **Route** (`plan.py`). A search over what the car can drive: from its pose it goes straight or
   along arcs no tighter than 0.37 m (the car manages about 0.31 m). The route keeps the car's
   outline, three circles of 9 cm radius along its axis, the asked clearance away from every
   obstacle. If no such route exists, the run refuses to start.
3. **MPC** (`control.py`, MPPI). Every 0.1 s it rolls out 400 candidate command sequences over
   2 s on the model and applies the first command of their weighted average. Costs: distance
   from the route, progress, staying inside the area, steering smoothness, and distance to
   obstacles. With a planned route it also evaluates candidates that steer along the route, and
   its own obstacle term starts 2 cm closer in than the plan, so it does not fight the plan in a
   narrow gap. With the NormFlowSDE model each candidate is rolled out several times
   (`--particles`, 4 by default in practice) and the obstacle cost is taken over the worst
   quarter of them.

A control step takes about 35 ms with the current model and 65 ms with NormFlowSDE and four
paths per candidate, on the PC's CPU. The controller is built and warmed up before the car can be
armed, because the first call compiles the model rollout and takes a second or two.

## Safety layers

1. **Pi daemon** (`OverheadSafety`): motor cap 12 and steering cap 25 degrees; explicit arm,
   refused unless three consecutive sonar readings are at least 50 cm; latched stop on any sonar
   reading at or below 35 cm; stop if no fresh command for 300 ms; a command older than 300 ms
   closes the link; stop on disconnect; stop 60 s after arming. After any stop the daemon must be
   restarted.
2. **PC link**: sends zero motor if the control loop has not refreshed its command for 250 ms.
3. **PC run loop**: will not arm unless the car is tracked inside the area and you press SPACE;
   stops when tracking is lost for 0.4 s, the car leaves the area, the Pi reports a stop, the
   car's outline reaches an obstacle, or you press any key except SPACE. SPACE never stops a run:
   held a moment too long it auto-repeats, and the repeats arrive seconds later.

The sonar stop also acts on obstacles: anything the sonar can see within 35 cm ahead stops the
car. Obstacles for avoidance runs must therefore be flat (paper), or the route must not point
the car at a wall or the radiator from close by.

The Pi cannot see where the car is. Keeping it inside the area depends on the PC, the camera
and the network. Keep the power switch within reach.

## Each session

Terminal 1, the daemon on the Pi (restart it before every run):

```powershell
ssh -o HostKeyAlias=192.168.178.23 -o StrictHostKeyChecking=yes yi@192.168.0.201 "cd ~/picar_target && python3 -u python/overhead_daemon.py --hardware-ready --no-preview"
```

Terminal 2, the tunnel (leave it open):

```powershell
ssh -N -o HostKeyAlias=192.168.178.23 -o StrictHostKeyChecking=yes -L 127.0.0.1:5601:/tmp/picar-overhead-yi/control.sock yi@192.168.0.201
```

Terminal 3, one of:

```powershell
..\.venv-overhead\Scripts\python.exe obstacles.py                                  # what does the camera see?
..\.venv-overhead\Scripts\python.exe drive.py --goto 0.72 0.48 --detect --clearance 0.04
..\.venv-overhead\Scripts\python.exe drive.py --goto 0.72 0.48 --detect --clearance 0.04 --model flowcar.npz --particles 4
..\.venv-overhead\Scripts\python.exe collect.py --seconds 20 --margin 0.25         # gather training data
```

The window shows the detected obstacles as red circles, their count, and the planned route.
Check them, then press SPACE to arm. "NO ROUTE" means no drivable route keeps the clearance from
where the car stands; move the car or an obstacle. Every run writes a log, a `.json` record and a
top-down floor picture to `overhead/data/`.

Do not run anything heavy on the PC during a run. A simulation in the background halved the
control rate in one run.

A series of runs from the same start (Git Bash; the window guides the car back onto the start
box before each run): `bash compare_series.sh 0.168 0.161 20.4 model.pt flowcar.npz model.pt flowcar.npz`.

Afterwards, with the plotting environment:

```powershell
python report.py                         # figure for the newest run -> figures/
python compare.py data\drive-A.csv data\drive-B.csv ...
```

## Retraining

```powershell
..\.venv-overhead\Scripts\python.exe train.py --holdout runs          # current model -> model.pt
..\.venv-overhead\Scripts\python.exe nfsde_export.py                  # windows + baseline predictions -> nfsde\windows.npz
..\.venv-nfsde\Scripts\python.exe nfsde_model.py --drift single_track # NormFlowSDE, three seeds -> nfsde\
..\.venv-nfsde\Scripts\python.exe nfsde_port.py --seed 1              # chosen seed -> flowcar.npz
```

`nfsde_model.py` needs the NormFlowSDE repository (`--repo`, default
`C:\Users\zhangyi\Documents\NormFlowSDE`); it only imports from it. `nfsde_port.py` stores
reference outputs computed in JAX, and a test checks that the PyTorch copy used by the
controller reproduces them.

Logs recorded before the height correction are in `overhead/data/uncorrected/`; the logs in
`overhead/data/` are in corrected coordinates. `data/old-markers/` holds runs with an earlier
marker layout and is not used.

## Results on the car (2026-11-16)

Four flat obstacles, same start, goal behind a gap between two of them; 0.66 m, about 3 s per
run. Three runs per controller, alternating. Figures in `overhead/figures/`, numbers in
`figures/comparison.json`.

| Mean (range) | Current model | NormFlowSDE, 4 paths |
| --- | --- | --- |
| Reached the goal | 3 of 3 | 3 of 3 |
| Closest approach to an obstacle (4 cm planned) | 3.7 cm (3.6–3.7) | 4.0 cm (3.7–4.2) |
| Distance from route, mean | 0.35 cm | 0.39 cm |
| Distance from route, largest | 1.6 cm (1.2–2.3) | 1.0 cm (0.8–1.2) |
| Stopped from the goal | 3.2 cm (2.5–3.7) | 2.7 cm (1.9–4.2) |

Both work; NormFlowSDE keeps a few millimetres more room, as the simulation predicted. The
difference is small because the car is predictable on this course: the learned scatter is about
1.3 cm at 1.5 s against a planned clearance of 4 cm.

## Known limits

- **The area is small for this car.** The drivable area is 0.89 x 0.71 m and the turning circle
  0.62 m across. Routes are gentle curves; a slalom or a turn-around does not fit. The area is
  kept away from the wall, radiator and cupboard because of the 35 cm sonar stop.
- **Clearances rest on an estimated car outline** (three 9 cm circles, from 11 cm behind the disc
  to 4 cm ahead). The car has not been measured.
- **Two minutes of training data**, partly on a draining battery. The relation between motor
  command and speed is weakly identified.
- **One link fault** occurred during the drive runs: the Pi rejected a command as older
  than 300 ms and closed the link 0.1 s after arming. The cause was not found; each run now
  records the longest wait between status messages.
- **Reading the battery voltage while the daemon runs gives wrong values** (both use the same
  ADC). Stop the daemon first.
- Forward only (the daemon protocol has no reverse), one car, flat floor, flat obstacles.
