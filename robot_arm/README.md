# OpenManipulator-X data recording

Records data from the robot arm on the overhead-camera bench for **dynamics identification**,
**state estimation** and **optimal control**.

## Hardware (detected 2026-11-18)

| Item | Value |
| --- | --- |
| Arm | ROBOTIS OpenManipulator-X, 4 DOF + rail gripper, on a MyBotShop aluminium plate |
| Servos | 5 × Dynamixel XM430-W350 (model 1020, fw 46), protocol 2.0, **1 Mbps** |
| IDs | 11 base yaw, 12 shoulder, 13 elbow, 14 wrist, 15 gripper |
| Interface | ROBOTIS U2D2 (FTDI FT232H) on **COM5**, 12 V supply ≈ 12.1 V |
| Camera | Logitech Brio 105, OpenCV index **1** (DirectShow), overhead view, 1280×720 MJPG @ 30 fps |

Found as-is: ID 11 was in **current** mode (the others in position mode, gripper in
current-based position mode). The recorder switches joints to position mode for active runs and
**restores the original modes** afterwards; nothing else in EEPROM is changed.

Angle convention: `q = (tick − 2048)·2π/4096` rad. Joints 2–4 pitch with *positive = forward/down*.
`q = 0` means link 2 points straight up and links 3–4 point horizontally forward.
The folded rest pose is about `q = (0.51, −0.09, 1.52, −0.88)` with the gripper resting on the plate.

## Setup

```powershell
cd robotarm
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m omx.status          # read-only: modes, positions, voltage, bus speed
```

**One-time: FTDI latency.** The Windows default latency timer of 16 ms makes every bus read take
about 16 ms, which caps the bus at about 60 Hz. To fix it, run `tools\set_ftdi_latency.ps1` in an
**admin** PowerShell and then replug the U2D2. `omx.status` shows the achievable rate. Until the
fix is applied, record with `--rate 50`.

## Recording

All runs: `.venv\Scripts\python.exe -m omx.record <mode> [options]`. Use `--dry-run` to only build
and check the plan, `--no-camera`, `--tag name`, `--rate Hz`, and `--yes` to skip the "type go"
prompt.

| Mode | What happens | Use for |
| --- | --- | --- |
| `passive` | Torque off. Move the arm by hand. Ctrl+C or `--duration` ends the run | state estimation, friction/back-drive, kinesthetic demos |
| `fourier` | All 4 joints track a periodic multisine (Swevers; 5 harmonics, 10 s period, 6 periods) around `poses.centre` | rigid-body dynamics identification (period averaging, noise estimate) |
| `chirp` | One joint (`--joint joint2`) sweeps 0.1→3 Hz while the others hold | servo + joint frequency response, models for OC/MPC |
| `prbs` | One joint takes random ±0.1 rad position steps | step response, delay, servo-loop identification |

Every active run goes rest → centre (5 s quintic) → experiment → centre → rest, then switches
torque off at the rest pose. The plan is checked **before** any motion: joint limits, speed,
acceleration, and planar-FK clearances (tip ≥ 6 cm above the plate, wrist ≥ 4 cm, tip ≥ 10 cm
from the base axis). If a Fourier seed fails the check, the next seed is tried automatically.
During a run, any of these aborts it and returns the arm to rest:
- tracking error > 0.4 rad
- current > 2.2 A
- temperature > 65 °C
- repeated communication errors
- Ctrl+C

All limits are in [config/omx.yaml](config/omx.yaml).

Suggested session:

```powershell
.venv\Scripts\python.exe -m omx.record passive --duration 60 --tag handguided
.venv\Scripts\python.exe -m omx.record fourier --seed 0  --tag ident_a
.venv\Scripts\python.exe -m omx.record fourier --seed 10 --tag validation   # different seed = validation set
foreach ($j in 'joint1','joint2','joint3','joint4') { .venv\Scripts\python.exe -m omx.record chirp --joint $j }
foreach ($j in 'joint1','joint2','joint3','joint4') { .venv\Scripts\python.exe -m omx.record prbs  --joint $j }
```

## Tasks: Cartesian motion and gripper

Base frame: x points forward (at q1 = 0), y left, z up from the plate surface, in metres.
`pitch` is the tool angle below horizontal: 1.57 means pointing straight down.
The pose is the gripper centre point, 0.126 m past the wrist axis. The fingertips reach slightly
lower than that point.

```powershell
.venv\Scripts\python.exe -m omx.tasks calibrate-gripper            # once: find both end stops
.venv\Scripts\python.exe -m omx.tasks goto 0.20 0.0 0.08 --pitch 1.57
.venv\Scripts\python.exe -m omx.tasks square --z 0.08              # straight-line accuracy test
.venv\Scripts\python.exe -m omx.tasks pick-place --pick 0.18 -0.08 --place 0.18 0.08 --z-grasp 0.02
.venv\Scripts\python.exe -m omx.tasks wipe --z 0.03 --pattern zigzag   # sponge already in the gripper
```

`wipe` squeezes the sponge (`--squeeze` A, 0 = keep the opening), sweeps a zigzag over
`--size` around `--centre` (or `--pattern circle --loops N`) at gripper-centre height `--z`,
and aborts if any motor exceeds `--max-current` (default 1.2 A) while in contact. Segments in
`joints.csv`: `wipe_down`, `wipe`, `wipe_up`. Find the contact height by lowering `--z` in
steps from a hover run. At the end the gripper torque goes off at rest, which drops the sponge.
Hold the sponge flat below the down-pointing gripper (`--pitch 1.57`); contact is at about
z = 2.6 cm. `--sponge FRONT BACK WIDTH` is the sponge outline on the plate, and paths that
would put any part of it off the plate (`plate:` in config/omx.yaml) are refused.

Speed x press-depth series in one session: between runs the arm parks in the air beside the
area (torque on) while a live camera window waits for you to add foam (Enter = run, s = skip,
r = redo, q = quit). One recording `data/<stamp>_task_wipe_series/` with per-run seg prefixes
(`r03_wipe`, ...) and `runs.json`:

```powershell
.venv\Scripts\python.exe -m omx.wipe_series             # speeds 2/4/6 cm/s x z 2.5/2.2/1.9 cm
.venv\Scripts\python.exe -m omx.wipe_series --dry-run   # plan and check only
```

Add `--dry-run` to plan and check everything without hardware. Infeasible targets are
**REFUSED** before anything moves: unreachable poses, joint limits, gripper centre below 1.5 cm,
wrist below 3 cm, or gripper closer than 8 cm to the base axis. For a top-down grasp the
reachable band is about 10–20 cm from the base, at any height from 2 to 10 cm.

From Python:

```python
from omx.session import Robot
with Robot(tag="mytask") as rob:              # rest -> ready pose; logs joints.csv + video
    rob.gripper_open()
    rob.move_to([0.18, 0.0, 0.08], pitch=1.57)   # joint-interpolated
    rob.move_line([0.18, 0.0, 0.02])             # straight line (5 cm/s default)
    print(rob.gripper_close(current_A=0.25))      # {'grasped': True, 'width_frac': 0.41, ...}
    rob.move_line([0.18, 0.0, 0.08])
# leaving the block (also on error/Ctrl+C) returns to rest, torque off, modes restored
```

The gripper runs in current-based position mode. `current_A` caps the squeeze force, and the
gripper keeps squeezing at that cap while it holds an object. A grasp counts as successful when
the gripper stalls more than 4 % of its stroke away from the closed end stop. The session's
column `seg` names the current action (move_to, move_line, grip_close, …), and `meta.json`
holds every command and grasp result with timestamps.

## Output: `data/<YYYYmmdd_HHMMSS>_<mode>[_tag]/`

- `joints.csv` has one row per control tick. `t` is host time in seconds, the same clock as the
  camera. `t_io` is the bus-read duration and `seg` is one of approach / fade_in / excite /
  fade_out / return / rest. Each motor `m` ∈ {joint1..4, gripper} has these columns:
  - `m_q_cmd`: goal sent this tick, in rad (NaN in passive)
  - `m_q`: rad
  - `m_dq`: rad/s, from the servo
  - `m_current`: A
  - `m_pwm`: duty fraction; `pwm × voltage` is the applied motor voltage
  - `m_voltage`: V
  - `m_temp`: °C
  - `m_tick_ms`: servo clock, wraps at 32768
  - `m_moving`: servo moving flag
- `camera.mp4` and `camera_timestamps.csv` hold the frames, each stamped with the host time at
  arrival. The webcam's own latency (typically 50–100 ms) is not removed; estimate it from a fast
  motion, e.g. the PRBS steps.
- `plan.npz` is the full reference (`t`, `q`, `seg`). `meta.json` contains the config, the plan
  (seed and Fourier coefficients), every servo's full control table before the run, timing
  statistics, and the camera properties.

Quick look (plotting runs locally in the bayesinf venv):

```powershell
C:\Users\zhangyi\Projects\bayesinf_local\.venv\Scripts\python.exe tools\plot_run.py data\<run>
```

## Notes for the use cases

- **Dynamics ID:** joint torque ≈ `kt · current` with nominal `kt` ≈ 1.78 N·m/A (datasheet, not
  calibrated; it is nonlinear near stall). Alternatively, identify the motor model from PWM ×
  voltage. Use `excite` rows; average over periods; numerically differentiate the period-averaged `q`.
- **State estimation:** `passive` runs and any active run give encoder q/dq plus independent
  overhead video. Add a marker (ArUco) on the gripper and calibrate the camera for a pose ground
  truth; the servo `tick_ms` clocks allow checking host-timestamp jitter.
- **Optimal control:** the arm is driven through the servos' position loop (P = 800, I = D = 0,
  profiles disabled). The input is therefore `q_cmd`, and chirp/PRBS data identify the
  closed-loop servo response.
  Torque/current-level control needs current mode plus gravity compensation; that is not enabled
  here on purpose.
