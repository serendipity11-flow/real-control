# PiCar-X: approach a colored target

The Python process owns the hardware and OpenCV vision. The C++17 controller uses
the target's horizontal position to steer slowly forward. A raw ultrasonic
reading at or below **30 cm** stops and latches the car until you explicitly rearm.
The sensor can see a different object from the colored target: any close
obstacle is sufficient to stop.

The follow-up job, **approach, turn around the obstacle, counter-steer toward
the original heading, then continue**, is documented in [AVOIDANCE.md](AVOIDANCE.md).
The deployed revision uses `dogleg.json`, `avoid_daemon.py` and
`picar_avoid_controller`. A colored target is not required.
The earlier single-arc configuration is retained as `avoidance.json`.

A third job, **driving under an overhead webcam with a learned car model**
(bicycle model plus neural-network residual, controller on the Windows PC), is
documented in [OVERHEAD.md](OVERHEAD.md). It uses `overhead.json`,
`overhead_daemon.py` and the PC-side tools in `overhead/`. As of 2026-11-14 it
is tested in simulation and against the mock daemon only, not on the car.

**Hardware update, 2026-10-11:** The pan motor's support broke under the head
assembly (support plates, two motors and camera). The head is now fixed to the
chassis with double-sided tape. All four supplied configurations disable pan
with `camera_pan_enabled: false`; older configurations also default to disabled.
At hardware startup, the shared adapter skips creating the pan servo and
suppresses vendor startup centering. It commands PWM channel P0 to zero after
the vendor HAT reset, and an inert pan object blocks later angle commands.
`camera_pan_deg` is ignored while pan is disabled. Tilt remains enabled at its
configured angle, and original saved calibration is preserved. Keep pan disabled
while this mounting is in use.
With power off, disconnect the damaged pan servo's lead so other programs cannot
energize it. Recheck the camera view and sensor alignment after remounting.

The fix was **deployed on 2026-10-11** to `/home/yi/picar_target` at
`yi@192.168.0.201`, after the Pi moved to a different Wi-Fi network. The earlier
connection to `yi@192.168.178.23` had timed out. The deployed files were verified,
the installed vendor constructor passed compatibility checks without hardware
initialization, and saved calibration was unchanged. Deployment did not start
the hardware daemon or issue a PWM command. Physical pan output and the taped
head's alignment remain unverified; see [VERIFICATION.md](VERIFICATION.md).

**Previously verified hardware:** The project is deployed at
`/home/yi/picar_target`. Inspection confirmed Debian 13 on aarch64,
Python 3.13, Picamera2 0.3.37, OpenCV 4.10 and Robot HAT 2.5.8. Native dependencies
are installed and saved calibration is present. The C++ build and all three C++
test suites passed on the Pi; the combined target and avoidance Python suite
passed 66 tests there using mocked hardware. Later focused checks are recorded in
[VERIFICATION.md](VERIFICATION.md).

The OV5647 camera detects the flat blue mousepad with HSV range
`[90,45,120,135,255,255]`; occasional detection dropouts remain in this oblique
view. A live sensor check measured approximately 10 camera samples/second and
15 ultrasonic samples/second. Initial ultrasonic readings were mostly around
256 cm with some invalid readings. After the user placed a black upright book
holder in front, all 16 status snapshots over 4.6 seconds returned valid readings
of 29.71–30.10 cm. The blue pad was then no longer visible. This supports using an
upright obstacle for the first stopping test; it does not establish calibrated
distance accuracy or the distance to the flat pad.

The user confirmed correct steering and forward wheel direction after the raised
check, then confirmed right-side clearance and floor positioning. The first floor
trial applied cruise, braking and a right arc, then stopped on invalid sonar;
it did not reach continuation. Both drive processes were shut down and calibration
was unchanged. Post-stop sonar returned timeout code `-1` in all 20 direct reads.
After recharge and restoration of SSH key access, the revised counter-turn code
was deployed and built on the Pi. All three native C++ suites and all 83 Python
tests passed, including the Linux dogleg integration test. A new floor trial
again stopped during the first right arc on invalid sonar; readings recovered
while the car remained stopped. The resulting view faces a nearby door at about
46 cm, but this does not establish the feasibility of a different trajectory.
The user correctly identified trajectory planning as the issue: the timed
controller has no geometric path or footprint clearance check, and those logs
do not establish the door as the cause. A replacement geometric planner and
illustrative preview are described in [AVOIDANCE.md](AVOIDANCE.md); it is offline
until vehicle geometry and motion feedback/calibration are available. The car
is stopped. A subsequent short `counter-probe.json` trial completed its right
arc and immediate left counter-arc, then stopped and remained latched with sonar
around 64 cm. The Pi build passed three C++ suites and 112 Python tests before
that trial. Complete physical avoidance and heading restoration remain unverified.
See [VERIFICATION.md](VERIFICATION.md) for the evidence.

## 1. Connect and inspect before installing or moving anything

These commands run in **Windows PowerShell**, from this repository:

```powershell
ssh -o HostKeyAlias=192.168.178.23 -o StrictHostKeyChecking=yes yi@192.168.0.201
```

Enter your password at SSH's prompt. Do not put it in scripts or configuration.
This workstation already trusts the Pi's host key under its previous address,
`192.168.178.23`. `HostKeyAlias` checks that same key when connecting to the new
address; strict host-key checking stays enabled. The deployment confirmed a match.
If SSH times out, check that the Pi is powered, both computers are on the same LAN,
SSH is enabled, and the router still assigns this address to the Pi. Check the
host fingerprint on your first connection against the Pi's own host key.

The project is already deployed. For a fresh deployment, create the dedicated
destination in that **Pi SSH terminal**:

```sh
mkdir -p ~/picar_target
exit
```

For a fresh deployment or source update, return to **Windows PowerShell** and
transfer only this project's source:

```powershell
scp -o HostKeyAlias=192.168.178.23 -o StrictHostKeyChecking=yes -r .\picar_target\CMakeLists.txt .\picar_target\config.json .\picar_target\README.md .\picar_target\PROTOCOL.md .\picar_target\VERIFICATION.md .\picar_target\include .\picar_target\src .\picar_target\python .\picar_target\tests .\picar_target\tools yi@192.168.0.201:~/picar_target/
ssh -o HostKeyAlias=192.168.178.23 -o StrictHostKeyChecking=yes yi@192.168.0.201
```

Subsequent shell commands below run **on the Pi**, inside `~/picar_target`, unless
explicitly labelled Windows. VS Code Remote SSH can open this same folder.

```sh
cd ~/picar_target
python3 tools/inspect_environment.py > inspection.json
python3 -m json.tool inspection.json
```

The inspector uses only Python's standard library. It reports OS release,
architecture, installed package locations and versions, selected APIs parsed from
source, available example paths, device permissions, and calibration presence.
It does **not** import `picarx`, `robot_hat`, or camera libraries, initialize
hardware, run examples, alter calibration, or print unrelated configuration.
It prints selected numeric calibration offsets and SHA-256 hashes only. Run it as
the same user/interpreter that will run the daemon. A custom calibration location
can be inspected with `--calibration /known/path/picar-x.conf`.

Review the installed source/API report before the first real run. The current
adapter requires `Picarx.CONFIG`, a constructor `config` parameter,
`set_dir_servo_angle`, `set_cam_pan_angle`, `set_cam_tilt_angle`, `forward`, `stop`,
and `ultrasonic.read(times=1)`. API mismatch causes a startup error. Do not guess
aliases from an old tutorial. With pan disabled, the adapter also checks the
constructor's reset and `servo_pins` setup for the supported P0 pan, P1 tilt,
P2 steering layout before hardware initialization. It uses the vendor PWM
`pulse_width(0)` API to clear P0. An unsupported constructor is rejected rather
than falling back to pan initialization. The daemon requires saved steering, camera-pan,
camera-tilt and motor-direction calibration. It passes a private copy to the
vendor constructor so vendor defaults cannot overwrite the original file.
Existing offsets still need physical verification with the wheels raised.

## 2. Dependencies, build, and mock checks

The current Pi already has the native dependencies below. For a fresh Raspberry
Pi OS/Debian installation, install missing packages after reviewing the inventory:

```sh
sudo apt update
sudo apt install -y build-essential cmake nlohmann-json3-dev python3-opencv python3-numpy python3-picamera2
```

Build and run the software checks on the Pi:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

`picarx` and `robot_hat` are separate SunFounder dependencies. If the inspector
does not find them, use the [official SunFounder setup instructions](https://docs.sunfounder.com/projects/picar-x-v20/en/latest/python/python_start/install_all_modules.html)
appropriate to the installed OS and your HAT revision; rerun the inspector afterward. Preserve your
existing calibration before using vendor installation/calibration tools. Avoid
installing another camera stack or running motor examples just to test imports.
The real camera backend uses Picamera2 and OpenCV; a system Python installation
can see the Raspberry Pi OS camera packages directly. If using a virtual
environment, create it with `--system-site-packages`.

The C++ hardware-independent control tests also build on Windows. The live
Unix-domain-socket controller and its protocol tests build on Linux. Python mock
unit tests do not require the vendor libraries; socket integration needs Linux.

For a Linux mock demonstration, open two Pi terminals. Terminal A:

```sh
cd ~/picar_target
python3 python/daemon.py --config config.json --mock --mode drive --duration 60
```

Terminal B:

```sh
cd ~/picar_target
./build/picar_controller --config config.json --mode drive --csv logs/mock-controller.csv
```

After valid mock samples accumulate, type `arm` and press Enter. Type `disarm` to
stop, or `quit` to exit. Mock mode makes no hardware calls. The mock is for control
and communication checks; it does not establish real detection or stopping
performance. Run the automated tests for injected sensor/protocol faults.

## Camera and distance preview before actuator initialization

For a first lens, target-color and ultrasonic check, stop other camera/controller
processes and run this **on the Pi**:

```sh
cd ~/picar_target
python3 tools/sensor_preview.py --config config.json --duration 120
```

Open `http://192.168.0.201:8080/` in your Windows browser. This diagnostic starts
only the camera and ultrasonic trigger/echo pins. It does not construct `Picarx`,
reset the HAT, center a servo or issue motor commands, so it can run with the car
stationary on the floor without `--hardware-ready`. It does not stop or supervise
any previously running motor service; stop those services first.

The terminal reports distance and detection once per second. CSV samples are
saved under `logs/sensors-*.csv`, including validity and monotonic sample times;
the sensor is requested at 15 Hz. The preview displays `SENSORS_ONLY` and
`no_actuator_init`. The program exits after 120 seconds or Ctrl+C. Use
`--duration 300` for a longer check or `--csv logs/my-sensor-check.csv` for a new
named log. No motor-speed or steering telemetry is claimed by this diagnostic.
Close it before starting the daemon below, which owns the same camera and sensor.

## 3. Observe only, then steering only

**Before any command containing `--hardware-ready`, confirm that the test area is
ready and the wheels are raised with nothing touching the wheels or servos.**
Vendor hardware initialization can reset the HAT and center servos even in
observe mode. With pan disabled, only steering and tilt can move during startup;
the adapter commands the pan output to zero. That flag acknowledges this startup
movement; it does not arm the drive motors. The initial deployment intentionally
requires a human to perform this step. No unattended service or automatic arming
is installed.

For observation, Terminal A:

```sh
cd ~/picar_target
python3 python/daemon.py --config config.json --mode observe --hardware-ready
```

Terminal B:

```sh
cd ~/picar_target
./build/picar_controller --config config.json --mode observe --csv logs/observe-controller.csv
```

In a **Windows browser**, open `http://192.168.0.201:8080/`. The supplied config
looks for a blue round target, including an ellipse caused by viewing a round
mousepad at an angle. Keep the target initially near the image center. A flat
mousepad may sit below the ultrasonic beam, so use a separate upright obstacle
when checking the distance stop. Adjust lighting and HSV thresholds until
detection stays stable. Confirm
the displayed ultrasonic value decreases when an object approaches the sensor,
and that readings at/below 30 cm inhibit movement. Observe mode never drives and
makes no steering changes after startup. Pan stays disabled; tilt holds its
configured angle.

Stop both processes with Ctrl+C before changing mode. With the wheels still
raised, use the same two-terminal pattern for the steering test:

```sh
# Terminal A
python3 python/daemon.py --config config.json --mode steering --hardware-ready
```

```sh
# Terminal B
./build/picar_controller --config config.json --mode steering --csv logs/steering-controller.csv
```

Move the colored target slightly to each side. The front wheels should point
toward that side. Steering mode cannot enable the drive motors, even if `arm` is
typed. If steering is reversed, stop both processes, change `steering_sign` from
`1.0` to `-1.0` in `config.json`, and repeat. Check center and limits for binding.
Do not alter saved servo calibration through this project.

## 4. First floor approach

Proceed only after observation, steering direction, ultrasonic behavior and
timing have passed. Confirm a clear, level test area is ready; keep people, pets,
stairs and fragile objects away. Put the car on battery power with no trailing
cables. Have its physical power switch within reach. Start with the box roughly
one metre ahead and only slightly off-center.

```sh
# Terminal A
python3 python/daemon.py --config config.json --mode drive --hardware-ready
```

```sh
# Terminal B
./build/picar_controller --config config.json --mode drive --csv logs/drive-controller.csv
```

Both start disarmed. When detection and distance are stable and the floor is
ready, type `arm` in Terminal B and press Enter. A rejected arm is not queued;
correct the condition and type it again. The car uses the low forward command in
the configuration, steers proportionally, and stops when the sensor reports
30 cm or less. It never intentionally reverses, spins, searches or avoids an
obstacle. A target too far to one side requires manual repositioning.

After reaching the threshold, moving the box farther away does not restart the
car. Reposition safely, wait for clear fresh data, then type `arm` again. Target
loss, invalid/stale safety data, command timeout and reconnect also require a
new explicit arm action. Type `disarm` to stop, or `quit`/Ctrl+C for shutdown.
Never pipe an automatic or repeated `arm` command into the controller.

Check real coast distance on the clear floor before lowering the stopping
threshold or raising motor commands. Motor values are vendor command levels,
**not measured metres per second**. No wheel encoders are assumed.
They are also **not PWM percentages**: the inspected upstream PiCar-X driver
maps a nonzero command through approximately `int(command/2) + 50`, so command
12 can produce roughly 56% PWM before its corrections. Verify the installed
driver and its lowest useful command with the wheels raised before the floor
test; do not assume that a small number means little motor power.

## Configuration reference

Both processes read the same `config.json`; restart both after edits. `--mode`
overrides the configuration for that process, so specify the same mode in both.
Control uses `e = (target_x - width/2) / (width/2)` and clamps
`steering_sign * steering_kp * e` to the configured steering limit.

| Fields | Meaning / shipped value |
| --- | --- |
| `socket_path`, `mode` | Local controller socket `/tmp/picar-target-yi/control.sock`; default mode `observe`. |
| `stop_distance_cm`, `slow_distance_cm` | Latched stop at 30 cm; slow approach region begins at 60 cm. |
| `distance_min_cm`, `distance_max_cm` | Accepted raw sensor interval, 2–300 cm. Values outside it are invalid and inhibit movement. |
| `motor_forward`, `motor_limit` | Initial forward command 12; absolute cap 20. Both are vendor command values. |
| `steering_kp`, `steering_sign`, `steering_limit_deg` | Gain 22, sign +1, maximum magnitude 25 degrees relative to calibrated center. Verify physically. |
| `steering_smoothing` | New-value weight for steering smoothing, default 0.5; 1 applies steering without smoothing. Motor stopping is immediate. |
| `max_target_error`, `required_detections` | Maximum normalized error magnitude 0.65; require 4 distinct valid frames. Repeated snapshots do not count. |
| `command_timeout_ms` | 300 ms since a fresh accepted controller command; expiry stops/disarms. |
| `vision_timeout_ms`, `distance_timeout_ms` | Maximum capture/read-start ages: 350 ms and 300 ms. |
| `observation_timeout_ms` | Controller observation/reference freshness budget, 200 ms. |
| `observation_hz`, `watchdog_hz`, `distance_hz` | Requested rates: 20, 50, and 15 Hz. Measure attained timing on the Pi. |
| `camera_width`, `camera_height`, `camera_fps` | Capture request 640 × 480 at 20 fps. |
| `camera_pan_enabled` | Boolean, `false` in all supplied configurations and when omitted. Disables pan servo initialization and angle commands; commands P0 output to zero at hardware startup. Keep disabled with the broken support and taped head. |
| `camera_pan_deg`, `camera_tilt_deg` | Angles relative to saved calibration, both 0 degrees in `config.json`. Pan angle is ignored when disabled; tilt remains active (15 degrees in `dogleg.json` and `counter-probe.json`). |
| `target_color`, `hsv_ranges` | Human-readable color label `blue`; actual detector thresholds come from the ranges. Each is `[Hmin,Smin,Vmin,Hmax,Smax,Vmax]`. |
| `target_shape` | `round` accepts circles and perspective ellipses; `rectangle` requires a convex quadrilateral; `any` disables the shape-specific filter. |
| `min_area_px`, `min_fill_ratio` | Minimum contour area 700 pixels squared; minimum bounding-box fill ratio 0.65. Round mode uses a rotated box so angled ellipses retain their fill ratio. |
| `min_aspect_ratio`, `max_aspect_ratio` | Accepted bounding-box width/height ratio, 0.25–4.0. |
| `preview_host`, `preview_port`, `preview_fps` | Bind all LAN interfaces, TCP 8080, 5 fps. The preview has no authentication; use your trusted local network. |
| `log_dir` | Daemon CSV destination, `logs` relative to the current directory. |

OpenCV hue is 0–179; saturation and value are 0–255. The default blue range is
`[90,45,120,135,255,255]`, tuned from Pi still and settled live-camera images of the pale blue mousepad:
the lower saturation floor keeps its interior, while the brightness floor
separates it from the dark blue background. Retune if lighting changes.
For the original green rectangle, set `target_shape` to
`rectangle`, `target_color` to `green`, and `hsv_ranges` to
`[[35,90,60,85,255,255]]`. For a red target, a starting point is two ranges around
the hue wrap: `[[0,100,70,10,255,255],[170,100,70,179,255,255]]`; tune under your
actual lighting. Changing only `target_color` does not change thresholding.
Round mode rejects triangles, rectangles and irregular fragments using outline,
solidity, circularity and ellipse-fit checks. These are geometric filters, not
object recognition: a similarly colored rounded object can also match. Use one
clearly visible target and inspect the annotation.

## Logs, timing, and acceptance

The daemon writes timestamped CSV files beneath `logs/`; the controller writes to
the `--csv` path. Logs contain monotonic timestamps, target observations, sensor
validity, steering, motor commands, state and stop reasons. The documented wire
format and its units are in [PROTOCOL.md](PROTOCOL.md). Linux `CLOCK_MONOTONIC`
milliseconds are used by both processes; these are not calendar timestamps and
are comparable only within the same Pi boot.

After stopping a run, summarize its CSV timing without touching hardware:

```sh
python3 tools/analyze_timing.py --config config.json 'logs/*.csv'
```

This reports mean/p95/worst recorded sample ages and intervals, configured-age
violations and controller gaps beyond the command timeout. It does not measure
physical motor stop latency. Ignore pre-sample sequence zero; investigate
persistent violations and gaps during a stable run.

Inspect several minutes of observe/steering logs with the preview open before
driving. Check that sensor/frame sequences advance, age limits remain satisfied,
and the controller's accepted commands arrive comfortably inside the 300 ms
watchdog budget. A 50 Hz watchdog targets a 20 ms scheduling interval; it is not a
real-time deadline guarantee. Verify a covered target and invalid/stale sensor
data cause motor zero; verify normal controller exit and controller disconnect
stop/disarm, and a new connection remains disarmed. Repeat the mock fault tests
before performing physical fault checks with the wheels raised. A screenshot or
average frame rate alone does not establish timing: inspect gaps and worst ages.
Reduce preview/camera load if timing is poor, and investigate the delay before
increasing safety timeouts. Save the original logs and calibration hashes.

Before reporting this car as hardware-verified, record the Pi inventory, exact
dependency versions, calibration hash, observed timing, verified steering sign,
lowest useful forward command, stop/coast distance, reconnect behavior and all
remaining failures. Builds/mock tests validate software behavior; every physical
item above remains pending until it has actually been observed.

## Troubleshooting and limits

- **No camera / black image:** check the CSI ribbon orientation and connector
  seating with power off. Inspect `picamera2` availability and the installed
  camera examples. With the daemon stopped, use the installed camera utility's
  `--list-cameras` option (`rpicam-hello` on newer images or `libcamera-hello` on
  older ones). Do not run two camera owners at once. Confirm the preview uses
  correct colors before tuning HSV.
- **No target:** increase lighting, keep the target unobstructed, check its configured shape, HSV
  ranges and minimum area, and avoid similarly colored backgrounds. Large
  off-center detections intentionally stop the approach.
- **I²C or HAT failure:** check battery power and HAT seating, and inspect the
  reported `/dev/i2c-*` permissions. Enable I²C through Raspberry Pi
  configuration if required. Do not run generic bus scans while the controller
  is active. Source/API mismatch needs inspection, not guessed method names.
- **Permission denied:** run the controller as the daemon's user. The socket is
  private to that user. Check relevant `i2c`, `gpio`, `video` and `render` group
  permissions; after a group change, log out and back in. Avoid solving this by
  running the complete application as root. A virtual environment without
  system packages can hide working OS camera dependencies.
- **Missing calibration:** inspect the reported path and keys. Assembly zeroing
  may not have saved values. Use the correct vendor calibration procedure only
  after reviewing it with the wheels raised; preserve the original file first.
  This project does not create guessed calibration or overwrite existing values.
- **Reversed steering:** change `steering_sign`, then repeat the raised-wheel
  steering test. Do not compensate by increasing gain. Incorrect forward motor
  direction requires checking saved motor calibration before a floor test.
- **Preview inaccessible:** open the Pi address, not `localhost`, from Windows;
  check daemon output, LAN address, `preview_host`, port 8080 and firewall rules.
  A stopped or slow browser must not disable the watchdog. Avoid exposing this
  unauthenticated preview through internet port forwarding.
- **Unexpected FAULT/stop:** inspect the CSV stop reason and freshness fields.
  Invalid ultrasonic error codes, nonfinite readings and out-of-range values
  mean "do not move," never "clear space." Remove the cause before rearming.

The motor watchdog runs independently of camera capture and preview work, and
the daemon independently limits commands. Ctrl+C, handled exceptions and clean
shutdown attempt to stop the motors. These are software interlocks: they cannot
guarantee stopping if hardware I/O hangs, the hardware process or OS fails, power
malfunctions, or the car coasts mechanically. Closing SSH or losing Wi-Fi is not
a guaranteed emergency stop. The physical power switch and supervised initial
testing remain necessary.

Upstream API references reviewed during development (these do not prove the
installed Pi versions): [PiCar-X source](https://raw.githubusercontent.com/sunfounder/picar-x/v2.0/picarx/picarx.py),
[Robot HAT sensor source](https://raw.githubusercontent.com/sunfounder/robot-hat/2.5.x/robot_hat/modules.py),
and the [Picamera2 manual](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf).
