# Verification record

## Requested straight 20 cm trial - 2026-10-11

After the user confirmed clear level floor, a secure taped head and a reachable
power switch, one forward trial ran on battery at `192.168.0.201`. Pan remained
disabled. `tools/straight_probe.py` uses the existing independent sonar interlock,
eight stable baseline samples, centered steering and motor command 8. It stops
on a 20 cm sonar reduction, sensor problems or an 1800 ms client deadline; the
daemon independently caps the armed trial at 2000 ms. No automatic retry occurs.

Before the physical run, all 10 new controller tests passed, including command
integration with `AvoidSafety`. A full synthetic daemon/client run on the Pi
stopped at the time limit, with zero steering and no positive motor outputs
after the stop. Synthetic evidence: `logs/pi-check/straight-20cm/straight-20cm-2epbptcr/`.

The physical daemon applied motor 8 and steering 0 for **535 ms**. Baseline sonar
was 94.41 cm; its last accepted reading was 87.72 cm. The next reading jumped
to 106.76 cm (+19.04 cm in 66.775 ms), triggering `straight_sonar_jump`. The first
zero motor output followed that sample timestamp by 31.586 ms. All later motor
outputs stayed zero through shutdown; every actuator application reported success.
The daemon exited with status 0, and a process check found no remaining controller.

**The requested 20 cm travel and physical straightness were not verified.** The
6.69 cm accepted sonar reduction is not a reliable measurement of actual travel.
`result.json`'s `final_distance_cm` is the last accepted sample, not the settled
range: post-stop raw readings were approximately 105-107 cm. The saved camera
images mainly show floor, so forward camera alignment also needs checking after
the head modification. The operator subsequently confirmed **less than 10 cm of
movement with a slight drift to the car's right**, so the straight 20 cm objective
was not achieved. No second drive was issued. Read-only inspection confirmed the
saved steering offset is 0.0 degrees. The installed library adds that offset to
the requested steering angle; a zero command is not evidence that the physical
wheels are centered. Steering alignment, wheel/motor imbalance and mechanical
drag remain possible causes; no numerical trim is justified by this observation
alone. A stationary front-wheel alignment observation was requested before any
calibration adjustment. Details: `operator-followup.json` in the trial directory.

The operator then reported that the stopped front wheels look straight and,
after a requested power-off inspection, reported no noticeably unequal rear-wheel
resistance or rubbing. These observations do not identify the drift's cause.
`tools/balance_trial_daemon.py` now provides an isolated comparison: keep steering
at zero and reduce only left rear PWM from 54% to 53% at motor command 8. It pins
the inspected vendor source hash before initialization and applies `[1, 0]` motor
trim only around each positive forward call, restoring the original `[0, 0]`
immediately, including exceptions. Stops retain their original zero-PWM behavior.
No vendor calibration file or normal controller configuration was changed.

The opt-in launcher flag is `--balance-left`. Eleven adapter tests passed; the
ten straight-controller checks also passed. A synthetic full daemon run with
that flag stopped at the time limit. An additional hardware-free execution of
the installed vendor's motor methods with fake pins verified left/right PWM
53/54 during forward, then zero/zero for every stop and cleanup write. Evidence:
`logs/straight-20cm-yiq40a8k/` on the Pi. Readiness was requested after the power-off
inspection, with a broad stationary surface about one metre ahead to improve
sonar consistency. The user confirmed readiness for one comparison.

That single physical comparison ran with `--balance-left`. The daemon applied
motor 8 and steering 0 for **801.848 ms**, then stopped on another
`straight_sonar_jump`: range changed from 82.62 to 100.18 cm. Baseline was
95.54 cm. The 12.92 cm accepted range reduction is **not confirmed physical
travel**; it is also not the final stationary range. All 35 subsequent daemon
rows had motor zero, every application reported success, and shutdown exited 0.
Power remained `throttled=0x0`, pan was disabled, and the saved calibration hash
was unchanged. A post-run process check found no control process. No further
drive was issued. The operator confirmed that the comparison **was straighter**.
This supports retaining the small left-output reduction for comparisons, but
does not establish the cause of the original drift or verify a calibrated
straight path. The operator subsequently estimated **about 10 cm of travel**,
so the requested 20 cm was not reached. This is an approximate observation,
not a measured speed calibration. Since another sonar jump ended the trial and
the remounted camera view mainly shows floor, the ultrasonic sensor's physical
orientation was requested from the operator; its angle is not established by
the camera image alone. No additional motion or relaxed sonar limits were used.
The reduction remains confined to the
opt-in diagnostic; normal controller configuration and saved calibration are
unchanged.

The operator subsequently confirmed that the ultrasonic sensor is level and
facing ahead. An opt-in timed comparison was prepared with `--timed-ms 1500
--balance-left`, using the observed roughly 10 cm in 0.8 s only as a rough
starting estimate. In timed mode, range changes are not used as odometry:
farther-echo jumps and the 20 cm range-change criterion do not terminate motion.
The client still requires eight stable initial sonar samples at 80-250 cm,
fresh valid observations, one successful arm, zero steering, and motor command 8;
it stops at <=55 cm clearance, invalid/stale readings, protocol/interlock faults,
or the timed deadline. Its 1800 ms arm cap and the separate 2000 ms daemon cap
remain active. The original sonar-based mode is unchanged.

All 20 straight-probe checks (including 10 new timed checks) and 11 balance
adapter checks passed. A full synthetic timed run on the Pi completed with
`straight_time_complete` after 1527.377 ms of requested motion; its result leaves
`sonar_reduction_cm` null because timed mode does not estimate travel from echo
changes. Evidence: `logs/pi-check/straight-20cm/straight-20cm-zhizqm60/` locally
and the matching directory under `/home/yi/picar_target/logs/` on the Pi.
A start/20 cm floor mark and readiness for one supervised 1.5-second trial were
requested, and the user confirmed readiness. One physical timed run then
completed normally with `straight_time_complete`. The daemon applied motor 8,
steering 0 for **1535.719 ms** (69 positive-output rows); all 35 subsequent rows
showed motor zero through shutdown. During motion there were no fault rows,
invalid-sonar rows or hardware-apply failures. Minimum sonar range was 76.46 cm
and maximum sensor age was 79.095 ms. The daemon exited 0, no controller remained
running, pan stayed disabled, calibration was unchanged, and power before and
after was `throttled=0x0`. Range later increased to 137.59 cm; it is not used as
odometry. Evidence: `logs/pi-check/straight-20cm/straight-20cm-c0rtebtu/` locally
and `/home/yi/picar_target/logs/straight-20cm-c0rtebtu/` on the Pi.

The operator reported **about 20 cm of travel, but with drift**. The approximate
distance target was reached, while the straight-line objective remains unmet.
The operator then specified **2-5 cm rightward drift**, viewed in the direction
of travel. A comparison with one further PWM reduction point is being prepared:
left 52%, right 54%, with the same zero steering and 1.5-second timer. All 14
balance-adapter tests passed, including strict one/two-point validation before
initialization and stop/failure cleanup. A full mock run with
`--balance-left --left-pwm-reduction 2 --timed-ms 1500` completed normally;
evidence is `logs/straight-20cm-82yvi1me/` on the Pi and its local copy under
`logs/pi-check/straight-20cm/`. Readiness was requested after repositioning at
the start mark and aligning the chassis with the reference line. This remains
an empirical comparison, not a confirmed calibration. No automatic extension
or repeat was issued; the car remains stopped and the existing correction is
still confined to the diagnostic trial.

Comparison evidence: `logs/pi-check/straight-20cm/straight-20cm-1uxzro2i/`
locally and `/home/yi/picar_target/logs/straight-20cm-1uxzro2i/` on the Pi.

Battery status before and after the motor load was `throttled=0x0`. Saved
calibration SHA-256 remained
`d62c50bb69fc31a3690a6f88c97ea37d3b481ace45b70bff6d2fd2f38e651f63`.
Physical evidence: `logs/pi-check/straight-20cm/straight-20cm-3bmsyhqt/` locally
and `/home/yi/picar_target/logs/straight-20cm-3bmsyhqt/` on the Pi, including
daemon CSV, command/observation records, before/after images and cleanup status.

## Pan disabled for the damaged head support - 2026-10-11

The user reported that the pan support broke under the head assembly and fixed
the head to the chassis with double-sided tape. All four supplied configurations
now set `camera_pan_enabled` to `false`; omitted settings also disable pan.
The shared hardware adapter prevents construction/centering of the P0 pan Servo,
clears its PWM output after the vendor MCU reset, and substitutes an inert angle
interface for subsequent pan commands. Shutdown and partial startup failure also
attempt to clear P0. Tilt and steering retain their configured behavior, and the
original calibration file is preserved.

Source review used the upstream [PiCar-X constructor](https://raw.githubusercontent.com/sunfounder/picar-x/2.1.x/picarx/picarx.py),
[Robot HAT Servo](https://raw.githubusercontent.com/sunfounder/robot-hat/2.5.x/robot_hat/servo.py)
and [PWM implementation](https://raw.githubusercontent.com/sunfounder/robot-hat/2.5.x/robot_hat/pwm.py).
The pan adapter checks the supported constructor layout before initialization;
it does not modify the vendor module's global factories.

Windows Python 3.12 validation:

```powershell
py -3.12 -m unittest discover -s picar_target/tests -p 'test_*.py' -v
```

Result: **129 tests discovered, 112 passed, 17 skipped**, no failures. The skipped
checks require Linux sockets (10) or OpenCV/NumPy (7). All **17 new pan tests**
passed, including startup, later pan/reset calls, failure cleanup, unchanged
vendor factories/calibration, malformed settings and unsupported constructor
layouts. These tests use simulated hardware and do not establish physical PWM
behavior on the Pi.

**Deployed on 2026-10-11** to `/home/yi/picar_target` at `yi@192.168.0.201`
after the user connected the Pi to the new Wi-Fi network. The earlier address
`192.168.178.23` had timed out. SSH verified the Pi against its previously trusted
host key using `HostKeyAlias=192.168.178.23` and `StrictHostKeyChecking=yes`.

The installed PiCar-X constructor passed the pan adapter's compatibility
validator using its actual source and inert factory globals, without importing
hardware modules or invoking the constructor. Deployed file hashes matched the
local sources. The four configuration files differ only by the disabled-pan
setting. Existing files were backed up under
`/home/yi/picar_target/logs/pan-disable-20261011-utq5241g/previous`.
Saved calibration SHA-256 remains
`d62c50bb69fc31a3690a6f88c97ea37d3b481ace45b70bff6d2fd2f38e651f63`.

The first Pi test run passed 128 of 129 checks, including every pan test. The
existing daemon integration test checked readiness after a fixed 12 snapshots;
a diagnostic rerun showed only one camera frame and reason `acquiring_target`.
The interlock correctly kept the simulated car disarmed. That test now waits
up to five seconds for valid sensors and completed acquisition, sending hold
commands while it waits. Production safety thresholds and control behavior
were unchanged.

The final Pi run passed **all 129 tests in 39.693 seconds, with no skips**,
including all 17 pan checks, OpenCV checks and Linux process integration.
Evidence is saved under `logs/pi-check/pan-disable/` locally and
`/home/yi/picar_target/logs/pan-disable-20261011-utq5241g/` on the Pi:
`deployment.json`, `tests-on-pi.log` (initial run), `startup-test-rerun.log`,
and `tests-on-pi-final.log` (passing run).

During verification, `vcgencmd get_throttled` returned `0x50005`: undervoltage
and throttling were active, with both also recorded since boot. See the
[official bit definitions](https://github.com/RaspberryPiFoundation/documentation-pages-source-test/blob/master/raspbian/applications/vcgencmd.md).
Check the Pi's power supply before any physical driving trial.

After the user switched to battery power and rebooted, three idle checks spaced
one second apart all returned **`throttled=0x0`**, with uptime about 80 seconds.
No undervoltage or throttling was reported for this boot. All four pan settings
remained false, calibration was unchanged, and no control processes were
running. Evidence: `logs/pi-check/pan-disable/battery-status.json` locally and
`logs/pan-disable-20261011-utq5241g/battery-status.json` on the Pi. This verifies
idle battery operation only; the subsequent motor-load check is recorded above.

**Physical pan output and taped-head alignment remain unverified.** Deployment
did not initialize hardware, send PWM commands, or start a real control daemon.

## Earlier verification - 2026-10-09

The project is deployed to `/home/yi/picar_target` on the Raspberry Pi. SSH access
to `yi@192.168.178.23` succeeded after the earlier connection timeouts. Native Pi
builds and hardware-free tests passed. Live camera/ultrasonic checks succeeded.
The user confirmed correct steering and forward-wheel direction after the raised
check. A first floor trial approached and began a right arc, then stopped on
invalid sonar. The user observed the curved path and clarified that the desired
job must counter-steer back toward the original heading. That revision is tested
locally but is not deployed or physically verified. Full obstacle clearance,
final heading and physical stopping latency remain unverified.

## Verified on the Raspberry Pi

The read-only inventory is saved locally in
[`logs/pi-check/inspection.json`](logs/pi-check/inspection.json). It examined
installed files and permissions without importing hardware modules or initializing
devices. It reports:

| Item | Observed value |
| --- | --- |
| Board | Raspberry Pi 4 Model B Rev 1.1 |
| OS | Debian GNU/Linux 13 (trixie) |
| Kernel / architecture | `6.18.50+rpt-rpi-v8` / `aarch64` |
| Python | `/usr/bin/python3`, 3.13.5, 64-bit |
| Build tools | CMake 3.31.6; GCC/G++ 14.2 |
| Robot HAT | `robot_hat` 2.5.8 |
| Camera / image libraries | Picamera2 0.3.37, OpenCV Debian package 4.10.0, NumPy 2.2.4 |
| Additional installed vision library | `vilib` 0.3.20 |
| PiCar-X package | Present in `/usr/local/lib/python3.13/dist-packages/picarx`; package version absent from metadata |

Only the missing package `nlohmann-json3-dev` version `3.11.3-2.1` was installed.
The existing Python, vendor, and camera packages were retained. Installed PiCar-X
source exposes the expected steering, camera-angle, forward, stop, and distance
methods; vendor example files were inventoried without running them. Camera,
media, and I2C device nodes listed in the inventory are readable and writable by
the connected user. Permissions alone do not establish working physical sensors.

- The project compiled natively on the Pi, and both CTest suites passed: **2/2**.
  These cover the C++ control state machine and strict wire protocol.
- The full Python suite passed natively on the Pi: **45 tests in 8.851 seconds,
  no skips**. This includes mock hardware, image detection, safety logic, and
  complete C++/Python process integration. The captured output is
  [`logs/pi-check/tests-on-pi.log`](logs/pi-check/tests-on-pi.log).
- The target configuration now selects a **blue, round target** for the user's
  mousepad. Synthetic tests cover blue circles and perspective ellipses; the
  final threshold update passed all **12 affected image/adapter tests** on the Pi
  in 0.216 seconds, including pale blue versus touching dark blue background.
  Output is saved in `logs/pi-check/image-tests-on-pi.log`.
- The OV5647 camera was enumerated and a JPEG was captured without initializing
  the car's motor or servo adapter. The image is saved as
  [`logs/pi-check/camera-check.jpg`](logs/pi-check/camera-check.jpg). An initially
  blurred/red view was resolved when the user uncovered the lens; the newer image
  shows the floor and blue mousepad. The user confirmed that the mousepad is lying
  flat. The final HSV range `[90,45,120,135,255,255]` recognizes the real mousepad
  in live frames near x=387 of 640 pixels. The ellipse filters were retained.

The sensor-only preview used `tools/sensor_preview.py`, which initializes only
camera and ultrasonic trigger/echo pins. It does not initialize or command any
motor or servo, create a controller socket, or reset the HAT. A live annotated
frame is saved in `logs/pi-check/preview-detected.jpg`.

An 85.93-second snapshot of the final run is saved in
`logs/pi-check/sensor-check-final.csv`. After excluding the first 10 seconds:

- Detection succeeded in 709 of 760 distinct observed camera frames (93.3%).
  The flat, oblique pad still has dropouts; this setup is not ready for driving.
- Camera sample intervals averaged about 100 ms (approximately 10 Hz, despite
  the requested 20 fps camera setting). The flush-at-capture strategy prioritizes
  fresh exposures. Maximum observed vision age after startup was 200.282 ms,
  within the configured 350 ms budget. Two earlier startup samples exceeded it.
- The sonar sampling rate was approximately 14.97 Hz. Read ages were below
  22 ms. Readings were mostly about 256 cm and included 60 invalid readings in
  the post-startup sample. Invalid values remain invalid; they are not clear space.
- These measurements verify sensor operation and observed timing, not the pad's
  physical distance, calibrated distance accuracy, or motor stopping latency.

The user then placed a black upright book holder in front of the car. Sixteen
HTTP status snapshots collected over 4.6 seconds all reported
`distance_valid=true`, with readings from **29.71 to 30.10 cm**; the latest was
**29.95 cm**. Every snapshot reported `target_valid=false` and
`actuators_initialized=false`. The camera image
[`logs/pi-check/book-holder.jpg`](logs/pi-check/book-holder.jpg) shows the upright
black rectangular open holder; the blue pad is no longer visible.

The change from approximately 256 cm with the flat pad to approximately 30 cm
with the upright holder supports the explanation that the sensor was previously
measuring an object beyond the flat pad, which can sit below its beam. The
sensor does not identify which visual object produced an echo. These readings
demonstrate a response to the changed scene; without independently measuring the
holder's distance they do not establish calibrated accuracy. Values on both
sides of 30 cm were observed, but this sensor-only diagnostic did not test the
controller's physical stopping boundary. During those earlier sensor-only runs,
no motors or servos were initialized or commanded, and no drive or physical
stopping check was performed.

The sensor-only browser preview was left running for a bounded 900-second
session on TCP port 8080. It can be restarted using the README command; it is
not an autostart service. Saved calibration SHA-256 was rechecked after the
sensor runs and exactly matched the value below.

Saved calibration exists at `/opt/picar-x/picar-x.conf`. Inspection found steering
offset `0.0`, camera pan offset `0.0`, camera tilt offset `2.0`, and motor direction
values `[1, 1]`. The 160-byte file's SHA-256 is
`d62c50bb69fc31a3690a6f88c97ea37d3b481ace45b70bff6d2fd2f38e651f63`.
No calibration values were changed. Their presence is not evidence that physical
centering or direction is correct.

## Earlier local WSL verification

The development host is Windows with Ubuntu 24.04 under WSL and Python 3.12. The
local image tests used an isolated project environment with NumPy 2.5.3 and
OpenCV 5.0.0. These results are separate from the native Pi checks above.

- The Linux C++17 build completed with warnings enabled; both CTest suites passed.
  The control suite covers 14 named scenarios, including explicit arming,
  distinct-frame debounce, close-distance latch/rearm, target loss,
  invalid/stale/future data, sequence/payload tampering, reconnect, mode isolation,
  and steering bounds. The protocol suite checks strict types, duplicate keys,
  nonfinite numbers, and framing bounds.
- Before the blue/round target update, 41 Python tests passed across the focused
  groups: 7 adapter/image tests, 30 daemon/safety/protocol tests, and 4 complete
  process tests. The later native Pi run covers the expanded 45-test suite.
- Real Linux Unix sockets connected the C++ controller to a simulated Python
  daemon. Explicit arm produced a positive applied mock motor command; disarm
  and exit produced zero. Tests distinguish requested and applied output.
- Command timeout, malformed input while active, and reconnect stopped and
  disarmed the mock hardware. Reconnect changed the session and did not replay
  movement.
- Freezing the separate mock camera process with `SIGSTOP` did not block the
  safety loop: stale vision stopped the mock motor while commands and ultrasound
  continued. The test resumed and cleaned up its child process afterward.
- A close distance sample followed by a far sample still latched stopping.
  An arm request queued before a fault could not rearm after recovery.
- The original rectangle configuration detected synthetic green/red rectangles
  and rejected circles; this was the earlier shape mode, subsequently replaced
  by the user's blue/round configuration. Calibration-copy tests preserved
  original bytes.
- Read-only inventory and CSV timing helpers passed synthetic checks. Inventory
  did not import a deliberately hazardous mock vendor module or expose unrelated
  calibration-file entries.

Repeatable commands are in [README.md](README.md). The local CTest record is
`build-linux/Testing/Temporary/LastTest.log`. Build output, logs, and test virtual
environments are excluded by `.gitignore`.

Windows-native CMake compiler detection stalled and was interrupted. Python
temporary-directory tests encountered Windows sandbox ACL restrictions; the
equivalent Linux checks passed. The live Unix-socket executable targets Linux;
no Windows-native controller claim is made.

## Separate obstacle-avoidance job (2026-10-09)

The user requested a new job: approach the upright holder, avoid it toward a
clear side, and continue. The separate implementation and operation procedure
are in [AVOIDANCE.md](AVOIDANCE.md). The original target controller remains
available with its original behavior.

After the user manually repositioned the car to roughly one metre away, the
sensor-only preview reported **93.66 cm**, valid, with
`actuators_initialized=false`. The saved image is
[`logs/pi-check/avoidance-start.jpg`](logs/pi-check/avoidance-start.jpg).

Native Pi build and CTest passed all **3/3 suites**, including the new avoidance
core's 12 named scenarios: full phase sequence, distinct sample counts, raw
close-distance latching, malformed/reordered/stale observations, rejected
arming, reconnect, repeated arm requests, exact deadlines, second obstacles,
and unsafe configuration. The complete Python suite then passed **66 tests in
14.819 seconds** with mock hardware. This includes the real native C++ avoidance
process communicating with the Python daemon through Unix sockets and a
test-only synthetic sensor adapter: cruise, zero-output brake, turn,
continuation, and latched stop. Killing that C++ process stopped the simulated
motor in less than 300 ms. These are software results, not physical measurements.

Evidence: `logs/pi-check/ctest-with-avoidance-on-pi.log` and
`logs/pi-check/tests-with-avoidance-on-pi.log`. The short direction-check helper
also completed locally with `--mock`; no real hardware was initialized.

A final review added independent Python post-turn clearance counting. After
this change, all **25 avoidance tests passed on the Pi in 10.134 seconds** and
in WSL in 10.669 seconds. These comprise 22 pure interlock tests and three real
C++/Python process tests. Normal and immediate-clearance simulations both
complete; logged applied output proves at least 150 ms of zero-motor braking
before turning. Early continuation holds zero until three fresh distinct
clear samples have arrived after turning starts; it cannot bypass the turn
deadline. Continuation without a preceding turn latches a stop. Evidence:
`logs/pi-check/avoidance-final-tests-on-pi.log`. The earlier 66-test result is
for the preceding revision; the final focused suite covers the changed files.

The previous sensor-preview session reached its 900-second limit and exited.
The user then explicitly confirmed readiness with all wheels raised. The command
`python3 tools/check_directions.py --config avoidance.json --wheels-raised` ran
on the Pi and exited with status **0**. It requested right steering at **+20
degrees for three seconds**, left at **-20 degrees for three seconds**, center
for **two seconds**, then forward vendor command **10 for 0.30 seconds**. It
finished by commanding motor zero and steering center and running its cleanup.
The captured output is
[`logs/pi-check/direction-check-hardware.log`](logs/pi-check/direction-check-hardware.log).
This was a real hardware command sequence, distinct from the earlier mock run.

The original calibration SHA-256 was checked afterward and still matched
`d62c50bb69fc31a3690a6f88c97ea37d3b481ace45b70bff6d2fd2f38e651f63`.
A subsequent process check found no active actuator or camera owner.

The user subsequently confirmed: directions correct, right side clear, car back
on the floor about one metre away. This is operator confirmation of direction,
not a measured steering calibration.

### First floor trial: stopped during right arc

The initial sonar reading was approximately 87.4 cm. One explicit arm produced
the following successfully applied command intervals in the daemon CSV:

| Phase | Motor command | Steering | Duration to next phase |
| --- | ---: | ---: | ---: |
| Cruise | 10 | 0 degrees | 2069.811 ms |
| Brake | 0 | 0 degrees | 334.211 ms |
| Right arc | 8 | +25 degrees | 692.091 ms |
| Fault | 0 | 0 degrees | remained stopped until shutdown |

The minimum valid sonar reading was **43.59 cm**. Samples 1–706 were valid;
707–989 were invalid while sampling continued at approximately 15 Hz. There
was no straight continuation. The first invalid sample and zero motor output
appear in the same daemon row; its sensor-read-start to output-row interval is
30.384 ms. This is software log timing, not measured mechanical stopping latency.
All output applications reported success, and none requested positive motor
after the fault. During motion, the maximum sonar age was 76.401 ms, daemon-row
gap 26.310 ms and controller-row gap 73.883 ms; a freshness timeout did not cause
the stop.

Evidence files in `logs/pi-check/`: `avoidance-first-daemon.csv`,
`avoidance-first-controller.csv`, `avoidance-first-run.log`,
`avoidance-before-drive.jpg`, and `avoidance-run-0.jpg` through the saved later
frames. Both drive processes were shut down. The original calibration hash
remained unchanged.

Twenty subsequent direct ultrasonic reads returned **-1** in about 21.16 ms each
(`avoidance-raw-sonar-after-stop.json`). Inspection of the installed `_read`
implementation identifies -1 as an echo-wait timeout. It does not mean clear
space. Geometry/reflection and sensor/cabling causes remain unresolved. A
300-second sensor-only preview was started afterward; it cannot command motors.
The requested stationary broad-cardboard echo check has not yet been confirmed.

### Counter-turn revision: local only

`dogleg.json` enables right arc, diagonal bypass, left counter-arc, then straight
continuation. Left-side mode mirrors both arcs. Both C++ and Python enforce the
extra phases, phase order and deadlines. Equal arc command durations approximate
heading restoration; there is no yaw or travel-distance measurement.

Windows native GCC compiled the portable control tests and the test-only
`dogleg_core_bridge` with warnings enabled. **15 C++ scenarios passed**, including
both turn signs, phase acknowledgements and faults in the added phases. **11 new
Python tests passed**: nine pure interlock scenarios and two cross-language
core/gate scenarios. The latter exercise both sides through all phases and an
invalid sonar sample during counter-steering, using a portable stdio test bridge
and a simulated actuator delay. The existing **22 avoidance interlock tests**
also passed after the code extension. Local records are
`logs/pi-check/dogleg-local-cpp-tests.log` and `dogleg-local-python-tests.log`.

This is not a Linux production-socket or physical test of the revision. Native
Pi build, Linux integration, deployment and another drive remain pending. An
automatic approval review of a live HTTP status request failed because the
account usage limit was reached; that request was not executed. Remote work was
not rerouted around this failure. All following changes and tests were local.

### Post-recharge resume attempt (2026-10-09)

The user reported the PiCar recharged and requested continuation. The Pi at
`192.168.178.23` answered SSH, but the noninteractive login for `yi` failed with
`Permission denied (publickey,password)`. The escalated connection command was
allowed; the current blocker is SSH authentication, not the earlier approval
usage-limit failure. No remote inspection, deployment or actuator command was
executed in this attempt.

Fresh Windows GCC builds of `avoid_cpp_tests` and `dogleg_core_bridge` succeeded
with warnings enabled. All **15 C++ scenarios** and **11 dogleg Python/bridge
tests** passed. The **22 existing avoidance interlock tests** also passed.
Evidence: `logs/pi-check/recharge-local-cpp-tests.log` and
`logs/pi-check/recharge-local-dogleg-tests.log`. These remain mock/local results.

The user was given a command to authorize this computer's existing SSH public
key, keeping the password in their own terminal, and asked about the floor
position/right-side clearance after charging. Neither response had arrived at
the time of this record. Once access returns, inspect active hardware owners,
deploy and build the current source, run native CTest and Linux integration,
then check stationary sonar before any new arm action. Integration tests prefer
`build-linux/picar_avoid_controller` when present; ensure the selected binary is
fresh. Persistent no-echo readings must still inhibit motion.

### Post-recharge deployment and floor trial (2026-10-09)

SSH key access was restored after the user's `done` response. Inspection found
no competing hardware processes and `throttled=0x0`. Current source and
`dogleg.json` were deployed to `/home/yi/picar_target` and rebuilt there. All
**3/3 native CTest suites** passed, and **83 Python tests passed in 27.410 s**
without skips, including `test_dogleg_counter_steers_then_continues` through the
production Linux socket controller. No preferred stale `build-linux` binary was
present. Logs are under `logs/pi-check/recharge/native-check-0.log` through
`native-check-3.log`.

A sensor-only stationary check recorded **1,051 samples over 70.296 s**, all
valid, with median **78.20 cm**. Readings ranged from **30.76 to 184.34 cm**, so
the absence of invalid echoes does not establish accurate or noise-free ranging.
Evidence: `logs/pi-check/recharge-stationary.csv` and
`logs/pi-check/recharge/stationary-summary.json`.

The first daemon launch remained disarmed and was shut down. Its camera view
showed mostly floor even after initialization. The next launch used
`logs/recharge/trial-config.json` with camera tilt **+15 degrees**; the upright
holder and door became visible. This verified runtime angle is now also in
`dogleg.json`. Driving limits and saved calibration were unchanged. Vendor
`filedb.py` attempted sudo chmod/chown on its private calibration copy; those
permission commands failed without preventing daemon startup. The final daemon
ran without an SSH terminal to avoid pending interactive password prompts.

One explicit arm produced these successfully applied command intervals:

| Phase | Motor command | Steering | Duration to next phase |
| --- | ---: | ---: | ---: |
| Cruise | 10 | 0 degrees | 1134.527 ms |
| Brake | 0 | 0 degrees | 334.012 ms |
| Right arc | 8 | +25 degrees | 556.879 ms |
| Invalid-distance fault | 0 | 0 degrees | remained zero through shutdown |

Exactly **two distinct sonar samples**, sequences 1053 and 1054, were invalid.
Sequence 1055 recovered to **45.86 cm**, 110.894 ms after the first fault row.
The first invalid sample and zero motor output appear in the same daemon row;
read-start to row timestamp was **28.973 ms**. Row timestamps precede the
hardware application; these are software intervals, not measured mechanical
stopping latency. The minimum valid distance during motion was **46.63 cm**.
Maximum sonar age while moving was **75.329 ms**, maximum daemon-row gap
**25.463 ms**, and maximum controller-row gap **70.939 ms**. Freshness expiry did
not cause this stop.

No positive motor output or controller motor request followed the fault. Zero
output continued for another **24.447 seconds** through clean shutdown. All
logged hardware applications reported success. No bypass, counter-turn, or
straight continuation occurred. Recovered sonar ranged **45.51–47.68 cm** over
365 distinct samples, without automatic rearming.

Evidence: `logs/pi-check/recharge/trial2/analysis.json`, the daemon/controller
CSVs in that directory, `recharge-tilted.jpg`, `recharge-after-trial.jpg`, and
`recharge-status-samples.json` under `logs/pi-check`. The resulting camera view
faces the nearby door, and no 90 cm clearance was established during the turn.
This does not isolate the cause of the brief echo loss or establish the
feasibility of a different trajectory. Recharge did not resolve successful
avoidance in this setup. The later user correction identifies trajectory
planning as the priority; the earlier attribution to the door overstated what
these observations establish.

Both hardware processes were stopped. A process check found no remaining
hardware owners; the Pi still reported `throttled=0x0`, and the original
calibration SHA-256 remained
`d62c50bb69fc31a3690a6f88c97ea37d3b481ace45b70bff6d2fd2f38e651f63`.
The user was asked to reposition onto open floor with a broad upright box about
one metre ahead and at least one metre of clear space to the right and beyond.
The user subsequently rejected that setup explanation and requested attention
to trajectory planning. Relocation is not treated as the required solution.
Another arm action remains pending a justified trajectory and sensor checks.

### Geometric planning correction (2026-10-09)

Review confirmed that the deployed sequence does not plan a collision-checked
trajectory. It waits for a 90 cm sonar return after at least one second of
turning, drives diagonally for two seconds, then counter-steers for a matching
command duration. It has no footprint, obstacle extent, heading or travelled
distance model. A cleared sonar beam cannot establish whole-body clearance.
The existing timer-based mock sonar is independent of simulated vehicle pose;
its passing tests establish protocol/phase behavior rather than path feasibility.

Added the hardware-independent `python/trajectory_planner.py`, requiring
explicit geometry. It produces two opposite arcs to create lateral offset and
restore the original heading, followed by a parallel straight until the rear
of the vehicle is beyond the obstacle. Different left/right radii use different
arc lengths with equal opposite heading changes. Conservative bounds around
each interval's midpoint check the continuous body sweep, rather than checking
only path points. The planner reports only the supplied static obstacle and
ideal model; it does not infer unobserved space or physical calibration.

**12 geometric tests passed locally and on the Pi** (0.904 s on the Pi), using a separate arc integrator and polygon
distance calculation. They cover mirrored paths, unequal radii, heading
restoration, full-body passage, an intermediate corner collision despite clear
endpoints, insufficient room/heading, invalid inputs and bounded sampling.
These are synthetic fixtures, not PiCar measurements. The offline module,
CLI, tests and example are also copied to the Pi. Evidence:
`logs/pi-check/trajectory-geometry-tests-on-pi.log` (remote original:
`logs/trajectory-geometry-tests.log`).

The CLI `tools/plan_bypass.py` generated `logs/trajectory-demo.json` and
`logs/trajectory-demo.svg` from `examples/trajectory-demo.json`. The rendered
PNG was visually inspected. This explicitly illustrative example yields a
23 cm side offset, 55.526 degree peak heading, arc lengths 24.228/27.135 cm,
then 72.308 cm of parallel travel. These values are not proposed motor commands.
A too-close obstacle CLI check was rejected with exit status 2 and wrote a
rejection JSON/SVG, rather than leaving a successful-looking output.

No hardware commands were issued during this correction. The new planner is
offline and is not connected to the deployed timed controller. Measured vehicle
geometry, obstacle dimensions/placement, and motion calibration or pose feedback
remain necessary to instantiate and execute a physical path. The user was asked
for the obstacle width/depth; there is no requirement to relocate it merely to
accommodate the old timed sequence.

### Short counter-steering physical probe (2026-10-09)

After the user requested a try, a separate opt-in `counter-probe.json` mode was
implemented in both the C++ controller and Python gate. It tests immediate
counter-steering from the current position: no cruise, diagonal bypass or
continuation. Each arc is capped at 400 ms with motor command at most 8, with
200 ms requested zero-motor steering preparation before each. A three-second
global bound and independent 55 cm active-phase guard supplement the existing
raw 35 cm latch, invalid/stale sonar and communication watchdog stops. This
empirical diagnostic does not execute the offline geometric plan or establish
its missing physical calibration.

Local checks passed 20 C++ avoidance groups, 14 focused probe gate tests,
existing gate regressions and new/legacy C++–Python bridge cases. The deployed
Pi revision then passed **3/3 CTest suites** and **112 Python tests in 31.389 s**,
including the real Linux socket probe with simulated hardware. Evidence:
`logs/pi-check/counter-probe-verification/check-0.log` through `check-2.log`.

The stationary precheck recorded **1,796 valid readings**, no invalid readings,
median **79.71 cm**, range **67.84–90.48 cm**. The live daemon and controller were
then started disarmed. Fresh sonar remained around 80 cm and the camera showed
the upright holder ahead. One explicit arm completed this applied sequence:

| Applied output | Motor command | Steering | Logged interval |
| --- | ---: | ---: | ---: |
| Departure steering preparation | 0 | +25 degrees | 200.638 ms |
| Right arc | 8 | +25 degrees | 400.157 ms |
| Counter steering preparation | 0 | -25 degrees | 200.238 ms |
| Left counter-arc | 8 | -25 degrees | 400.482 ms |
| Completed latch | 0 | 0 degrees | remained zero through shutdown |

The final reason was **`avoid_probe_done`**, armed false and latched true.
There were **no invalid sonar samples or fault rows while armed**; the minimum
valid active sonar reading was **66.16 cm**, maximum active sonar age
**51.497 ms**, and maximum active daemon-row gap **26.018 ms**. Final preview
sonar was approximately **64.2 cm**. Startup and post-disconnect diagnostic
fault rows are separate from the completed active probe.

These are timestamps associated with applied-command logging, not direct
measurements of servo settling, physical heading or mechanical stopping time.
The before/after camera views support that motion occurred but do not calibrate
pose or prove obstacle clearance. No positive motor output followed completion.
The controller exited normally and the daemon stopped cleanly; a final process
check found no hardware owners. The Pi reported `throttled=0x0`, and calibration
SHA-256 still matched
`d62c50bb69fc31a3690a6f88c97ea37d3b481ace45b70bff6d2fd2f38e651f63`.

Evidence: `logs/pi-check/counter-probe-trial1/` contains daemon/controller CSVs,
`analysis.json` and the final health check. `probe-before.jpg`, `probe-after.jpg`,
`probe-status-samples.json`, numbered `probe-frame-*.jpg`, and
`early-counter-precheck.csv` are under `logs/pi-check/`. The car remains stopped;
the full obstacle pass and measured heading restoration are still pending.

## Pending physical verification

- **Camera and target:** verify sustained detections after placing the target
  upright, and retune for different lighting if needed. Flat-target dropouts remain.
- **Ultrasonic sensor:** compare readings against measured distances to an upright
  box, check close/invalid returns, and verify the configured stopping boundary.
- **Steering:** correct directions were confirmed by the user; accurate heading
  restoration by the new counter-turn remains to be measured.
- **Drive and stopping:** both floor trials approached and began a right arc,
  then stopped on invalid sonar. Coast distance, physical stop latency and
  complete obstacle clearance remain unverified.
- **Trajectory and physical readiness:** replace the unsupported fixed timing
  with a geometric path and measured motion/geometry before another trial.
  Brief echo loss during the post-recharge turn remains unexplained; fresh
  sensor checks are still required.
  Passing mock tests does not establish physical stopping performance.
  The flat mousepad may sit below the ultrasonic beam, so the physical stop test
  also needs an upright obstacle that the sensor can detect.

This record should be updated with measured sensor results and physical checks
only after those checks complete. No physical drive or stopping result is
inferred from sensor measurements, builds or mock test passes.
