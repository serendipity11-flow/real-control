# Obstacle avoidance and return to forward heading

The clarified job uses **`dogleg.json`** with the updated C++ controller and
Python interlock. Its path is:

**forward → brake → right arc → straight diagonal segment → left counter-arc
→ straight forward → stop**.

For a left-side path, both steering signs are reversed. Setting the wheels to
centre only stops turning; it does not restore the car's earlier heading. The
new counter-arc addresses that distinction.

**Fixed-head update, 2026-10-11:** The pan support broke and the head is taped to
the chassis. All supplied configurations now disable pan; tilt remains enabled.
The software fix was deployed on 2026-10-11 to the Pi at `192.168.0.201` after
the Wi-Fi change. Installed-source compatibility and deployed files were checked
without initializing hardware; calibration was unchanged. Physical pan output
and the taped head's alignment remain unverified. See the
[hardware update in README.md](README.md) before using the Pi's deployed daemon.

Current status: the timed revision is **deployed and built on the Pi**, with
all three native C++ test suites and 83 Python tests passing, including Linux
socket integration. Both floor trials stopped during the first right arc.
These tests establish sequencing and interlocks, not trajectory feasibility.
The controller has no geometric path, heading estimate or travelled-distance
measurement. The user's correction is accepted: the planning deficiency must
be addressed; the trial does not establish that the door prevented a feasible
alternative path. The car is stopped while geometric planning is developed.

## Geometric replacement: offline first

`python/trajectory_planner.py` plans **departure arc → immediate counter-arc →
parallel straight pass** from explicit vehicle and obstacle dimensions. The
two arcs restore the model's original heading before the straight segment;
there is no fixed two-second diagonal extension. Different measured left/right
turning radii produce different arc lengths with equal opposite heading changes.
The endpoint puts the complete rear of the car beyond the obstacle's far face.

The planner checks the swept oriented body, including between sampled poses,
against the requested obstacle clearance. It rejects infeasible members of this
two-arc path family; rejection does not prove that every possible path is blocked.
The coordinate origin is the initial rear axle, +x forward, +y right. Body front
and rear extents are measured from that axle, not from the camera or sonar.

Generate an illustrative preview locally:

```sh
python3 tools/plan_bypass.py examples/trajectory-demo.json --json logs/trajectory-demo.json --svg logs/trajectory-demo.svg
```

**The example dimensions are synthetic, not measured PiCar or room data.** This
tool has no hardware imports, arming or execution path. A successful preview
does not authorize or implement driving. It only checks the supplied obstacle;
other obstacles and model/tracking uncertainty need their own bounds.

Actual execution still needs measured car width/front/rear extents, effective
left/right turning radii, obstacle width/depth/lateral position, and the sonar
mounting offset for converting range to rear-axle coordinates. Travel and heading
feedback, or a separately validated motion calibration with uncertainty bounds,
are needed to follow the path. None of these is supplied by the existing saved
servo-centre and motor-direction calibration. Invalid/stale sonar remains a
stop condition. The old timed controller below is retained for reproducibility;
the offline planner is not yet connected to it.

## Short counter-steering probe

`counter-probe.json` is an explicit diagnostic mode for the requested next try.
After a fresh arm at 70 cm or more, it prepares the first steering angle with
motor zero, drives that arc for at most 400 ms, prepares the opposite angle with
motor zero, drives the counter-arc for at most 400 ms, then latches a stop. Each
steering preparation requests 200 ms (including reserve above the 150 ms
minimum); actual output intervals are checked in the trial log. There is no approach, diagonal
segment or final straight travel. The total trial is bounded to three seconds,
and the motor command is capped at 8.

The C++ controller and Python gate enforce the phase order independently. Any
valid distance at or below 55 cm stops this probe in every active phase;
invalid/stale sonar, the 35 cm raw latch, command timeout and disconnect also
stop it. It does not wait for a 90 cm echo to decide the first arc length.
The first physical probe completed both arcs and latched `avoid_probe_done`,
with sonar around 64 cm afterward and no sonar fault during motion. Both drive
processes were shut down. Applied-output measurements are in `VERIFICATION.md`.
Completion measures a short commanded right/left sequence; it does not establish
calibrated travel, restored physical heading or complete obstacle clearance.

Use matching configuration and side in two Pi terminals, with the normal
hardware-readiness prerequisites already satisfied:

```sh
python3 python/avoid_daemon.py --config counter-probe.json --side right --hardware-ready --duration 120
./build/picar_avoid_controller --config counter-probe.json --side right
```

Both begin disarmed. One explicit `arm` performs one probe, and `quit` closes
the controller. The probe is independent of the offline geometric planner;
its results help characterize steering before attempting a full planned pass.

## Earlier timed dogleg sequence

Use the same initial clearance, arming, brake, hard-stop and ten-second total
limit described below. With `dogleg.json`, the first arc lasts at least 1 second
and requires three clear sonar samples before it may finish. The car then uses
motor command 8 with centred steering for at most 2 seconds along the diagonal.
It counter-steers at the opposite 25-degree angle and the same motor command,
using the first arc's duration as its bound. It then centres the wheels and
continues at command 10 for at most 2 seconds before stopping.

The Python gate independently checks phase order, clearance, motor bounds and
timers. The C++ controller waits for phase acknowledgements. A second front
obstacle at or below 55 cm stops bypass, counter-turn or continuation; invalid
or stale sonar still stops immediately. No reverse or automatic retries occur.

Equal-duration arcs only **approximate** the original heading. There is no
heading sensor or wheel-distance feedback. Slip, steering asymmetry and servo
motion affect the result, and a timed diagonal segment cannot prove the whole
obstacle has been passed. Supervised tuning is required; this is not a claim of
precise heading restoration or return to the original lane.

The camera tilt is +15 degrees in `dogleg.json`; the post-recharge trial verified
that this shows the upright obstacle instead of mostly floor. This is a runtime
camera setting and does not change saved servo calibration or driving limits.

The Pi commands are:

```sh
python3 python/avoid_daemon.py --config dogleg.json --side right --hardware-ready
```

In a second Pi terminal:

```sh
./build/picar_avoid_controller --config dogleg.json --side right
```

Keep stdin open and type `arm` only after valid sonar and the setup are ready.
Run `python3 -m unittest discover -s tests -p 'test_dogleg*.py' -v` after building;
this includes a portable C++/Python core-and-gate test bridge. The complete
`python3 -m unittest discover -s tests -v` suite also exercises the real Linux
socket controller with mocked hardware. Physical completion remains pending.

## Earlier single-arc configuration

The following describes `avoidance.json`, retained to reproduce the first trial.
It lacks the counter-arc requested afterward. Use `dogleg.json` for the revised
job once the new code has been deployed and verified.

This is a separate job from colored-target approach. It uses the forward-facing
ultrasonic sensor; the camera is a monitor and a blue target is not required.
The original `config.json` and target controller retain their original behavior.

Use a rigid upright obstacle on a clear, level floor. Position the car roughly
one metre in front of it. Confirm that the selected side and the area beyond are
clear, with no stairs, trailing cables, people or animals. The single fixed
ultrasonic sensor cannot inspect side clearance or identify the whole obstacle.
Steering direction and forward motor direction must be checked before a floor
trial. Keep the physical power switch accessible.

## Bounded behavior

1. Start disarmed. Require three distinct fresh ultrasonic samples at least
   70 cm away before accepting an explicit `arm` command.
2. Drive forward with vendor command 10. At 55 cm, command zero and pause for
   at least 150 ms before turning.
3. Steer 25 degrees toward the selected clear side, using command 8. Once three
   distinct samples report at least 90 cm ahead, straighten the wheels.
4. Continue for at most two seconds, then stop. A second obstacle at or below
   55 cm during this continuation stops the trial.

The Python interlock separately counts the three clear samples after turning
starts. If its sensor count lags the controller, it holds the motors at zero
until clearance is confirmed, while retaining the original turn deadline.

A raw valid reading at or below 35 cm latches a stop. Invalid/stale sonar,
communication failure or command timeout also stops. A turn lasting three
seconds or a trial lasting ten seconds stops; no automatic retries occur.
Rearming requires a new explicit action and the initial clearance again.
There is no reverse, side scan or timed return to the original heading.

Motor commands are vendor values, not measured speed or PWM percentages. These
limits are a starting point for supervised testing, not a guarantee of clearance,
distance traveled or stopping performance. The car has no assumed wheel encoders.

## Build and mock checks on the Pi

```sh
cd ~/picar_target
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
python3 -m unittest discover -s tests -p 'test_avoid*.py' -v
```

Use `--mock` in place of `--hardware-ready` for simulated sensor/hardware testing.
Mock completion does not verify real steering or physical obstacle clearance.

## Run after the test area is ready

Stop `tools/sensor_preview.py` and any other camera/GPIO owners first. Hardware
startup centres steering and tilt and stops the drive motors, using a private
copy of saved calibration. With the updated adapter and supplied configurations,
pan stays disabled and startup commands its output to zero. Do not run both jobs
at once.

For the first direction check, support **all wheels off the floor**, then run on
the Pi:

```sh
python3 tools/check_directions.py --config avoidance.json --wheels-raised
```

This requests right steering for three seconds, left for three seconds, then
centre. It runs the wheels forward at command 10 for 0.30 seconds and stops.
Confirm the steering labels match the wheels as viewed in the car's forward
direction, and that both driven wheels would propel the car forward. If either
is wrong, stop and correct the direction setting before a floor trial. The
helper's `--mock` option never initializes real hardware.

Pi terminal A, for a clear path to the right:

```sh
cd ~/picar_target
python3 python/avoid_daemon.py --config avoidance.json --side right --hardware-ready
```

Pi terminal B:

```sh
cd ~/picar_target
./build/picar_avoid_controller --config avoidance.json --side right
```

Use `left` in both commands for a clear left-side path. Both start disarmed.
When ready, type `arm` and Enter in terminal B. Type `disarm`, `quit` or Ctrl+C
to stop. Each trial ends stopped; another run needs a new arm action. Logs go to
`logs/avoidance/`. The preview is at `http://192.168.0.201:8080/`.

The settings specific to this job use the `avoid_` prefix in `avoidance.json`.
The C++ policy and Python interlocks independently bound motor/steering commands,
sonar ages, command age and trial duration. They cannot guarantee stopping after
hardware I/O, process, OS or power failure. Closing SSH/Wi-Fi is not an emergency
stop. Keep the test supervised and use the physical power switch if needed.

## Verification status

Implementation, native build and mock results are recorded in `VERIFICATION.md`.
No successful physical avoidance trial is claimed until its observed result is
recorded there.
