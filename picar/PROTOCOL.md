# Local protocol version 1

Transport: Unix-domain SOCK_STREAM at the configured path. One controller at a time;
socket directory is mode 0700 and socket 0600. UTF-8 newline-delimited JSON objects,
maximum 4096 bytes including newline. No NaN, Infinity, duplicate keys, or unknown
message types. Partial reads are buffered within this bound. Invalid frames, EOF,
send failure, and oversize input stop motors, disarm, and close the connection.
Send buffers are bounded; no movement command survives reconnection.

All `*_ms` timestamps are milliseconds from Linux CLOCK_MONOTONIC (same Pi boot).
Python uses time.monotonic_ns() / 1000000; C++ uses clock_gettime(CLOCK_MONOTONIC).
They are not wall-clock/Unix times. Reject future timestamps beyond 5 ms, expired
timestamps, and non-increasing message or referenced observation sequence numbers.
Each new connection gets a random session string and starts disarmed. Sequences
start at 1 per connection. Each observation accepts at most one command.

Daemon observations (flat JSON, all fields required):

```json
{"type":"observation","version":1,"session":"random","seq":1,"ts_ms":1234.0,"vision_seq":1,"vision_ts_ms":1230.0,"width":640,"height":480,"target_valid":true,"target_x":340.0,"area":12000.0,"distance_seq":1,"distance_ts_ms":1220.0,"distance_valid":true,"distance_cm":100.0,"armed":false,"latched":false,"fault":false,"reason":"disarmed","mode":"observe"}
```

Target centroid is in pixels; area is pixels squared; distance is centimetres.
Invalid distances use distance_valid=false and distance_cm=0. A valid distance
must also be finite and inside configured sensor bounds. Vision and distance
timestamps are capture/read START times, not send times. Repeated snapshots do
not count as new valid detections. Sequence gaps are allowed; regression is not.

Controller replies (all fields required):

```json
{"type":"command","version":1,"session":"random","seq":1,"ts_ms":1235.0,"obs_seq":1,"action":"hold","steering_deg":0.0,"motor":0.0,"state":"DISARMED","reason":"disarmed"}
```

Actions: `hold`, `arm`, `disarm`. Normal drive commands use `hold`; arming uses a
fresh observation, zero motor, zero steering and `arm`. Arm is accepted only in
drive mode after local operator input, while safety data is valid and clear and
enough distinct valid camera samples have accumulated. After any fault, stop latch,
or reconnect an explicit new operator arm action is needed. `disarm` always stops.
An arm command must reference an observation emitted after the most recent
stop/fault; queued requests from before that stop cannot clear it.
Motor is a bounded nonnegative vendor command, NOT measured speed. Steering is
degrees relative to saved calibrated centre. Never reverse or search.

The daemon independently checks command age, observation reference age, mode,
session, sequence, range, arming, target visibility/alignment, sensor validity and
freshness. Any raw in-range distance at/below stop_distance_cm latches STOPPED,
including when already disarmed; filtering never suppresses it. Invalid/old safety
data, target loss, excessive image error and watchdog expiry stop and disarm.
READY means fresh detections are accumulating; APPROACHING requires an armed drive
session. Steering mode uses valid vision for steering, but always commands zero
drive motor. Observe mode never issues steering changes after hardware startup.

Commands expire after command_timeout_ms (default 300). Sensor freshness defaults:
vision_timeout_ms=350, distance_timeout_ms=300. Daemon safety loop defaults to 50 Hz;
observations and C++ command responses default to 20 Hz. A watchdog is a best-effort
software interlock, not a guarantee during hardware I/O hangs, process/OS failure,
power faults or mechanical coast. Wi-Fi/SSH loss alone is not an emergency stop.

## Separate overhead-camera job

`overhead_daemon.py` reuses this framing, schema, units, sequence validation and
explicit arming on its own socket (`/tmp/picar-overhead-yi/control.sock`) with
`overhead.json`. Its controller runs on another computer and reaches the socket
through an SSH tunnel, so it has no access to the Pi's clock: it stamps each
command with the referenced observation's `ts_ms` plus its own elapsed time
before replying, which never runs ahead of the Pi.

Vision fields are monitor data only. Arming requires three consecutive fresh
sonar readings of at least 50 cm. While armed, `APPROACHING` carries the
controller's steering and motor up to the configured caps (either steering
direction; motor nonnegative), and zero motor reports `READY`. A raw reading
at or below 35 cm latches `STOPPED`. Invalid sonar readings are tolerated
until `distance_timeout_ms + overhead_sonar_grace_ms` pass without a valid
one (`overhead_sonar_lost`). A command with state `STOPPED` or `FAULT` must
carry zero motor and disarms; the controller sends it when its own supervisor
ends a run. The armed period is capped by `overhead_trial_timeout_ms`.
[OVERHEAD.md](OVERHEAD.md) describes the whole job.

## Separate obstacle-avoidance job

`avoid_daemon.py` and `picar_avoid_controller` reuse this framing, schema, units,
sequence validation, timestamps and explicit arming protocol on a separate
socket (`/tmp/picar-avoid-yi/control.sock`). Both require the operator-selected
`--side left|right`. Use these two programs together with `avoidance.json`.

For this job, vision fields are monitor data only; invalid or absent visual
targets do not enable or inhibit motion. Arming instead requires three distinct,
fresh sonar readings at least 70 cm away. `APPROACHING` includes cruise, turn and
continuation; the `avoid_` reason identifies the phase. A zero-motor brake uses
`READY` while remaining armed. Terminal stops disarm, and rearming requires a
new operator action plus initial clearance. The independent hard-stop distance
is 35 cm. [AVOIDANCE.md](AVOIDANCE.md) specifies the turn, clearance and timing
limits. These semantics do not change the original target job.

With `dogleg.json`, `avoid_restore_heading=true` enables the additional reasons
`avoid_bypass` and `avoid_counter_turn` before `avoid_continue`. Opposite-side
steering is allowed only in the verified counter-turn phase. Intermediate zero
outputs use `avoid_counter_ready`, `avoid_continue_ready`,
`avoid_bypass_complete` or `avoid_counter_complete`. They remain armed and do not
remove the overall trial deadline. The controller uses observation `reason` to
acknowledge extra phases. Both programs must use the same configuration. The
framing and fields are unchanged; no physical heading measurement is implied.
