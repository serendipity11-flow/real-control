"""Pi-side interlock for driving under an external (overhead-camera) controller.

The controller runs on another computer and reaches the daemon's Unix socket
through an SSH tunnel; framing, sequencing, timestamps and explicit arming are
unchanged from PROTOCOL.md.  The Pi cannot see where the car is, so this gate
only bounds what any controller may do: motor and steering caps, command
freshness, a sonar stop, and an armed-time deadline.  Keeping the car inside
the test area is the remote controller's job and is not checked here.
"""
from protocol import ProtocolError, finite_number, positive_sequence, validate_command
from safety import Applied, Safety


def validate_overhead(config):
    limits = {
        "overhead_stop_cm": (20, 300), "overhead_start_cm": (20, 300),
        "overhead_motor_limit": (0.1, 20), "overhead_steering_deg": (0.1, 30),
        "overhead_trial_timeout_ms": (1000, 120000),
        "overhead_sonar_grace_ms": (0, 2000),
    }
    for key, (lower, upper) in limits.items():
        value = config.get(key)
        if not finite_number(value) or not lower <= value <= upper:
            raise ValueError(f"{key} must be finite in [{lower}, {upper}]")
    samples = config.get("overhead_required_samples")
    if type(samples) is not int or not 3 <= samples <= 100:
        raise ValueError("overhead_required_samples must be an integer in [3, 100]")
    if config.get("mode") != "drive":
        raise ValueError("overhead control requires explicit drive mode configuration")
    if config.get("camera_pan_enabled") is not False:
        raise ValueError("overhead control requires camera_pan_enabled false")
    if not (config["distance_min_cm"] < config["overhead_stop_cm"]
            < config["overhead_start_cm"] <= config["distance_max_cm"]):
        raise ValueError("overhead distances must satisfy min < stop < start <= max")
    if config["overhead_motor_limit"] > config["motor_limit"]:
        raise ValueError("overhead motor limit exceeds hardware limit")
    if config["overhead_steering_deg"] > config["steering_limit_deg"]:
        raise ValueError("overhead steering exceeds hardware limit")
    if config["command_timeout_ms"] > 300 or config["distance_timeout_ms"] > 300:
        raise ValueError("overhead command and sonar freshness timeouts must be <= 300 ms")
    if config["observation_timeout_ms"] > 200:
        raise ValueError("overhead observation freshness timeout must be <= 200 ms")
    return config


class OverheadSafety(Safety):
    def __init__(self, config):
        validate_overhead(config)
        super().__init__(dict(config, stop_distance_cm=config["overhead_stop_cm"],
                              motor_limit=config["overhead_motor_limit"],
                              steering_limit_deg=config["overhead_steering_deg"]))
        self.ready_samples = 0
        self.trial_started_ms = None
        self.last_valid_ms = None       # read-start time of the newest valid sonar sample
        self.latch_reason = "overhead_obstacle_stop"

    def stop(self, reason, fault=True):
        super().stop(reason, fault=fault)
        self.ready_samples = 0
        self.trial_started_ms = None

    def latch(self, reason="overhead_obstacle_stop"):
        self.latched = True
        self.latch_reason = reason
        self.stop(reason, fault=False)

    def update_vision(self, snapshot, now_ms):
        # The Pi camera is a monitor only; it can neither enable nor inhibit motion.
        fields = {"vision_seq", "vision_ts_ms", "width", "height", "target_valid", "target_x", "area"}
        if not isinstance(snapshot, dict) or not fields <= set(snapshot):
            return
        valid = (positive_sequence(snapshot["vision_seq"])
                 and snapshot["vision_seq"] > self.vision["vision_seq"]
                 and finite_number(snapshot["vision_ts_ms"])
                 and self.vision["vision_ts_ms"] <= snapshot["vision_ts_ms"] <= now_ms + 5
                 and type(snapshot["width"]) is int and 1 <= snapshot["width"] <= 16384
                 and type(snapshot["height"]) is int and 1 <= snapshot["height"] <= 16384
                 and type(snapshot["target_valid"]) is bool
                 and finite_number(snapshot["target_x"]) and 0 <= snapshot["target_x"] < snapshot["width"]
                 and finite_number(snapshot["area"]) and 0 <= snapshot["area"] <= snapshot["width"] * snapshot["height"])
        if valid:
            self.vision = {key: snapshot[key] for key in fields}

    def update_distance(self, snapshot, now_ms):
        """Close raw readings always latch.  Invalid readings (open-floor echo
        timeouts) are recorded but tolerated for overhead_sonar_grace_ms."""
        fields = {"distance_seq", "distance_ts_ms", "distance_valid", "distance_cm"}
        try:
            valid = (isinstance(snapshot, dict) and fields <= set(snapshot)
                     and positive_sequence(snapshot["distance_seq"])
                     and type(snapshot["distance_valid"]) is bool
                     and finite_number(snapshot["distance_ts_ms"])
                     and finite_number(snapshot["distance_cm"]))
            if not valid:
                raise ValueError("invalid_distance")
            raw = snapshot["distance_cm"]
            in_range = self.config["distance_min_cm"] <= raw <= self.config["distance_max_cm"]
            if in_range and raw <= self.config["stop_distance_cm"]:
                self.latch()
            if snapshot["distance_seq"] < self.distance["distance_seq"]:
                raise ValueError("distance_sequence_regression")
            if snapshot["distance_seq"] == self.distance["distance_seq"]:
                if any(snapshot[key] != self.distance[key] for key in fields):
                    raise ValueError("changed_distance_sequence")
                return
            if snapshot["distance_ts_ms"] < self.distance["distance_ts_ms"]:
                raise ValueError("distance_time_regression")
            self.distance = {key: snapshot[key] for key in fields}
            good = in_range and snapshot["distance_valid"]
            if not good:
                self.distance["distance_valid"] = False
                self.distance["distance_cm"] = 0.0
            if good and self._fresh(snapshot["distance_ts_ms"], now_ms, self.config["distance_timeout_ms"]):
                self.last_valid_ms = snapshot["distance_ts_ms"]
                if raw >= self.config["overhead_start_cm"]:
                    self.ready_samples = min(self.ready_samples + 1, self.config["overhead_required_samples"])
                else:
                    self.ready_samples = 0
            else:
                self.ready_samples = 0
        except (KeyError, TypeError, ValueError):
            # Structurally broken or regressing sensor data is a fault, not an echo timeout.
            self.distance["distance_valid"] = False
            self.distance["distance_cm"] = 0.0
            self.stop("invalid_distance")

    def safety_reason(self, now_ms, require_distance=None):
        if self.distance["distance_valid"] and self.distance["distance_cm"] <= self.config["stop_distance_cm"]:
            return "overhead_obstacle_stop"
        if require_distance is True:    # arming: recent consecutive clear readings
            if not self._fresh(self.distance["distance_ts_ms"], now_ms, self.config["distance_timeout_ms"]):
                return "stale_distance"
            if not self.distance["distance_valid"]:
                return "invalid_distance"
            if self.distance["distance_cm"] < self.config["overhead_start_cm"]:
                return "overhead_start_clearance"
            if self.ready_samples < self.config["overhead_required_samples"]:
                return "overhead_debouncing"
            return None
        allowed = self.config["distance_timeout_ms"] + self.config["overhead_sonar_grace_ms"]
        if self.last_valid_ms is None or not self._fresh(self.last_valid_ms, now_ms, allowed):
            return "overhead_sonar_lost"
        return None

    def receive(self, message, now_ms):
        self.tick(now_ms)       # expire deadlines before a fresh command can renew anything
        was_armed = self.armed
        try:
            validate_command(message)
            if message["state"] in ("STOPPED", "FAULT") and (
                    message["motor"] != 0 or message["action"] == "arm"):
                raise ProtocolError("overhead_nonzero_stop")
            if message["action"] == "arm" and was_armed:
                raise ProtocolError("overhead_already_armed")
            super().receive(message, now_ms)
            if message["action"] == "disarm":
                self.stop("operator_disarm", fault=False)
            elif message["state"] in ("STOPPED", "FAULT"):
                # The remote supervisor ended the run (goal, geofence, lost tracking).
                self.stop(message["reason"], fault=message["state"] == "FAULT")
            elif message["action"] == "arm" and self.armed:
                self.trial_started_ms = now_ms
        except ProtocolError as exc:
            self.stop(str(exc))
            raise

    def tick(self, now_ms):
        problem = self.safety_reason(now_ms)
        if problem == "overhead_obstacle_stop":
            if not self.latched:
                self.latch()
        elif problem and (self.armed or self.command is not None):
            self.stop(problem)
        if self.command is not None and not self._fresh(
                self.command["ts_ms"], now_ms, self.config["command_timeout_ms"]):
            self.stop("command_timeout")
        if (self.armed and self.trial_started_ms is not None
                and now_ms - self.trial_started_ms >= self.config["overhead_trial_timeout_ms"]):
            self.latch("overhead_trial_timeout")
        if self.latched:
            return Applied(0.0, 0.0, "STOPPED", self.latch_reason)
        if problem:
            return Applied(0.0, 0.0, "FAULT", problem)
        if self.command is None or self.session is None:
            return Applied(0.0, 0.0, "FAULT" if self.fault else "DISARMED", self.reason)
        if not self.armed:
            ready = self.safety_reason(now_ms, require_distance=True) is None
            return Applied(0.0, 0.0, "READY" if ready else "DISARMED",
                           "overhead_ready" if ready else self.reason)
        steering = float(self.command["steering_deg"])
        motor = min(float(self.command["motor"]), self.config["overhead_motor_limit"])
        if motor == 0:
            return Applied(steering, 0.0, "READY", self.command["reason"])
        return Applied(steering, motor, "APPROACHING", self.command["reason"])
