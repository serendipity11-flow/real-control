"""Sonar-only interlock for one bounded forward obstacle-avoidance trial.

This is a separate mode: visual target detection neither enables nor inhibits
movement. Strict transport validation is shared with the target interlock.
"""
from protocol import ProtocolError, finite_number, positive_sequence, validate_command
from safety import Applied, Safety


def validate_avoidance(config):
    if type(config.get("avoid_restore_heading", False)) is not bool:
        raise ValueError("avoid_restore_heading must be boolean")
    if type(config.get("avoid_counter_probe", False)) is not bool:
        raise ValueError("avoid_counter_probe must be boolean")
    limits = {
        "avoid_start_cm": (1, 300), "avoid_trigger_cm": (1, 300),
        "avoid_stop_cm": (35, 300), "avoid_clear_cm": (1, 300),
        "avoid_cruise_motor": (0.1, 12), "avoid_turn_motor": (0.1, 12),
        "avoid_motor_limit": (0.1, 12), "avoid_steering_deg": (0.1, 25),
        "avoid_brake_ms": (150, 1000), "avoid_turn_timeout_ms": (100, 3000),
        "avoid_continue_ms": (100, 2000), "avoid_trial_timeout_ms": (1000, 10000),
    }
    for key, (lower, upper) in limits.items():
        value = config.get(key)
        if not finite_number(value) or not lower <= value <= upper:
            raise ValueError(f"{key} must be finite in [{lower}, {upper}]")
    if config.get("avoid_restore_heading", False) and not config.get("avoid_counter_probe", False):
        for key, low, high in (("avoid_depart_min_ms", 500, 1500), ("avoid_bypass_ms", 500, 2000)):
            if not finite_number(config.get(key)) or not low <= config[key] <= high:
                raise ValueError(f"{key} must be finite in [{low}, {high}]")
        if config["avoid_depart_min_ms"] >= config["avoid_turn_timeout_ms"]:
            raise ValueError("departure minimum must be below turn timeout")
    samples = config.get("avoid_required_samples")
    if type(samples) is not int or not 3 <= samples <= 100:
        raise ValueError("avoid_required_samples must be an integer in [3, 100]")
    if config.get("mode") != "drive":
        raise ValueError("avoidance requires explicit drive mode configuration")
    if not (config["distance_min_cm"] < config["avoid_stop_cm"]
            < config["avoid_trigger_cm"] < config["avoid_start_cm"]
            < config["avoid_clear_cm"] <= config["distance_max_cm"]):
        raise ValueError("avoidance distances must satisfy min < stop < trigger < start < clear <= max")
    if not (config["avoid_turn_motor"] <= config["avoid_cruise_motor"]
            <= config["avoid_motor_limit"] <= config["motor_limit"]):
        raise ValueError("avoidance motor values must satisfy turn <= cruise <= avoidance limit <= hardware limit")
    if config["avoid_steering_deg"] > config["steering_limit_deg"]:
        raise ValueError("avoidance steering exceeds hardware limit")
    if config["command_timeout_ms"] > 300 or config["distance_timeout_ms"] > 300:
        raise ValueError("avoidance command and sonar freshness timeouts must be <= 300 ms")
    if config["observation_timeout_ms"] > 200:
        raise ValueError("avoidance observation freshness timeout must be <= 200 ms")
    if config.get("avoid_counter_probe", False):
        arc_ms = config.get("avoid_probe_arc_ms")
        if not finite_number(arc_ms) or not 100 <= arc_ms <= 400:
            raise ValueError("avoid_probe_arc_ms must be finite in [100, 400]")
        if (not config.get("avoid_restore_heading", False)
                or config["avoid_trial_timeout_ms"] > 3000
                or config["avoid_cruise_motor"] > 8 or config["avoid_turn_motor"] > 8
                or config["avoid_start_cm"] < 70 or config["avoid_trigger_cm"] < 55):
            raise ValueError("unsafe counter probe configuration")
    return config


class AvoidSafety(Safety):
    def __init__(self, config, side):
        validate_avoidance(config)
        if side not in ("left", "right"):
            raise ValueError("side must be left or right")
        effective = dict(config, stop_distance_cm=config["avoid_stop_cm"],
                         motor_limit=config["avoid_motor_limit"],
                         steering_limit_deg=config["avoid_steering_deg"])
        super().__init__(effective)
        self.allowed_sign = (-1 if side == "left" else 1) * config["steering_sign"]
        self.restore_heading = config.get("avoid_restore_heading", False)
        self.counter_probe = config.get("avoid_counter_probe", False)
        self.probe_depart_prepare_ms = self.probe_counter_prepare_ms = None
        self.probe_depart_complete = False
        self.bypass_started_ms = self.counter_started_ms = self.first_arc_ms = None
        self.ready_samples = 0
        self.turn_clear_samples = 0
        self.trial_started_ms = None
        self.turn_started_ms = None
        self.continue_started_ms = None
        self.brake_started_ms = None
        self.latch_reason = "avoid_obstacle_stop"

    def stop(self, reason, fault=True):
        super().stop(reason, fault=fault)
        self.ready_samples = 0
        self.turn_clear_samples = 0
        self.trial_started_ms = self.turn_started_ms = self.continue_started_ms = None
        self.brake_started_ms = None
        self.bypass_started_ms = self.counter_started_ms = self.first_arc_ms = None
        self.probe_depart_prepare_ms = self.probe_counter_prepare_ms = None
        self.probe_depart_complete = False

    def latch(self, reason="avoid_obstacle_stop"):
        self.latched = True
        self.latch_reason = reason
        self.stop(reason, fault=False)

    def update_vision(self, snapshot, now_ms):
        # Keep only structurally sound monotonic monitor snapshots. Camera loss,
        # target loss and invalid monitor data cannot become a motion interlock.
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
        previous_sequence = self.distance["distance_seq"]
        previous_time = self.distance["distance_ts_ms"]
        super().update_distance(snapshot, now_ms)
        if self.distance["distance_seq"] == previous_sequence:
            return
        if self.distance["distance_ts_ms"] - previous_time > self.config["distance_timeout_ms"]:
            self.ready_samples = 0
            self.turn_clear_samples = 0
        fresh_valid = (self.distance["distance_valid"]
                       and self._fresh(self.distance["distance_ts_ms"], now_ms, self.config["distance_timeout_ms"]))
        if self.turn_started_ms is not None and self.continue_started_ms is None:
            if (fresh_valid and self.distance["distance_ts_ms"] >= self.turn_started_ms
                    and self.distance["distance_cm"] >= self.config["avoid_clear_cm"]):
                self.turn_clear_samples = min(self.turn_clear_samples + 1, self.config["avoid_required_samples"])
            else:
                self.turn_clear_samples = 0
        if fresh_valid and self.distance["distance_cm"] >= self.config["avoid_start_cm"]:
            self.ready_samples = min(self.ready_samples + 1, self.config["avoid_required_samples"])
        else:
            self.ready_samples = 0

    def safety_reason(self, now_ms, require_distance=None):
        if not self._fresh(self.distance["distance_ts_ms"], now_ms, self.config["distance_timeout_ms"]):
            return "stale_distance"
        if not self.distance["distance_valid"]:
            return "invalid_distance"
        if self.distance["distance_cm"] <= self.config["avoid_stop_cm"]:
            return "avoid_obstacle_stop"
        # The base envelope calls require_distance=True specifically for arm.
        if require_distance is True:
            if self.distance["distance_cm"] < self.config["avoid_start_cm"]:
                return "avoid_start_clearance"
            if self.ready_samples < self.config["avoid_required_samples"]:
                return "avoid_debouncing"
        return None

    def receive(self, message, now_ms):
        # Expire the old trial before considering another command; a fresh hold
        # cannot renew a deadline that has already passed.
        self.tick(now_ms)
        was_armed = self.armed
        try:
            validate_command(message)
            steering = message["steering_deg"]
            if steering * self.allowed_sign < 0 and not (
                    self.restore_heading and message["reason"] == "avoid_counter_turn"):
                raise ProtocolError("avoid_wrong_side")
            if message["state"] in ("STOPPED", "FAULT") and (message["motor"] != 0 or steering != 0):
                raise ProtocolError("avoid_nonzero_stop")
            if message["action"] == "arm" and message["state"] in ("STOPPED", "FAULT"):
                raise ProtocolError("avoid_invalid_arm_state")
            if message["action"] == "arm" and was_armed:
                raise ProtocolError("avoid_already_armed")
            super().receive(message, now_ms)
            if message["action"] == "disarm":
                self.stop("operator_disarm", fault=False)
            elif message["state"] == "STOPPED":
                if not self.latched or was_armed:
                    self.latch(message["reason"])
                self.armed = False
            elif message["state"] == "FAULT":
                if was_armed:
                    self.stop(message["reason"])
                else:
                    self.armed = False
                    self.fault = self.safety_reason(now_ms) is not None
                    self.reason = message["reason"]
            elif message["action"] == "arm" and self.armed:
                self.trial_started_ms = now_ms
                self.turn_started_ms = self.continue_started_ms = None
                self.turn_clear_samples = 0
                self.bypass_started_ms = self.counter_started_ms = self.first_arc_ms = None
                self.probe_depart_prepare_ms = self.probe_counter_prepare_ms = None
                self.probe_depart_complete = False
                self.brake_started_ms = now_ms
        except ProtocolError as exc:
            self.stop(str(exc))
            raise

    def _zero(self, now_ms, state, reason, steering=0.0):
        if self.brake_started_ms is None:
            self.brake_started_ms = now_ms
        return Applied(steering, 0.0, state, reason)

    def tick(self, now_ms):
        problem = self.safety_reason(now_ms)
        if problem == "avoid_obstacle_stop":
            self.latch()
        elif problem:
            self.stop(problem)
        if self.command is not None and not self._fresh(
                self.command["ts_ms"], now_ms, self.config["command_timeout_ms"]):
            self.stop("command_timeout")
        if (self.armed and self.trial_started_ms is not None
                and now_ms - self.trial_started_ms >= self.config["avoid_trial_timeout_ms"]):
            self.latch("avoid_trial_timeout")
        if self.latched:
            return self._zero(now_ms, "STOPPED", self.latch_reason)
        if problem:
            return self._zero(now_ms, "FAULT", problem)
        if self.command is None or self.session is None:
            return self._zero(now_ms, "FAULT" if self.fault else "DISARMED", self.reason)
        if not self.armed:
            ready = self.safety_reason(now_ms, require_distance=True) is None
            return self._zero(now_ms, "READY" if ready else "DISARMED",
                              "avoid_ready" if ready else "avoid_debouncing")

        steering = float(self.command["steering_deg"])
        requested_motor = float(self.command["motor"])
        if self.counter_probe:
            return self._probe(now_ms, steering, requested_motor)
        if self.restore_heading:
            return self._dogleg(now_ms, steering, requested_motor)
        # Until continuation has actually begun, its incoming command cannot
        # bypass the turn deadline, including the receive-to-actuator tick gap.
        if self.turn_started_ms is not None and self.continue_started_ms is None and (
                now_ms - self.turn_started_ms >= self.config["avoid_turn_timeout_ms"]):
            self.latch("avoid_turn_timeout")
            return self._zero(now_ms, "STOPPED", self.latch_reason)
        continuing = self.continue_started_ms is not None or self.command["reason"] == "avoid_continue"
        if self.turn_started_ms is not None and steering == 0 and requested_motor > 0:
            continuing = True
        if continuing and self.distance["distance_cm"] <= self.config["avoid_trigger_cm"]:
            self.latch("avoid_second_obstacle")
            return self._zero(now_ms, "STOPPED", self.latch_reason)
        if continuing and self.continue_started_ms is None:
            if self.turn_started_ms is None:
                self.latch("avoid_continue_before_turn")
                return self._zero(now_ms, "STOPPED", self.latch_reason)
            if self.turn_clear_samples < self.config["avoid_required_samples"]:
                # The C++ phase clock may lead the actuator clock by one sample.
                # Wait stopped for independent post-turn clearance; keep the
                # existing turn deadline so an early request never extends it.
                return self._zero(now_ms, "READY", "avoid_clear_debouncing")
        if self.continue_started_ms is not None and (
                now_ms - self.continue_started_ms >= self.config["avoid_continue_ms"]):
            self.latch("avoid_done")
            return self._zero(now_ms, "STOPPED", self.latch_reason)
        if requested_motor == 0:
            return self._zero(now_ms, "READY", self.command["reason"], steering=steering)
        if steering != 0:
            if continuing:
                self.latch("avoid_second_turn")
                return self._zero(now_ms, "STOPPED", self.latch_reason)
            if self.turn_started_ms is None:
                if self.brake_started_ms is None or now_ms - self.brake_started_ms < self.config["avoid_brake_ms"]:
                    return self._zero(now_ms, "READY", "avoid_brake", steering=steering)
                self.turn_started_ms = now_ms
                self.turn_clear_samples = 0
            motor = min(requested_motor, self.config["avoid_turn_motor"])
        else:
            if continuing:
                if self.continue_started_ms is None:
                    self.continue_started_ms = now_ms
            elif self.distance["distance_cm"] <= self.config["avoid_trigger_cm"]:
                return self._zero(now_ms, "READY", "avoid_brake")
            motor = min(requested_motor, self.config["avoid_cruise_motor"])
        self.brake_started_ms = None
        return Applied(steering, motor, "APPROACHING", self.command["reason"])

    def _probe(self, now_ms, steering, motor):
        """Two capped empirical arcs, with independent stopped steering settles.

        This mode does not execute or certify a geometric avoidance plan. Its
        tighter front-distance gate stays active throughout both short arcs.
        """
        reason = self.command["reason"]
        angle = self.allowed_sign * self.config["avoid_steering_deg"]
        arc_ms = self.config["avoid_probe_arc_ms"]

        def reject(why="avoid_phase_violation"):
            self.latch(why)
            return self._zero(now_ms, "STOPPED", why)

        if self.distance["distance_cm"] <= self.config["avoid_trigger_cm"]:
            return reject("avoid_second_obstacle")
        if (self.counter_started_ms is not None
                and now_ms - self.counter_started_ms >= arc_ms):
            return reject("avoid_probe_done")
        if (self.turn_started_ms is not None
                and now_ms - self.turn_started_ms >= arc_ms):
            self.probe_depart_complete = True

        if motor == 0:
            # The controller may brake before the first request and insert one
            # stopped frame after the departure cap. Never count a paused arc
            # as completed movement or permit steering changes during an arc.
            if (steering == 0 and self.turn_started_ms is None
                    and reason in ("avoid_arm", "avoid_brake")):
                self.probe_depart_prepare_ms = None
                return self._zero(now_ms, "READY", reason)
            if (steering == 0 and self.probe_depart_complete
                    and self.probe_counter_prepare_ms is None
                    and self.counter_started_ms is None and reason == "avoid_counter_ready"):
                return self._zero(now_ms, "READY", "avoid_probe_depart_complete")
            return reject()

        expected = {"avoid_turn": angle, "avoid_counter_turn": -angle}
        if (self.command["state"] != "APPROACHING"
                or reason not in expected or steering != expected[reason]):
            return reject()
        if reason == "avoid_turn":
            if self.probe_counter_prepare_ms is not None or self.counter_started_ms is not None:
                return reject("avoid_phase_regression")
            if self.probe_depart_complete:
                return self._zero(now_ms, "READY", "avoid_probe_depart_complete")
            if self.probe_depart_prepare_ms is None:
                self.probe_depart_prepare_ms = now_ms
            if now_ms - self.probe_depart_prepare_ms < self.config["avoid_brake_ms"]:
                return self._zero(now_ms, "READY", "avoid_probe_depart_prepare", steering=angle)
            if self.turn_started_ms is None:
                self.turn_started_ms = now_ms
        else:
            if not self.probe_depart_complete:
                return reject("avoid_probe_early_counter")
            if self.probe_counter_prepare_ms is None:
                self.probe_counter_prepare_ms = now_ms
            if now_ms - self.probe_counter_prepare_ms < self.config["avoid_brake_ms"]:
                return self._zero(now_ms, "READY", "avoid_probe_counter_prepare", steering=-angle)
            if self.counter_started_ms is None:
                self.counter_started_ms = now_ms
        self.brake_started_ms = None
        return Applied(steering, min(motor, self.config["avoid_turn_motor"], 8),
                       "APPROACHING", reason)

    def _dogleg(self, now_ms, steering, motor):
        """Bounded phase gate; equal arcs approximate heading, without yaw feedback."""
        reason = self.command["reason"]
        angle = self.allowed_sign * self.config["avoid_steering_deg"]

        def reject(why):
            self.latch(why)
            return self._zero(now_ms, "STOPPED", why)

        if self.turn_started_ms is not None and self.bypass_started_ms is None and (
                now_ms - self.turn_started_ms >= self.config["avoid_turn_timeout_ms"]):
            return reject("avoid_turn_timeout")
        if self.bypass_started_ms is not None or reason in ("avoid_bypass", "avoid_counter_turn", "avoid_continue"):
            if self.distance["distance_cm"] <= self.config["avoid_trigger_cm"]:
                return reject("avoid_second_obstacle")
        if self.continue_started_ms is not None and (
                now_ms - self.continue_started_ms >= self.config["avoid_continue_ms"]):
            return reject("avoid_done")
        if self.counter_started_ms is not None and self.continue_started_ms is None and (
                now_ms - self.counter_started_ms >= self.first_arc_ms) and reason != "avoid_continue":
            return self._zero(now_ms, "READY", "avoid_counter_complete")
        if motor == 0:
            return self._zero(now_ms, "READY", reason)
        if self.command["state"] != "APPROACHING":
            return reject("avoid_phase_violation")
        expected = {"avoid_cruise": 0, "avoid_turn": angle, "avoid_bypass": 0,
                    "avoid_counter_turn": -angle, "avoid_continue": 0}
        if reason not in expected or steering != expected[reason]:
            return reject("avoid_phase_violation")

        if reason == "avoid_cruise":
            if self.turn_started_ms is not None:
                return reject("avoid_phase_regression")
            if self.distance["distance_cm"] <= self.config["avoid_trigger_cm"]:
                return self._zero(now_ms, "READY", "avoid_brake")
            applied_motor = min(motor, self.config["avoid_cruise_motor"])
        elif reason == "avoid_turn":
            if self.bypass_started_ms is not None:
                return reject("avoid_phase_regression")
            if self.turn_started_ms is None:
                if self.brake_started_ms is None or now_ms - self.brake_started_ms < self.config["avoid_brake_ms"]:
                    return self._zero(now_ms, "READY", "avoid_brake")
                self.turn_started_ms = now_ms
                self.turn_clear_samples = 0
            applied_motor = min(motor, self.config["avoid_turn_motor"])
        elif reason == "avoid_bypass":
            if self.turn_started_ms is None or self.counter_started_ms is not None:
                return reject("avoid_phase_violation")
            if self.bypass_started_ms is None:
                if (self.turn_clear_samples < self.config["avoid_required_samples"] or
                        now_ms - self.turn_started_ms < self.config["avoid_depart_min_ms"]):
                    return self._zero(now_ms, "READY", "avoid_clear_debouncing")
                self.first_arc_ms = now_ms - self.turn_started_ms
                self.bypass_started_ms = now_ms
            if now_ms - self.bypass_started_ms >= self.config["avoid_bypass_ms"]:
                return self._zero(now_ms, "READY", "avoid_bypass_complete")
            applied_motor = min(motor, self.config["avoid_turn_motor"])
        elif reason == "avoid_counter_turn":
            if self.bypass_started_ms is None or self.continue_started_ms is not None:
                return reject("avoid_phase_violation")
            if now_ms - self.bypass_started_ms < self.config["avoid_bypass_ms"]:
                return self._zero(now_ms, "READY", "avoid_bypass_wait")
            if self.counter_started_ms is None:
                self.counter_started_ms = now_ms
            applied_motor = min(motor, self.config["avoid_turn_motor"])
        else:
            if self.counter_started_ms is None:
                return reject("avoid_continue_before_counter")
            if now_ms - self.counter_started_ms < self.first_arc_ms:
                return self._zero(now_ms, "READY", "avoid_counter_wait")
            if self.continue_started_ms is None:
                self.continue_started_ms = now_ms
            applied_motor = min(motor, self.config["avoid_cruise_motor"])
        self.brake_started_ms = None
        return Applied(steering, applied_motor, "APPROACHING", reason)
