"""Independent daemon interlock; pure logic, monotonic times in milliseconds."""
from collections import OrderedDict
from dataclasses import dataclass
import uuid

from protocol import ProtocolError, finite_number, positive_sequence, validate_command


@dataclass(frozen=True)
class Applied:
    steering_deg: object
    motor: float
    state: str
    reason: str


class Safety:
    def __init__(self, config):
        self.config = config
        self.mode = config["mode"]
        self.session = None
        self.armed = False
        self.latched = False
        self.fault = False
        self.reason = "disarmed"
        self.command = None
        self.command_seq = 0
        self.reference_seq = 0
        self.observation_seq = 0
        self.arm_after_observation = 0
        self.observations = OrderedDict()
        self.detections = 0
        self.vision = dict(vision_seq=0, vision_ts_ms=0.0,
                           width=config["camera_width"], height=config["camera_height"],
                           target_valid=False, target_x=0.0, area=0.0)
        self.distance = dict(distance_seq=0, distance_ts_ms=0.0,
                             distance_valid=False, distance_cm=0.0)

    def stop(self, reason, fault=True):
        self.armed = False
        self.arm_after_observation = self.observation_seq
        self.command = None
        self.fault = fault
        self.reason = reason

    def connect(self):
        self.stop("disarmed", fault=False)
        self.detections = 0
        self.session = uuid.uuid4().hex
        self.command_seq = self.reference_seq = self.observation_seq = 0
        self.arm_after_observation = 0
        self.observations.clear()
        return self.session

    def disconnect(self, reason="disconnected"):
        self.stop(reason)
        self.session = None
        self.observations.clear()

    def latch(self):
        self.latched = True
        self.stop("obstacle_stop", fault=False)

    def _fresh(self, timestamp, now_ms, maximum_age):
        return finite_number(timestamp) and timestamp >= 0 and -5 <= now_ms - timestamp <= maximum_age

    def update_vision(self, snapshot, now_ms):
        fields = {"vision_seq", "vision_ts_ms", "width", "height", "target_valid", "target_x", "area"}
        try:
            valid = (isinstance(snapshot, dict) and fields <= set(snapshot)
                     and positive_sequence(snapshot["vision_seq"])
                     and type(snapshot["target_valid"]) is bool
                     and type(snapshot["width"]) is int and 1 <= snapshot["width"] <= 16384
                     and type(snapshot["height"]) is int and 1 <= snapshot["height"] <= 16384
                     and finite_number(snapshot["vision_ts_ms"])
                     and finite_number(snapshot["target_x"])
                     and finite_number(snapshot["area"])
                     and 0 <= snapshot["target_x"] < snapshot["width"]
                     and 0 <= snapshot["area"] <= snapshot["width"] * snapshot["height"])
            if not valid or snapshot["vision_seq"] < self.vision["vision_seq"]:
                raise ValueError("invalid_vision")
            if snapshot["vision_seq"] == self.vision["vision_seq"]:
                if any(snapshot[key] != self.vision[key] for key in fields):
                    raise ValueError("changed_vision_sequence")
                return
            if snapshot["vision_ts_ms"] < self.vision["vision_ts_ms"]:
                raise ValueError("vision_time_regression")
            self.vision = {key: snapshot[key] for key in fields}
            if self._vision_reason(now_ms) is None:
                self.detections = min(self.detections + 1, self.config["required_detections"])
            else:
                self.detections = 0
                self.stop(self._vision_reason(now_ms))
        except (KeyError, TypeError, ValueError):
            self.vision["target_valid"] = False
            self.detections = 0
            self.stop("invalid_vision")

    def update_distance(self, snapshot, now_ms):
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
            # Even a stale or flagged-invalid raw in-range close reading must stop.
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
            if not in_range or not snapshot["distance_valid"]:
                self.distance["distance_valid"] = False
                self.distance["distance_cm"] = 0.0
                if self.mode == "drive":
                    self.stop("invalid_distance")
        except (KeyError, TypeError, ValueError):
            self.distance["distance_valid"] = False
            self.distance["distance_cm"] = 0.0
            if self.mode == "drive":
                self.stop("invalid_distance")

    def _vision_reason(self, now_ms):
        if not self._fresh(self.vision["vision_ts_ms"], now_ms, self.config["vision_timeout_ms"]):
            return "stale_vision"
        if not self.vision["target_valid"] or self.vision["area"] < self.config["min_area_px"]:
            return "target_lost"
        error = (self.vision["target_x"] - self.vision["width"] / 2) / (self.vision["width"] / 2)
        if abs(error) > self.config["max_target_error"]:
            return "target_misaligned"
        return None

    def safety_reason(self, now_ms, require_distance=None):
        reason = self._vision_reason(now_ms)
        if reason:
            return reason
        if require_distance is None:
            require_distance = self.mode == "drive"
        if require_distance:
            if not self._fresh(self.distance["distance_ts_ms"], now_ms, self.config["distance_timeout_ms"]):
                return "stale_distance"
            if not self.distance["distance_valid"]:
                return "invalid_distance"
            if self.distance["distance_cm"] <= self.config["stop_distance_cm"]:
                return "obstacle_stop"
        if self.detections < self.config["required_detections"]:
            return "acquiring_target"
        return None

    def receive(self, message, now_ms):
        """Reject malformed/stale commands; caller closes the connection on error."""
        try:
            validate_command(message)
            if self.session is None or message["session"] != self.session:
                raise ProtocolError("wrong_session")
            if message["seq"] <= self.command_seq or message["obs_seq"] <= self.reference_seq:
                raise ProtocolError("replayed_command")
            if not self._fresh(message["ts_ms"], now_ms, self.config["command_timeout_ms"]):
                raise ProtocolError("stale_command")
            reference = self.observations.get(message["obs_seq"])
            if reference is None or not self._fresh(reference, now_ms, self.config["observation_timeout_ms"]):
                raise ProtocolError("stale_observation_reference")
            if not 0 <= message["motor"] <= self.config["motor_limit"]:
                raise ProtocolError("motor_range")
            if abs(message["steering_deg"]) > self.config["steering_limit_deg"]:
                raise ProtocolError("steering_range")
            if self.mode != "drive" and message["motor"] != 0:
                raise ProtocolError("mode_motor_violation")
            if self.mode == "observe" and message["steering_deg"] != 0:
                raise ProtocolError("mode_steering_violation")
            if message["action"] == "arm" and (
                    self.mode != "drive" or message["motor"] != 0 or message["steering_deg"] != 0):
                raise ProtocolError("invalid_arm")
            self.command_seq = message["seq"]
            self.reference_seq = message["obs_seq"]
            # Remove every older reference so no delayed movement can be replayed.
            while self.observations and next(iter(self.observations)) <= self.reference_seq:
                self.observations.popitem(last=False)
            self.command = dict(message)
            if message["action"] == "disarm":
                self.armed = False
                self.fault = False
                self.reason = "operator_disarm"
            elif message["action"] == "arm":
                reason = self.safety_reason(now_ms, require_distance=True)
                if message["obs_seq"] <= self.arm_after_observation:
                    reason = "arm_before_stop"
                if reason is None:
                    self.latched = False
                    self.armed = True
                    self.fault = False
                    self.reason = "armed"
                else:
                    self.armed = False
                    self.reason = reason
            elif self.safety_reason(now_ms) is None:
                self.fault = False
        except ProtocolError as exc:
            self.stop(str(exc))
            raise

    def tick(self, now_ms):
        steering = None if self.mode == "observe" else 0.0
        sensor_reason = self.safety_reason(now_ms)
        if self._vision_reason(now_ms):
            self.detections = 0
        if sensor_reason and sensor_reason != "acquiring_target":
            self.stop(sensor_reason)
        if self.command is not None and not self._fresh(
                self.command["ts_ms"], now_ms, self.config["command_timeout_ms"]):
            self.stop("command_timeout")
        if self.latched:
            self.armed = False
            return Applied(steering, 0.0, "STOPPED", "obstacle_stop")
        if sensor_reason:
            self.armed = False
            state = "READY" if sensor_reason == "acquiring_target" else "FAULT"
            return Applied(steering, 0.0, state, sensor_reason)
        if self.command is None or self.session is None:
            self.armed = False
            return Applied(steering, 0.0, "FAULT" if self.fault else "DISARMED", self.reason)
        if self.command["action"] == "disarm":
            return Applied(steering, 0.0, "DISARMED", "operator_disarm")
        if self.mode == "observe":
            return Applied(None, 0.0, "DISARMED", "observe_mode")
        if self.mode == "steering":
            return Applied(self.command["steering_deg"], 0.0, "READY", "steering_mode")
        if not self.armed:
            return Applied(0.0, 0.0, "DISARMED", "disarmed")
        motor = min(float(self.command["motor"]), self.config["motor_forward"])
        # The daemon independently imposes the distance slowdown as well.
        if self.distance["distance_cm"] < self.config["slow_distance_cm"]:
            fraction = ((self.distance["distance_cm"] - self.config["stop_distance_cm"])
                        / (self.config["slow_distance_cm"] - self.config["stop_distance_cm"]))
            motor = min(motor, self.config["motor_forward"] * fraction)
        return Applied(float(self.command["steering_deg"]), motor, "APPROACHING", "approaching")

    def observation(self, now_ms):
        applied = self.tick(now_ms)
        self.observation_seq += 1
        self.observations[self.observation_seq] = now_ms
        while len(self.observations) > 128:
            self.observations.popitem(last=False)
        return dict(type="observation", version=1, session=self.session,
                    seq=self.observation_seq, ts_ms=now_ms,
                    **self.vision, **self.distance, armed=self.armed,
                    latched=self.latched, fault=self.fault,
                    reason=applied.reason, mode=self.mode)
