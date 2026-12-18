#!/usr/bin/env python3
"""One bounded straight trial using sonar range change or an explicit timer.

Run on the Pi against a separately started avoid_daemon with the configuration
checked below. Sonar range change is not wheel odometry; never retry an early stop.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import socket
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from avoid_safety import validate_avoidance
from configuration import load_config
from protocol import Framer, finite_number, positive_sequence, encode_line


class StraightProbe:
    def __init__(self, timed_motion_ms=None):
        if timed_motion_ms is not None and (
                not finite_number(timed_motion_ms) or not 100 <= timed_motion_ms <= 1600):
            raise ValueError("timed motion must be finite in [100, 1600] milliseconds")
        self.timed_motion_ms = timed_motion_ms
        self.phase = "baseline"
        self.reason = "straight_baseline"
        self.baseline_cm = self.final_distance_cm = None
        self.stopped_at_ms = self.drive_started_ms = self.arm_at_ms = None
        self.session = None
        self.command_seq = self.observation_seq = 0
        self.previous_observation_ms = None
        self.previous_distance = None
        self.samples = deque(maxlen=8)

    def stop(self, reason, now_ms):
        if self.phase != "stopped":
            self.phase, self.reason, self.stopped_at_ms = "stopped", reason, now_ms

    def _problem(self, obs, now_ms):
        if (obs.get("type") != "observation" or type(obs.get("version")) is not int
                or obs["version"] != 1 or obs.get("mode") != "drive"
                or not isinstance(obs.get("session"), str) or not obs["session"]
                or not positive_sequence(obs.get("seq"))
                or any(type(obs.get(key)) is not bool for key in ("armed", "fault", "latched"))):
            return "straight_bad_observation"
        if self.session is not None and obs["session"] != self.session:
            return "straight_changed_session"
        if obs["seq"] <= self.observation_seq:
            return "straight_observation_sequence"
        stamp = obs.get("ts_ms")
        if (not finite_number(stamp) or not -5 <= now_ms - stamp <= 150
                or (self.previous_observation_ms is not None and stamp < self.previous_observation_ms)):
            return "straight_stale_observation"
        if self.phase != "stopped" and (obs["fault"] or obs["latched"]):
            return "straight_interlock_stop"
        if (not positive_sequence(obs.get("distance_seq"))
                or not finite_number(obs.get("distance_ts_ms"))
                or not -5 <= now_ms - obs["distance_ts_ms"] <= 200):
            return "straight_stale_sonar"
        if (obs.get("distance_valid") is not True or not finite_number(obs.get("distance_cm"))
                or not 2 <= obs["distance_cm"] <= 300):
            return "straight_invalid_sonar"
        sample = (obs["distance_seq"], obs["distance_ts_ms"], obs["distance_cm"])
        if self.previous_distance is not None:
            previous = self.previous_distance
            if sample[0] < previous[0] or sample[1] < previous[1]:
                return "straight_sonar_regression"
            if sample[0] == previous[0] and sample != previous:
                return "straight_changed_sonar"
            if (self.timed_motion_ms is None and sample[0] > previous[0]
                    and abs(sample[2] - previous[2]) > 8):
                return "straight_sonar_jump"
        return None

    def step(self, obs, now_ms):
        problem = self._problem(obs, now_ms)
        if problem:
            self.stop(problem, now_ms)
        new_distance = False
        if not problem:
            sample = (obs["distance_seq"], obs["distance_ts_ms"], obs["distance_cm"])
            new_distance = self.previous_distance is None or sample[0] > self.previous_distance[0]
            self.previous_distance = sample
            self.final_distance_cm = sample[2]
        action, motor, state = "hold", 0.0, "READY"
        if self.phase != "stopped":
            distance = obs["distance_cm"]
            if distance <= 55:
                self.stop("straight_clearance", now_ms)
            elif self.phase == "baseline":
                if obs["armed"]:
                    self.stop("straight_already_armed", now_ms)
                elif new_distance:
                    if 80 <= distance <= 250:
                        self.samples.append(distance)
                    else:
                        self.samples.clear()
                    if len(self.samples) == 8 and max(self.samples) - min(self.samples) <= 3:
                        self.baseline_cm = statistics.median(self.samples)
                        self.phase, self.reason = "arming", "avoid_arm"
                        self.arm_at_ms = now_ms
                        action = "arm"
            else:
                if now_ms - self.arm_at_ms >= 1800:
                    self.stop("straight_time_limit", now_ms)
                elif not obs["armed"]:
                    self.stop("straight_not_armed", now_ms)
                elif (self.timed_motion_ms is not None and self.drive_started_ms is not None
                      and now_ms - self.drive_started_ms >= self.timed_motion_ms):
                    self.stop("straight_time_complete", now_ms)
                elif self.timed_motion_ms is None and distance - self.baseline_cm > 3:
                    self.stop("straight_range_increased", now_ms)
                elif self.timed_motion_ms is None and self.baseline_cm - distance >= 20:
                    self.stop("straight_distance_reached", now_ms)
                else:
                    if self.phase == "arming":
                        self.drive_started_ms = now_ms
                    self.phase, self.reason = "driving", "avoid_cruise"
                    motor, state = 8.0, "APPROACHING"
        if self.phase == "stopped":
            action, motor, state = "hold", 0.0, "STOPPED"
        self.command_seq += 1
        self.session = self.session or obs.get("session")
        self.observation_seq = obs.get("seq", 0)
        self.previous_observation_ms = obs.get("ts_ms")
        return dict(type="command", version=1, session=self.session, seq=self.command_seq,
                    ts_ms=now_ms, obs_seq=obs.get("seq", 0), action=action,
                    steering_deg=0.0, motor=motor, state=state, reason=self.reason)


def validate_trial(config):
    validate_avoidance(config)
    if (config.get("camera_pan_enabled") is not False
            or config.get("avoid_restore_heading", False)
            or config.get("avoid_counter_probe", False)
            or config["avoid_trial_timeout_ms"] > 2000
            or config["avoid_cruise_motor"] != 8
            or config["avoid_turn_motor"] != 8
            or config["avoid_motor_limit"] != 8):
        raise ValueError("straight trial requires disabled pan, plain avoidance, motor cap 8 and <=2 s deadline")


def run_client(config, output, *, timed_motion_ms=None):
    """Disconnect on every exit; the daemon independently stops on disconnect."""
    validate_trial(config)
    probe, framer, records = StraightProbe(timed_motion_ms), Framer(), []
    started = time.monotonic()
    error = None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(0.15)
            connection.connect(config["socket_path"])
            while time.monotonic() - started < 10:
                chunk = connection.recv(4096)
                if not chunk:
                    raise ConnectionError("daemon disconnected")
                for obs in framer.feed(chunk):
                    now_ms = time.monotonic_ns() / 1_000_000
                    command = probe.step(obs, now_ms)
                    connection.sendall(encode_line(command))
                    records.append(dict(observation=obs, command=command))
                    if probe.stopped_at_ms is not None and now_ms - probe.stopped_at_ms >= 700:
                        return probe
            probe.stop("straight_baseline_timeout", time.monotonic_ns() / 1_000_000)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        probe.stop("straight_client_error", time.monotonic_ns() / 1_000_000)
        raise
    finally:
        # Written only after socket closure; disk delays cannot delay the stop.
        summary = dict(reason=probe.reason, control_mode="timed" if timed_motion_ms is not None else "sonar",
                       timed_motion_limit_ms=timed_motion_ms, baseline_cm=probe.baseline_cm,
                       final_distance_cm=probe.final_distance_cm,
                       sonar_reduction_cm=(None if timed_motion_ms is not None
                                           or probe.baseline_cm is None or probe.final_distance_cm is None
                                           else probe.baseline_cm - probe.final_distance_cm),
                       requested_motion_ms=(None if probe.drive_started_ms is None
                                            else probe.stopped_at_ms - probe.drive_started_ms),
                       error=error, records=records)
        Path(output).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in summary.items() if key != "records"}), flush=True)
    return probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hardware-ready", action="store_true")
    parser.add_argument("--timed-ms", type=float,
                        help="explicit 100..1600 ms supervised trial; range changes do not estimate travel")
    args = parser.parse_args()
    if not args.hardware_ready:
        parser.error("confirm clear level floor, secure taped head and reachable power switch first")
    probe = run_client(load_config(args.config), args.output, timed_motion_ms=args.timed_ms)
    return 0 if probe.reason in ("straight_distance_reached", "straight_time_complete") else 2


if __name__ == "__main__":
    raise SystemExit(main())
