"""Deterministic, hardware-free checks for the overhead-controller interlock."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from configuration import load_config
from overhead_safety import OverheadSafety, validate_overhead
from protocol import ProtocolError


class OverheadSafetyTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(str(ROOT / "overhead.json"))
        self.safety = OverheadSafety(self.config)
        self.safety.connect()
        self.now = 1000.0
        self.sensor_seq = 0

    def distance(self, cm=100.0, valid=True):
        self.sensor_seq += 1
        self.safety.update_distance(dict(distance_seq=self.sensor_seq, distance_ts_ms=self.now,
                                         distance_valid=valid, distance_cm=cm if valid else 0.0), self.now)

    def command(self, action="hold", motor=0.0, steering=0.0, state="READY", reason="overhead_hold", **changes):
        observation = self.safety.observation(self.now)
        message = dict(type="command", version=1, session=self.safety.session,
                       seq=self.safety.command_seq + 1, ts_ms=self.now, obs_seq=observation["seq"],
                       action=action, steering_deg=steering, motor=motor, state=state, reason=reason)
        message.update(changes)
        self.safety.receive(message, self.now)

    def arm(self):
        for _ in range(self.config["overhead_required_samples"]):
            self.now += 60
            self.distance()
        self.command(action="arm", reason="overhead_arm")
        self.assertTrue(self.safety.armed)

    def drive(self, motor=10.0, steering=5.0):
        self.command(motor=motor, steering=steering, state="APPROACHING", reason="overhead_drive")
        return self.safety.tick(self.now)

    def test_shipped_configuration_is_valid(self):
        validate_overhead(json.loads((ROOT / "overhead.json").read_text()))

    def test_arm_needs_consecutive_clear_sonar(self):
        self.now += 60
        self.distance()
        self.command(action="arm", reason="overhead_arm")
        self.assertFalse(self.safety.armed)
        self.assertEqual(self.safety.reason, "overhead_debouncing")

    def test_arm_refused_near_obstacle(self):
        for _ in range(5):
            self.now += 60
            self.distance(45.0)
        self.command(action="arm", reason="overhead_arm")
        self.assertFalse(self.safety.armed)

    def test_drive_applies_steering_and_motor_without_camera_target(self):
        self.arm()
        applied = self.drive(motor=10.0, steering=-12.0)
        self.assertEqual((applied.motor, applied.steering_deg, applied.state), (10.0, -12.0, "APPROACHING"))
        self.assertFalse(self.safety.vision["target_valid"])

    def test_motor_and_steering_limits_reject_and_stop(self):
        self.arm()
        with self.assertRaises(ProtocolError):
            self.drive(motor=self.config["overhead_motor_limit"] + 0.5)
        self.assertFalse(self.safety.armed)
        self.assertEqual(self.safety.tick(self.now).motor, 0.0)

    def test_steering_limit_rejects(self):
        self.arm()
        with self.assertRaises(ProtocolError):
            self.drive(steering=self.config["overhead_steering_deg"] + 1)
        self.assertFalse(self.safety.armed)

    def test_close_sonar_latches_and_needs_new_arm(self):
        self.arm()
        self.drive()
        self.now += 60
        self.distance(30.0)
        applied = self.safety.tick(self.now)
        self.assertEqual((applied.motor, applied.state), (0.0, "STOPPED"))
        self.assertTrue(self.safety.latched)
        self.now += 60
        self.distance(100.0)
        self.command(motor=0.0)
        self.assertEqual(self.safety.tick(self.now).motor, 0.0)
        self.assertFalse(self.safety.armed)

    def test_invalid_sonar_tolerated_within_grace_then_stops(self):
        self.arm()
        self.assertEqual(self.drive().motor, 10.0)
        limit = self.config["distance_timeout_ms"] + self.config["overhead_sonar_grace_ms"]
        elapsed = 0
        while elapsed + 60 < limit:
            self.now += 60
            elapsed += 60
            self.distance(valid=False)
            self.assertEqual(self.drive().motor, 10.0, f"stopped after only {elapsed} ms")
        self.now += 120
        self.distance(valid=False)
        applied = self.safety.tick(self.now)
        self.assertEqual((applied.motor, applied.reason), (0.0, "overhead_sonar_lost"))
        self.assertFalse(self.safety.armed)

    def test_valid_reading_renews_sonar_grace(self):
        self.arm()
        for _ in range(40):
            self.now += 60
            self.distance(valid=False)
            self.now += 60
            self.distance(120.0)
            self.assertEqual(self.drive().motor, 10.0)

    def test_command_timeout_stops(self):
        self.arm()
        self.drive()
        self.now += self.config["command_timeout_ms"] + 1
        self.distance()
        self.assertEqual(self.safety.tick(self.now).motor, 0.0)
        self.assertFalse(self.safety.armed)

    def test_trial_deadline_latches(self):
        self.arm()
        started = self.now
        while self.now - started < self.config["overhead_trial_timeout_ms"] - 100:
            self.now += 50
            self.distance()
            self.assertEqual(self.drive().motor, 10.0)
        self.now += 150
        self.distance()
        applied = self.safety.tick(self.now)
        self.assertEqual((applied.motor, applied.reason), (0.0, "overhead_trial_timeout"))
        for _ in range(3):                           # fresh drive commands cannot keep it moving
            self.now += 50
            self.distance()
            self.assertEqual(self.drive().motor, 0.0)
        self.assertTrue(self.safety.latched)
        self.assertFalse(self.safety.armed)

    def test_remote_stop_disarms(self):
        self.arm()
        self.drive()
        self.command(state="STOPPED", reason="overhead_left_area")
        self.assertFalse(self.safety.armed)
        self.assertEqual(self.safety.tick(self.now).motor, 0.0)
        self.now += 20
        self.assertEqual(self.drive().motor, 0.0)       # not armed: motor request ignored

    def test_stop_message_may_not_carry_motor(self):
        self.arm()
        with self.assertRaises(ProtocolError):
            self.command(motor=8.0, state="STOPPED", reason="overhead_done")

    def test_disconnect_stops(self):
        self.arm()
        self.drive()
        self.safety.disconnect()
        self.assertEqual(self.safety.tick(self.now).motor, 0.0)

    def test_rearm_while_armed_is_rejected(self):
        self.arm()
        with self.assertRaises(ProtocolError):
            self.command(action="arm", reason="overhead_arm")
        self.assertFalse(self.safety.armed)

    def test_configuration_bounds(self):
        for key, value in (("overhead_motor_limit", 25.0), ("overhead_steering_deg", 40.0),
                           ("overhead_stop_cm", 5.0), ("overhead_trial_timeout_ms", 1e7),
                           ("overhead_sonar_grace_ms", 5000.0), ("overhead_required_samples", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_overhead(dict(self.config, **{key: value}))
        with self.assertRaises(ValueError):
            validate_overhead(dict(self.config, mode="observe"))


if __name__ == "__main__":
    unittest.main()
