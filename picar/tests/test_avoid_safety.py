"""Deterministic, hardware-free checks for the separate sonar-only trial gate."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from avoid_safety import AvoidSafety, validate_avoidance
from protocol import ProtocolError


class AvoidSafetyTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "avoidance.json").read_text())
        self.safety = AvoidSafety(self.config, "left")
        self.safety.connect()
        self.now = 1000.0
        self.sensor_seq = 0

    def distance(self, cm=100, valid=True, **changes):
        self.sensor_seq += 1
        sample = dict(distance_seq=self.sensor_seq, distance_ts_ms=self.now,
                      distance_valid=valid, distance_cm=cm)
        sample.update(changes)
        self.safety.update_distance(sample, self.now)
        return sample

    def ready(self):
        for _ in range(self.config["avoid_required_samples"]):
            self.now += 20
            self.distance()

    def command(self, action="hold", motor=0, steering=0, state="READY", reason="avoid_ready", **changes):
        observation = self.safety.observation(self.now)
        message = dict(type="command", version=1, session=self.safety.session,
                       seq=self.safety.command_seq + 1, ts_ms=self.now, obs_seq=observation["seq"],
                       action=action, steering_deg=steering, motor=motor, state=state, reason=reason)
        message.update(changes)
        self.safety.receive(message, self.now)
        return message

    def arm(self):
        self.ready()
        self.command(action="arm", reason="avoid_arm")
        self.assertTrue(self.safety.armed)

    def cruise(self, motor=10):
        self.command(motor=motor, state="APPROACHING", reason="avoid_cruise")
        return self.safety.tick(self.now)

    def begin_turn(self):
        self.arm()
        self.cruise()
        self.distance(50)
        self.command(reason="avoid_brake")
        self.now += self.config["avoid_brake_ms"] + 1
        self.distance(50)
        self.command(motor=8, steering=-25, state="APPROACHING", reason="avoid_turn")
        self.assertEqual(self.safety.tick(self.now).motor, 8)

    def test_no_camera_or_color_target_required(self):
        self.arm()
        self.assertFalse(self.safety.vision["target_valid"])
        self.assertEqual(self.cruise().motor, 10)
        self.safety.update_vision({"broken": "monitor"}, self.now)
        self.assertEqual(self.safety.tick(self.now).motor, 10)

    def test_three_distinct_new_safe_distance_samples_needed(self):
        sample = self.distance()
        for _ in range(5):
            self.safety.update_distance(sample, self.now)
            self.command(action="arm", reason="avoid_arm")
        self.assertFalse(self.safety.armed)
        self.assertEqual(self.safety.ready_samples, 1)
        self.distance(69)
        self.assertEqual(self.safety.ready_samples, 0)
        self.ready()
        self.command(action="arm", reason="avoid_arm")
        self.assertTrue(self.safety.armed)

    def test_stale_and_invalid_sonar_disarm(self):
        self.arm()
        self.cruise()
        self.distance(0, valid=False)
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.assertFalse(self.safety.armed)
        self.arm()
        self.cruise()
        self.now += self.config["distance_timeout_ms"] + 1
        self.assertEqual(self.safety.tick(self.now).reason, "stale_distance")
        self.assertFalse(self.safety.armed)

    def test_raw_35_latches_and_far_read_does_not_rearm(self):
        self.arm()
        self.cruise()
        self.distance(35)
        self.distance(100)
        self.assertTrue(self.safety.latched)
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.cruise()
        self.assertFalse(self.safety.armed)
        self.ready()
        self.command(action="arm", reason="avoid_arm")
        self.assertTrue(self.safety.armed)
        self.assertFalse(self.safety.latched)

    def test_watchdog_survives_live_distance(self):
        self.arm()
        self.cruise()
        self.now += self.config["command_timeout_ms"] + 1
        self.distance()
        self.assertEqual(self.safety.tick(self.now).reason, "command_timeout")
        self.assertEqual(self.cruise().motor, 0)

    def test_trial_deadline_cannot_be_extended_by_live_commands(self):
        self.arm()
        started = self.now
        for _ in range(99):
            self.now += 100
            self.distance()
            self.cruise()
        self.assertTrue(self.safety.armed)
        self.now = started + self.config["avoid_trial_timeout_ms"]
        self.distance()
        self.command(motor=10, state="APPROACHING", reason="avoid_cruise")
        self.assertEqual(self.safety.tick(self.now).reason, "avoid_trial_timeout")
        self.assertTrue(self.safety.latched)
        self.assertFalse(self.safety.armed)

    def test_second_arm_while_active_is_rejected(self):
        self.arm()
        with self.assertRaisesRegex(ProtocolError, "avoid_already_armed"):
            self.command(action="arm", reason="avoid_arm")
        self.assertFalse(self.safety.armed)

    def test_wrong_side_and_absolute_limits_stop(self):
        for motor, steering in ((8, 25), (13, 0), (8, -26), (-1, 0)):
            with self.subTest(motor=motor, steering=steering):
                self.arm()
                with self.assertRaises(ProtocolError):
                    self.command(motor=motor, steering=steering, state="APPROACHING")
                self.assertEqual(self.safety.tick(self.now).motor, 0)

    def test_motor_caps_and_independent_brake_interval(self):
        self.arm()
        self.assertEqual(self.cruise(motor=12).motor, 10)
        self.command(motor=12, steering=-25, state="APPROACHING", reason="avoid_turn")
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.now += self.config["avoid_brake_ms"] - 1
        self.distance(50)
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.now += 2
        self.distance(50)
        self.assertEqual(self.safety.tick(self.now).motor, 8)

    def test_cruise_cannot_push_straight_inside_trigger_distance(self):
        self.arm()
        self.distance(55)
        self.assertEqual(self.cruise().motor, 0)
        self.assertTrue(self.safety.armed)

    def test_continue_stops_at_second_obstacle(self):
        self.begin_turn()
        self.ready()
        self.command(motor=10, state="APPROACHING", reason="avoid_continue")
        self.assertEqual(self.safety.tick(self.now).motor, 10)
        self.distance(55)
        self.assertEqual(self.safety.tick(self.now).reason, "avoid_second_obstacle")
        self.assertTrue(self.safety.latched)

    def test_turn_and_continue_have_independent_deadlines(self):
        self.begin_turn()
        start = self.now
        for _ in range(29):
            self.now += 100
            self.distance(60)
            self.command(motor=8, steering=-25, state="APPROACHING", reason="avoid_turn")
        self.now = start + self.config["avoid_turn_timeout_ms"]
        self.distance(60)
        self.assertEqual(self.safety.tick(self.now).reason, "avoid_turn_timeout")
        self.begin_turn()
        self.ready()
        self.command(motor=10, state="APPROACHING", reason="avoid_continue")
        self.safety.tick(self.now)
        start = self.now
        for _ in range(19):
            self.now += 100
            self.distance()
            self.command(motor=10, state="APPROACHING", reason="avoid_continue")
        self.now = start + self.config["avoid_continue_ms"]
        self.distance()
        self.assertEqual(self.safety.tick(self.now).reason, "avoid_done")

    def test_continue_before_turn_latches(self):
        self.arm()
        self.command(motor=10, state="APPROACHING", reason="avoid_continue")
        result = self.safety.tick(self.now)
        self.assertEqual(result.motor, 0)
        self.assertEqual(result.reason, "avoid_continue_before_turn")
        self.assertTrue(self.safety.latched)

    def test_premature_continue_waits_for_three_distinct_clear_samples(self):
        self.begin_turn()
        turn_started = self.safety.turn_started_ms
        self.distance(60)
        self.command(motor=10, state="APPROACHING", reason="avoid_continue")
        self.assertEqual(self.safety.tick(self.now).reason, "avoid_clear_debouncing")
        self.assertTrue(self.safety.armed)
        self.assertIsNone(self.safety.continue_started_ms)
        self.now += 20
        sample = self.distance(100)
        for _ in range(5):
            self.safety.update_distance(sample, self.now)
        self.assertEqual(self.safety.turn_clear_samples, 1)
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.now += 20
        self.distance(100)
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.now += 20
        self.distance(100)
        self.assertEqual(self.safety.tick(self.now).motor, 10)
        self.assertEqual(self.safety.turn_started_ms, turn_started)

    def test_unclear_sample_resets_post_turn_clearance(self):
        self.begin_turn()
        self.distance(100)
        self.distance(89)
        self.assertEqual(self.safety.turn_clear_samples, 0)
        self.distance(100)
        self.distance(100)
        self.command(motor=10, state="APPROACHING", reason="avoid_continue")
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.assertIsNone(self.safety.continue_started_ms)

    def test_continue_command_at_turn_deadline_cannot_bypass_timeout(self):
        self.config["avoid_turn_timeout_ms"] = 100
        self.safety = AvoidSafety(self.config, "left")
        self.safety.connect()
        self.begin_turn()
        started = self.safety.turn_started_ms
        self.ready()
        self.now = started + 99
        self.distance()
        self.command(motor=10, state="APPROACHING", reason="avoid_continue")
        self.assertIsNone(self.safety.continue_started_ms)
        self.now = started + 100
        result = self.safety.tick(self.now)
        self.assertEqual(result.reason, "avoid_turn_timeout")
        self.assertEqual(result.motor, 0)
        self.assertTrue(self.safety.latched)

    def test_stopped_and_fault_states_cannot_command_motion(self):
        for state in ("STOPPED", "FAULT"):
            self.arm()
            with self.assertRaises(ProtocolError):
                self.command(motor=1, state=state)
            self.assertFalse(self.safety.armed)

    def test_repeated_fault_or_stop_holds_allow_fresh_explicit_recovery(self):
        for state in ("FAULT", "STOPPED"):
            self.arm()
            self.command(state=state, reason="avoid_test_stop")
            for _ in range(3):
                self.now += 20
                self.distance()
                self.command(state=state, reason="avoid_test_stop")
            self.assertEqual(self.safety.ready_samples, 3)
            self.assertFalse(self.safety.fault)
            self.command(action="arm", reason="avoid_arm")
            self.assertTrue(self.safety.armed)
            self.command(action="disarm")

    def test_protocol_replay_and_reconnect_cannot_restore_motion(self):
        self.arm()
        old = self.command(motor=10, state="APPROACHING", reason="avoid_cruise")
        with self.assertRaises(ProtocolError):
            self.safety.receive(old, self.now)
        self.safety.disconnect()
        self.safety.connect()
        self.assertEqual(self.safety.ready_samples, 0)
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.ready()
        with self.assertRaisesRegex(ProtocolError, "wrong_session"):
            self.safety.receive(old, self.now)

    def test_old_arm_before_stop_barrier_is_denied(self):
        self.ready()
        old = self.safety.observation(self.now)
        self.safety.stop("test_stop")
        self.ready()
        self.command(action="arm", reason="avoid_arm", obs_seq=old["seq"])
        self.assertFalse(self.safety.armed)

    def test_steering_sign_changes_allowed_side(self):
        self.config["steering_sign"] = -1
        self.safety = AvoidSafety(self.config, "left")
        self.safety.connect()
        self.arm()
        with self.assertRaisesRegex(ProtocolError, "avoid_wrong_side"):
            self.command(motor=8, steering=-25, state="APPROACHING")

    def test_invalid_avoidance_configuration_is_rejected(self):
        for changes in ({"mode": "observe"}, {"avoid_trial_timeout_ms": 10001},
                        {"avoid_stop_cm": 70}, {"avoid_required_samples": True},
                        {"avoid_motor_limit": float("nan")}, {"command_timeout_ms": 400},
                        {"avoid_motor_limit": 13}, {"avoid_steering_deg": 26},
                        {"avoid_stop_cm": 34}, {"avoid_start_cm": 90},
                        {"avoid_brake_ms": 149}, {"avoid_turn_timeout_ms": 3001},
                        {"avoid_continue_ms": 2001}, {"observation_timeout_ms": 201}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_avoidance({**self.config, **changes})


if __name__ == "__main__":
    unittest.main()
