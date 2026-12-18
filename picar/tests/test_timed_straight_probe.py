"""Hardware-free checks for a single supervised, time-bounded straight trial."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
from avoid_safety import AvoidSafety
from straight_probe import StraightProbe, run_client
import test_straight_probe as original


class TimedStraightProbeTests(unittest.TestCase):
    # Reuse the observation protocol and assertions without inheriting the
    # distance-mode tests, whose stopping policy deliberately differs.
    observe = original.StraightProbeTests.observe
    arm = original.StraightProbeTests.arm
    drive = original.StraightProbeTests.drive
    assert_stopped = original.StraightProbeTests.assert_stopped

    def setUp(self):
        original.StraightProbeTests.setUp(self)
        self.probe = StraightProbe(timed_motion_ms=1500.0)

    def trial_config(self):
        config = json.loads((ROOT / "avoidance.json").read_text())
        config.update(avoid_trial_timeout_ms=2000.0,
                      avoid_restore_heading=False, avoid_counter_probe=False,
                      avoid_cruise_motor=8.0, avoid_turn_motor=8.0,
                      avoid_motor_limit=8.0)
        return config

    def test_timer_starts_only_after_arm_ack_and_stops_once(self):
        self.drive()
        started_at = self.probe.drive_started_ms
        for _ in range(29):
            self.assertEqual(self.observe(armed=True)["motor"], 8)
        self.assertEqual(self.now - started_at, 1450.0)
        self.assert_stopped(self.observe(armed=True))
        self.assertEqual(self.probe.reason, "straight_time_complete")
        self.assertEqual(self.now - started_at, 1500.0)
        reason, stopped_at = self.probe.reason, self.probe.stopped_at_ms
        for armed in (False, True, False):
            self.assert_stopped(self.observe(armed=armed))
            self.assertEqual(self.probe.reason, reason)
            self.assertEqual(self.probe.stopped_at_ms, stopped_at)
        self.assertEqual(sum(c["action"] == "arm" for c in self.commands), 1)

    def test_farther_echo_jumps_cannot_restart_or_extend_timer(self):
        self.drive()
        started_at = self.probe.drive_started_ms
        for index in range(29):
            distance = 107.0 if index % 2 else 180.0
            self.assertEqual(self.observe(distance, armed=True)["motor"], 8)
            self.assertEqual(self.probe.drive_started_ms, started_at)
        self.assert_stopped(self.observe(250.0, armed=True))
        self.assertEqual(self.probe.reason, "straight_time_complete")
        self.assertEqual(self.now - started_at, 1500.0)

    def test_twenty_cm_range_reduction_does_not_complete_timed_trial(self):
        self.drive()
        self.assertEqual(self.observe(80.0, armed=True)["motor"], 8)
        self.assertEqual(self.observe(56.0, armed=True)["motor"], 8)
        self.assertEqual(self.probe.phase, "driving")

    def test_close_echo_jump_stops_immediately_before_timer(self):
        for distance in (55.0, 35.0, 2.0):
            with self.subTest(distance=distance):
                self.setUp()
                self.drive()
                self.assert_stopped(self.observe(distance, armed=True))
                self.assertEqual(self.probe.reason, "straight_clearance")
                self.assertEqual(self.probe.stopped_at_ms - self.probe.drive_started_ms, 50.0)
                self.assert_stopped(self.observe(100.0, armed=True))

    def test_invalid_stale_or_interlocked_readings_abort_without_rearming(self):
        cases = (
            {"distance_valid": False}, {"distance_cm": float("nan")},
            {"distance_cm": float("inf")}, {"distance_cm": 301.0},
            {"distance_cm": 0.0}, {"distance_ts_ms": -1.0},
            {"ts_ms": -1.0}, {"fault": True}, {"latched": True},
            {"armed": False}, {"session": "changed-session"},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                self.setUp()
                self.drive()
                self.assert_stopped(self.observe(armed=True, changes=changes))
                self.assertNotEqual(self.probe.reason, "straight_time_complete")
                self.assert_stopped(self.observe(armed=True))
                self.assertEqual(sum(c["action"] == "arm" for c in self.commands), 1)

    def test_unclear_baseline_or_missing_arm_ack_cannot_start_motion(self):
        for index in range(16):
            command = self.observe(98.0 if index % 2 else 102.0)
            self.assertEqual(command["motor"], 0)
            self.assertEqual(command["action"], "hold")
        self.setUp()
        self.arm()
        self.assert_stopped(self.observe())
        self.assert_stopped(self.observe(armed=True))
        self.assertFalse(any(c["motor"] > 0 for c in self.commands))

    def test_independent_arm_age_limit_still_stops_delayed_ack(self):
        self.probe = StraightProbe(timed_motion_ms=1600.0)
        arm_at = self.arm()
        self.assertEqual(self.observe(armed=True, elapsed=300.0)["motor"], 8)
        while self.now < arm_at + 1750.0:
            self.assertEqual(self.observe(armed=True)["motor"], 8)
        self.assert_stopped(self.observe(armed=True))
        self.assertEqual(self.probe.reason, "straight_time_limit")
        self.assertEqual(self.now - arm_at, 1800.0)
        self.assertLess(self.probe.stopped_at_ms - self.probe.drive_started_ms, 1600.0)

    def test_duration_bounds_and_types_are_validated_before_socket_connection(self):
        invalid = (True, False, 0, 99.0, 1600.01, -1,
                   float("nan"), float("inf"), -float("inf"), "1500", object())
        for duration in invalid:
            with self.subTest(duration=duration):
                with self.assertRaises(ValueError):
                    StraightProbe(timed_motion_ms=duration)
                with patch("straight_probe.socket.socket") as connection:
                    with self.assertRaises(ValueError):
                        run_client(self.trial_config(), "unused-timed-test.json",
                                   timed_motion_ms=duration)
                    connection.assert_not_called()

    def test_inclusive_duration_bounds_stop_at_requested_duration(self):
        for duration in (100, 1600):
            with self.subTest(duration=duration):
                self.setUp()
                self.probe = StraightProbe(timed_motion_ms=duration)
                self.drive()
                started_at = self.probe.drive_started_ms
                while self.now - started_at < duration - 50:
                    self.assertEqual(self.observe(armed=True)["motor"], 8)
                self.assert_stopped(self.observe(armed=True))
                self.assertEqual(self.probe.reason, "straight_time_complete")
                self.assertEqual(self.now - started_at, duration)

    def test_commands_retain_existing_independent_safety_gate(self):
        safety = AvoidSafety(self.trial_config(), "left")
        safety.connect()
        requested = []
        for index in range(1, 40):
            self.now += 50.0
            distance = 100.0 if index <= 9 else (180.0 if index % 2 else 75.0)
            safety.update_distance(dict(distance_seq=index,
                                        distance_ts_ms=self.now,
                                        distance_valid=True,
                                        distance_cm=distance), self.now)
            observation = safety.observation(self.now)
            command = self.probe.step(observation, self.now)
            requested.append(command)
            safety.receive(command, self.now)
            applied = safety.tick(self.now)
            self.assertEqual(applied.steering_deg, 0)
            self.assertEqual(applied.motor, command["motor"])
        self.assertEqual(sum(c["action"] == "arm" for c in requested), 1)
        self.assertTrue(any(c["motor"] == 8 for c in requested))
        self.assert_stopped(requested[-1])
        self.assertEqual(self.probe.reason, "straight_time_complete")
        self.assertFalse(safety.armed)
        self.assertTrue(safety.latched)


if __name__ == "__main__":
    unittest.main()
