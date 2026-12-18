"""Hardware-free checks for the single, bounded straight-drive probe."""
import json
from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))
from protocol import validate_command
from avoid_safety import AvoidSafety
from straight_probe import StraightProbe


class StraightProbeTests(unittest.TestCase):
    def setUp(self):
        self.probe = StraightProbe()
        self.now = 1000.0
        self.sequence = 0
        self.sensor_sequence = 0
        self.sensor_timestamp = 0.0
        self.last_observation = None
        self.commands = []

    def observe(self, distance=100.0, *, new_distance=True, armed=False,
                elapsed=50.0, changes=None):
        self.now += elapsed
        self.sequence += 1
        if new_distance:
            self.sensor_sequence += 1
            self.sensor_timestamp = self.now
        observation = dict(
            type="observation", version=1, session="straight-probe-test",
            seq=self.sequence, ts_ms=self.now,
            vision_seq=self.sequence, vision_ts_ms=self.now,
            width=640, height=480, target_valid=False, target_x=0.0, area=0.0,
            distance_seq=self.sensor_sequence,
            distance_ts_ms=self.sensor_timestamp,
            distance_valid=True, distance_cm=distance,
            armed=armed, latched=False, fault=False,
            reason="avoid_arm" if armed else "avoid_ready", mode="drive",
        )
        if changes:
            observation.update(changes)
        self.last_observation = observation
        command = self.probe.step(observation, self.now)
        self.commands.append(command)
        validate_command(command)
        self.assertEqual(command["steering_deg"], 0)
        self.assertIn(command["motor"], (0, 8))
        return command

    def arm(self):
        for index in range(8):
            command = self.observe()
            self.assertEqual(command["motor"], 0)
            self.assertEqual(command["action"], "arm" if index == 7 else "hold")
        self.assertEqual(self.probe.phase, "arming")
        self.assertAlmostEqual(self.probe.baseline_cm, 100.0)
        return self.now

    def drive(self):
        arm_time = self.arm()
        command = self.observe(armed=True)
        self.assertEqual(command["action"], "hold")
        self.assertEqual(command["state"], "APPROACHING")
        self.assertEqual(command["motor"], 8)
        self.assertEqual(self.probe.phase, "driving")
        self.assertIsNotNone(self.probe.drive_started_ms)
        return arm_time

    def assert_stopped(self, command):
        self.assertEqual(self.probe.phase, "stopped")
        self.assertEqual(command["action"], "hold")
        self.assertEqual(command["state"], "STOPPED")
        self.assertEqual(command["motor"], 0)
        self.assertEqual(command["steering_deg"], 0)
        self.assertTrue(self.probe.reason)
        self.assertIsNotNone(self.probe.stopped_at_ms)

    def test_nominal_twenty_cm_trial_arms_once_then_stays_stopped(self):
        self.drive()
        for distance in (95.0, 90.0, 85.0):
            self.assertEqual(self.observe(distance, armed=True)["motor"], 8)
        self.assert_stopped(self.observe(80.0, armed=True))
        self.assertAlmostEqual(self.probe.final_distance_cm, 80.0)
        reason, stopped_at = self.probe.reason, self.probe.stopped_at_ms
        for _ in range(10):
            self.assert_stopped(self.observe(100.0))
            self.assertEqual(self.probe.reason, reason)
            self.assertEqual(self.probe.stopped_at_ms, stopped_at)
        self.assertEqual(sum(command["action"] == "arm" for command in self.commands), 1)

    def test_repeated_sensor_sample_never_counts_as_stationary_baseline(self):
        self.observe()
        for _ in range(10):
            command = self.observe(new_distance=False, elapsed=10.0)
            self.assertEqual(command["motor"], 0)
            self.assertNotEqual(command["action"], "arm")
        self.assertEqual(self.probe.phase, "baseline")
        for index in range(7):
            command = self.observe()
            self.assertEqual(command["motor"], 0)
            self.assertEqual(command["action"], "arm" if index == 6 else "hold")

    def test_out_of_band_or_unstable_baseline_never_arms(self):
        for samples in ((79.0,) * 8, (251.0,) * 8, (98.0, 102.0) * 4):
            with self.subTest(samples=samples):
                self.setUp()
                for distance in samples:
                    command = self.observe(distance)
                    self.assertEqual(command["motor"], 0)
                    self.assertNotEqual(command["action"], "arm")

    def test_arm_requires_immediate_clean_acknowledgement(self):
        for changes in ({}, {"armed": True, "fault": True},
                        {"armed": True, "latched": True}):
            with self.subTest(changes=changes):
                self.setUp()
                self.arm()
                self.assert_stopped(self.observe(changes=changes))
                self.assert_stopped(self.observe(armed=True))
                self.assertEqual(sum(command["action"] == "arm" for command in self.commands), 1)

    def test_live_sensor_and_command_stream_cannot_extend_arm_deadline(self):
        arm_time = self.drive()
        while self.now < arm_time + 1750.0:
            self.assertEqual(self.observe(armed=True)["motor"], 8)
        self.assert_stopped(self.observe(armed=True))
        self.assertEqual(self.now - arm_time, 1800.0)

    def test_runtime_faults_abort_without_rearming(self):
        cases = (
            {"distance_valid": False}, {"fault": True}, {"latched": True},
            {"armed": False}, {"distance_cm": 0.0},
            {"distance_cm": 55.0}, {"distance_cm": 104.0},
            {"distance_cm": 91.0}, {"distance_cm": float("nan")},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                self.setUp()
                self.drive()
                self.assert_stopped(self.observe(armed=True, changes=changes))
                self.assert_stopped(self.observe(armed=True))

    def test_sensor_jump_is_checked_against_previous_distinct_sample(self):
        self.drive()
        self.assertEqual(self.observe(95.0, armed=True)["motor"], 8)
        self.assert_stopped(self.observe(86.0, armed=True))

    def test_stale_observation_or_distance_aborts(self):
        for field, age in (("ts_ms", 151.0), ("distance_ts_ms", 201.0)):
            with self.subTest(field=field):
                self.setUp()
                self.drive()
                self.assert_stopped(self.observe(
                    armed=True, elapsed=250.0,
                    changes={field: self.now + 250.0 - age}))

    def test_session_sequence_or_sensor_time_regression_aborts(self):
        for change in ("session", "obs_sequence", "sensor_sequence", "sensor_time",
                       "changed_repeated_sample"):
            with self.subTest(change=change):
                self.setUp()
                self.drive()
                previous = self.last_observation
                changes = {
                    "session": {"session": "unexpected-session"},
                    "obs_sequence": {"seq": previous["seq"]},
                    "sensor_sequence": {"distance_seq": previous["distance_seq"] - 1},
                    "sensor_time": {"distance_ts_ms": previous["distance_ts_ms"] - 1},
                    "changed_repeated_sample": {
                        "distance_seq": previous["distance_seq"],
                        "distance_ts_ms": previous["distance_ts_ms"],
                        "distance_cm": 99.0,
                    },
                }[change]
                self.assert_stopped(self.observe(armed=True, changes=changes))

    def test_commands_work_with_existing_independent_safety_gate(self):
        config = json.loads((ROOT / "avoidance.json").read_text())
        config.update(avoid_trial_timeout_ms=2000.0,
                      avoid_restore_heading=False, avoid_counter_probe=False,
                      avoid_cruise_motor=8.0, avoid_turn_motor=8.0,
                      avoid_motor_limit=8.0)
        safety = AvoidSafety(config, "left")
        safety.connect()
        requested = []
        for index, distance in enumerate([100.0] * 9 + [95.0, 90.0, 85.0, 80.0], 1):
            self.now += 50.0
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
        self.assertTrue(any(command["motor"] == 8 for command in requested))
        self.assertEqual(sum(command["action"] == "arm" for command in requested), 1)
        self.assert_stopped(requested[-1])
        self.assertFalse(safety.armed)
        self.assertTrue(safety.latched)


if __name__ == "__main__":
    unittest.main()
