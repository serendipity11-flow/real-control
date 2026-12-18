"""Counter-steering sequence and interlocks, with no hardware imports."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from avoid_safety import AvoidSafety, validate_avoidance
from protocol import ProtocolError


class DoglegTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "dogleg.json").read_text())
        self.s = AvoidSafety(self.config, "right")
        self.s.connect()
        self.now, self.seq = 1000, 0

    def step(self, reason="avoid_ready", motor=0, steering=0, cm=100,
             dt=50, action="hold", valid=True):
        self.now += dt
        self.seq += 1
        self.s.update_distance(dict(distance_seq=self.seq, distance_ts_ms=self.now,
                                   distance_cm=cm, distance_valid=valid), self.now)
        obs = self.s.observation(self.now)
        self.s.receive(dict(type="command", version=1, session=self.s.session,
                            seq=self.s.command_seq + 1, obs_seq=obs["seq"], ts_ms=self.now,
                            action=action, steering_deg=steering, motor=motor,
                            state="APPROACHING" if motor else "READY", reason=reason), self.now)
        return self.s.tick(self.now)

    def arm(self):
        for _ in range(3):
            self.step()
        self.step("avoid_arm", action="arm")
        self.assertTrue(self.s.armed)

    def turn(self):
        self.arm()
        self.step("avoid_cruise", 10)
        self.step("avoid_brake", cm=50)
        self.step("avoid_brake", cm=50, dt=150)
        self.assertEqual(self.step("avoid_turn", 8, 25, cm=50).motor, 8)

    def bypass(self):
        self.turn()
        for _ in range(20):
            self.step("avoid_turn", 8, 25)
        result = self.step("avoid_bypass", 8)
        self.assertEqual((result.motor, result.steering_deg), (8, 0))

    def counter(self):
        self.bypass()
        for _ in range(40):
            self.step("avoid_bypass", 8)
        result = self.step("avoid_counter_turn", 8, -25)
        self.assertEqual((result.motor, result.steering_deg), (8, -25))

    def continuing(self):
        self.counter()
        arc = self.s.first_arc_ms
        start = self.s.counter_started_ms
        while self.now - start < arc:
            self.step("avoid_counter_turn", 8, -25)
        result = self.step("avoid_continue", 10)
        self.assertEqual((result.motor, result.steering_deg), (10, 0))

    def test_complete_sequence_caps_counter_and_finishes_stopped(self):
        self.continuing()
        for _ in range(40):
            result = self.step("avoid_continue", 10)
        self.assertEqual(result.motor, 0)
        self.assertTrue(self.s.latched)
        self.assertFalse(self.s.armed)

    def test_minimum_departure_and_three_clear_samples(self):
        self.turn()
        for _ in range(3):
            self.step("avoid_turn", 8, 25)
        self.assertEqual(self.step("avoid_bypass", 8).motor, 0)
        self.assertIsNone(self.s.bypass_started_ms)
        self.assertTrue(self.s.armed)

    def test_cannot_skip_bypass_or_counter(self):
        self.turn()
        self.assertEqual(self.step("avoid_counter_turn", 8, -25).motor, 0)
        self.assertTrue(self.s.latched)
        self.setUp()
        self.bypass()
        self.assertEqual(self.step("avoid_continue", 10).motor, 0)
        self.assertTrue(self.s.latched)

    def test_counter_waits_for_bypass_and_has_matched_duration(self):
        self.bypass()
        self.assertEqual(self.step("avoid_counter_turn", 8, -25).motor, 0)
        self.assertIsNone(self.s.counter_started_ms)
        while self.now - self.s.bypass_started_ms < self.config["avoid_bypass_ms"]:
            self.step("avoid_bypass", 8)
        self.step("avoid_counter_turn", 8, -25)
        start, arc = self.s.counter_started_ms, self.s.first_arc_ms
        while self.now - start < arc:
            result = self.step("avoid_counter_turn", 8, -25)
        self.assertEqual(result.motor, 0)
        self.assertEqual(result.reason, "avoid_counter_complete")
        self.assertTrue(self.s.armed)

    def test_invalid_or_near_sonar_stops_every_extra_phase(self):
        for prepare in (self.bypass, self.counter, self.continuing):
            for cm, valid in ((0, False), (35, True), (55, True)):
                with self.subTest(phase=prepare.__name__, cm=cm):
                    self.setUp()
                    prepare()
                    result = self.step(cm=cm, valid=valid)
                    self.assertEqual(result.motor, 0)
                    self.assertFalse(self.s.armed)

    def test_direction_and_phase_regressions_rejected(self):
        self.arm()
        with self.assertRaises(ProtocolError):
            self.step("avoid_turn", 8, -25)
        self.setUp()
        self.bypass()
        self.assertEqual(self.step("avoid_turn", 8, 25).motor, 0)
        self.assertTrue(self.s.latched)

    def test_disconnect_discards_heading_phase(self):
        self.counter()
        self.s.disconnect()
        self.s.connect()
        self.assertIsNone(self.s.bypass_started_ms)
        self.assertIsNone(self.s.counter_started_ms)
        self.assertIsNone(self.s.first_arc_ms)
        self.assertFalse(self.s.armed)

    def test_counter_repeated_commands_cannot_extend_global_deadline(self):
        self.counter()
        deadline = self.s.trial_started_ms + self.config["avoid_trial_timeout_ms"]
        while self.now < deadline:
            result = self.step("avoid_counter_turn", 8, -25)
        self.assertEqual(result.motor, 0)
        self.assertTrue(self.s.latched)

    def test_rejects_unbounded_or_mistyped_configuration(self):
        for changes in ({"avoid_restore_heading": 1}, {"avoid_depart_min_ms": 499},
                        {"avoid_depart_min_ms": 1501}, {"avoid_bypass_ms": 2001},
                        {"avoid_bypass_ms": float("nan")}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_avoidance({**self.config, **changes})


if __name__ == "__main__":
    unittest.main()
