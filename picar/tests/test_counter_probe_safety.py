"""Independent actuator gate for the short empirical counter-steering probe."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from avoid_safety import AvoidSafety, validate_avoidance
from protocol import ProtocolError


class CounterProbeSafetyTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "dogleg.json").read_text())
        self.config.update(avoid_counter_probe=True, avoid_probe_arc_ms=250,
                           avoid_cruise_motor=8, avoid_turn_motor=8,
                           avoid_trial_timeout_ms=3000)
        self.gate = AvoidSafety(self.config, "right")
        self.gate.connect()
        self.now, self.sequence = 1000, 0

    def distance(self, cm=75, valid=True):
        self.sequence += 1
        self.gate.update_distance(dict(distance_seq=self.sequence, distance_ts_ms=self.now,
                                       distance_cm=cm, distance_valid=valid), self.now)

    def step(self, reason="avoid_arm", motor=0, steering=0, dt=25, cm=75,
             valid=True, action="hold", state=None):
        self.now += dt
        self.distance(cm, valid)
        observation = self.gate.observation(self.now)
        self.gate.receive(dict(type="command", version=1, session=self.gate.session,
                               seq=self.gate.command_seq + 1, obs_seq=observation["seq"],
                               ts_ms=self.now, action=action, motor=motor, steering_deg=steering,
                               state=state or ("APPROACHING" if motor else "READY"), reason=reason),
                          self.now)
        return self.gate.tick(self.now)

    @property
    def angle(self):
        return self.gate.allowed_sign * self.config["avoid_steering_deg"]

    def arm(self):
        for _ in range(3):
            self.step()
        self.step(action="arm")
        self.assertTrue(self.gate.armed)

    def first_prepare(self):
        self.arm()
        result = self.step("avoid_turn", 8, self.angle)
        self.assertEqual((result.motor, result.steering_deg, result.reason),
                         (0, self.angle, "avoid_probe_depart_prepare"))

    def first_arc(self):
        self.first_prepare()
        result = self.step("avoid_turn", 8, self.angle, dt=150)
        self.assertEqual((result.motor, result.reason), (8, "avoid_turn"))

    def first_complete(self):
        self.first_arc()
        for _ in range(5):
            result = self.step("avoid_turn", 8, self.angle, dt=50)
        self.assertEqual((result.motor, result.reason), (0, "avoid_probe_depart_complete"))
        self.assertTrue(self.gate.armed)

    def counter_prepare(self):
        self.first_complete()
        result = self.step("avoid_counter_turn", 8, -self.angle)
        self.assertEqual((result.motor, result.steering_deg, result.reason),
                         (0, -self.angle, "avoid_probe_counter_prepare"))

    def counter_arc(self):
        self.counter_prepare()
        result = self.step("avoid_counter_turn", 8, -self.angle, dt=150)
        self.assertEqual((result.motor, result.reason), (8, "avoid_counter_turn"))

    def test_both_arcs_have_independent_steering_settle(self):
        self.first_prepare()
        self.assertEqual(self.step("avoid_turn", 8, self.angle, dt=149).motor, 0)
        self.assertIsNone(self.gate.turn_started_ms)
        self.assertEqual(self.step("avoid_turn", 8, self.angle, dt=1).motor, 8)
        for _ in range(5):
            self.step("avoid_turn", 8, self.angle, dt=50)
        self.step("avoid_counter_ready")
        self.assertEqual(self.step("avoid_counter_turn", 8, -self.angle).motor, 0)
        self.assertEqual(self.step("avoid_counter_turn", 8, -self.angle, dt=149).motor, 0)
        self.assertIsNone(self.gate.counter_started_ms)
        self.assertEqual(self.step("avoid_counter_turn", 8, -self.angle, dt=1).motor, 8)

    def test_departure_never_runs_past_cap_while_waiting_for_counter(self):
        self.first_arc()
        self.assertEqual(self.step("avoid_turn", 8, self.angle, dt=249).motor, 8)
        result = self.step("avoid_turn", 8, self.angle, dt=1)
        self.assertEqual((result.motor, result.reason), (0, "avoid_probe_depart_complete"))
        for _ in range(10):
            self.assertEqual(self.step("avoid_turn", 8, self.angle).motor, 0)
        self.assertTrue(self.gate.armed)

    def test_complete_both_directions_without_clearance_exit_or_continuation(self):
        for side in ("left", "right"):
            with self.subTest(side=side):
                self.setUp()
                self.gate = AvoidSafety(self.config, side)
                self.gate.connect()
                self.counter_arc()
                self.assertEqual(self.step("avoid_counter_turn", 8, -self.angle, dt=249).motor, 8)
                result = self.step("avoid_counter_turn", 8, -self.angle, dt=1)
                self.assertEqual((result.motor, result.reason), (0, "avoid_probe_done"))
                self.assertTrue(self.gate.latched)
                self.assertFalse(self.gate.armed)
                for _ in range(4):
                    self.assertEqual(self.step("avoid_turn", 8, self.angle).motor, 0)
                self.assertFalse(self.gate.armed)

    def test_early_counter_cannot_replace_or_pause_first_arc(self):
        for prepare in (self.arm, self.first_prepare, self.first_arc):
            with self.subTest(phase=prepare.__name__):
                self.setUp()
                prepare()
                result = self.step("avoid_counter_turn", 8, -self.angle)
                self.assertEqual(result.motor, 0)
                self.assertTrue(self.gate.latched)
                self.assertFalse(self.gate.armed)
        self.setUp()
        self.first_arc()
        result = self.step("avoid_counter_ready")
        self.assertEqual((result.motor, result.reason), (0, "avoid_phase_violation"))

    def test_no_cruise_bypass_continuation_or_unrecognized_motion(self):
        for reason in ("avoid_cruise", "avoid_bypass", "avoid_continue", "arbitrary"):
            with self.subTest(reason=reason):
                self.setUp()
                self.arm()
                result = self.step(reason, 8)
                self.assertEqual((result.motor, result.reason), (0, "avoid_phase_violation"))
                self.assertFalse(self.gate.armed)

    def test_regression_after_counter_prepare_latches(self):
        self.counter_prepare()
        result = self.step("avoid_turn", 8, self.angle)
        self.assertEqual((result.motor, result.reason), (0, "avoid_phase_regression"))
        self.assertFalse(self.gate.armed)

    def test_wrong_steering_or_nonmoving_state_cannot_drive(self):
        self.arm()
        with self.assertRaises(ProtocolError):
            self.step("avoid_turn", 8, -self.angle)
        self.assertFalse(self.gate.armed)
        self.setUp()
        self.arm()
        self.assertEqual(self.step("avoid_turn", 8, self.angle, state="READY").motor, 0)
        self.assertFalse(self.gate.armed)

    def test_strict_trigger_and_invalid_sonar_stop_every_probe_phase(self):
        phases = (self.arm, self.first_prepare, self.first_arc, self.first_complete,
                  self.counter_prepare, self.counter_arc)
        for prepare in phases:
            for cm, valid in ((55, True), (35, False), (0, False)):
                with self.subTest(phase=prepare.__name__, cm=cm, valid=valid):
                    self.setUp()
                    prepare()
                    self.now += 1
                    self.distance(cm, valid)
                    result = self.gate.tick(self.now)
                    self.assertEqual(result.motor, 0)
                    self.assertFalse(self.gate.armed)
                    if cm == 55:
                        self.assertEqual(result.reason, "avoid_second_obstacle")
                        self.assertTrue(self.gate.latched)
                    if cm == 35:
                        self.assertEqual(result.reason, "avoid_obstacle_stop")
                        self.assertTrue(self.gate.latched)
                    self.assertEqual(self.step("avoid_turn", 8, self.angle).motor, 0)

    def test_arm_requires_three_distinct_start_clearance_samples(self):
        for _ in range(4):
            self.step(cm=69, action="arm")
        self.assertFalse(self.gate.armed)
        for _ in range(2):
            self.step(action="arm")
            self.assertFalse(self.gate.armed)
        self.step(action="arm")
        self.assertTrue(self.gate.armed)

    def test_stale_distance_and_command_timeout_stop_each_arc(self):
        for prepare in (self.first_arc, self.counter_arc):
            for keep_distance_fresh in (False, True):
                with self.subTest(phase=prepare.__name__, fresh=keep_distance_fresh):
                    self.setUp()
                    prepare()
                    self.now += 301
                    if keep_distance_fresh:
                        self.distance()
                    result = self.gate.tick(self.now)
                    self.assertEqual(result.motor, 0)
                    self.assertEqual(result.reason, "command_timeout" if keep_distance_fresh else "stale_distance")
                    self.assertFalse(self.gate.armed)

    def test_waiting_for_counter_cannot_extend_global_deadline(self):
        self.first_complete()
        deadline = self.gate.trial_started_ms + self.config["avoid_trial_timeout_ms"]
        while self.now < deadline:
            result = self.step("avoid_turn", 8, self.angle, dt=min(50, deadline - self.now))
        self.assertEqual((result.motor, result.reason), (0, "avoid_trial_timeout"))
        self.assertFalse(self.gate.armed)

    def test_disconnect_and_rearm_clear_all_probe_clocks(self):
        self.counter_arc()
        self.gate.disconnect()
        self.gate.connect()
        for name in ("turn_started_ms", "counter_started_ms", "probe_depart_prepare_ms",
                     "probe_counter_prepare_ms", "trial_started_ms"):
            self.assertIsNone(getattr(self.gate, name))
        self.assertFalse(self.gate.probe_depart_complete)
        self.assertFalse(self.gate.armed)
        self.first_prepare()
        self.assertIsNone(self.gate.turn_started_ms)

    def test_gate_caps_requested_motor_independently(self):
        self.first_arc()
        self.assertEqual(self.step("avoid_turn", 12, self.angle).motor, 8)

    def test_opt_in_configuration_limits_are_strict(self):
        changes = ({"avoid_counter_probe": 1}, {"avoid_restore_heading": False},
                   {"avoid_probe_arc_ms": None}, {"avoid_probe_arc_ms": True},
                   {"avoid_probe_arc_ms": 99}, {"avoid_probe_arc_ms": 401},
                   {"avoid_probe_arc_ms": float("nan")}, {"avoid_trial_timeout_ms": 3001},
                   {"avoid_cruise_motor": 9}, {"avoid_turn_motor": 9},
                   {"avoid_start_cm": 69}, {"avoid_trigger_cm": 54})
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_avoidance({**self.config, **change})
        for arc_ms in (100, 400):
            validate_avoidance({**self.config, "avoid_probe_arc_ms": arc_ms})
        missing = dict(self.config)
        del missing["avoid_probe_arc_ms"]
        with self.assertRaises(ValueError):
            validate_avoidance(missing)
        probe_only = dict(self.config)
        del probe_only["avoid_depart_min_ms"]
        del probe_only["avoid_bypass_ms"]
        validate_avoidance(probe_only)


if __name__ == "__main__":
    unittest.main()
