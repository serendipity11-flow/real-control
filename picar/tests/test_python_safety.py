import json
from pathlib import Path
import sys
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "python"))

from hardware import Hardware
from protocol import Framer, ProtocolError, decode_line, finite_number
from safety import Safety


def config(mode="drive"):
    result = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
    result["mode"] = mode
    return result


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.safety = Safety(self.cfg)
        self.safety.connect()
        self.now = 1000.0
        self.vision_seq = 0
        self.distance_seq = 0

    def vision(self, **changes):
        self.vision_seq += 1
        sample = dict(vision_seq=self.vision_seq, vision_ts_ms=self.now,
                      width=640, height=480, target_valid=True, target_x=320.0, area=20000.0)
        sample.update(changes)
        self.safety.update_vision(sample, self.now)
        return sample

    def distance(self, **changes):
        self.distance_seq += 1
        sample = dict(distance_seq=self.distance_seq, distance_ts_ms=self.now,
                      distance_valid=True, distance_cm=100.0)
        sample.update(changes)
        self.safety.update_distance(sample, self.now)

    def ready(self):
        for _ in range(self.cfg["required_detections"]):
            self.now += 10
            self.vision()
        self.distance()

    def command(self, action="hold", motor=0.0, steering=0.0, **changes):
        observation = self.safety.observation(self.now)
        message = dict(type="command", version=1, session=self.safety.session,
                       seq=self.safety.command_seq + 1, ts_ms=self.now, obs_seq=observation["seq"],
                       action=action, steering_deg=steering, motor=motor,
                       state="DISARMED", reason="test")
        message.update(changes)
        self.safety.receive(message, self.now)
        return message

    def moving(self):
        self.ready()
        self.command("arm")
        self.command(motor=12, steering=4)
        self.assertEqual(self.safety.tick(self.now).motor, 12)

    def test_requires_explicit_arm(self):
        self.ready()
        self.command(motor=12)
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.command("arm")
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.command(motor=12)
        self.assertEqual(self.safety.tick(self.now).motor, 12)

    def test_distinct_camera_frames_required(self):
        self.distance()
        sample = self.vision()
        for _ in range(10):
            self.safety.update_vision(sample, self.now)
            self.command("arm")
        self.assertFalse(self.safety.armed)
        self.assertEqual(self.safety.detections, 1)

    def test_invalid_detection_breaks_consecutive_debounce(self):
        self.ready()
        self.vision(target_valid=False)
        self.vision()
        self.command("arm")
        self.assertFalse(self.safety.armed)
        self.assertEqual(self.safety.detections, 1)

    def test_watchdog_stops_fake_hardware_and_never_auto_rearms(self):
        self.moving()
        hardware = Hardware(self.cfg, mock=True)
        applied = self.safety.tick(self.now)
        hardware.apply(applied.steering_deg, applied.motor)
        self.assertEqual(hardware.motor, 12)
        self.now += self.cfg["command_timeout_ms"] + 1
        self.vision()
        self.distance()
        applied = self.safety.tick(self.now)
        hardware.apply(applied.steering_deg, applied.motor)
        self.assertEqual(hardware.motor, 0)
        self.assertEqual(applied.reason, "command_timeout")
        self.command(motor=12)
        self.assertFalse(self.safety.armed)
        self.assertEqual(self.safety.tick(self.now).motor, 0)

    def test_camera_stall_stops_with_live_commands(self):
        self.moving()
        self.now += self.cfg["vision_timeout_ms"] + 1
        self.distance()
        self.command(motor=12)
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.assertFalse(self.safety.armed)

    def test_distance_stall_stops_with_live_commands(self):
        self.moving()
        self.now += self.cfg["distance_timeout_ms"] + 1
        self.vision()
        self.command(motor=12)
        self.assertEqual(self.safety.tick(self.now).reason, "stale_distance")

    def test_invalid_distance_stops_immediately(self):
        self.moving()
        for value in (-1, 0, float("nan"), float("inf"), 10000, True):
            with self.subTest(value=value):
                self.distance(distance_cm=value)
                self.assertEqual(self.safety.tick(self.now).motor, 0)
                self.assertFalse(self.safety.armed)

    def test_raw_close_latches_while_disarmed(self):
        self.ready()
        self.distance(distance_cm=20)
        self.distance(distance_cm=100)
        self.command(motor=12)
        self.assertTrue(self.safety.latched)
        self.assertEqual(self.safety.tick(self.now).state, "STOPPED")
        self.command("arm")
        self.assertFalse(self.safety.latched)
        self.command(motor=12)
        self.assertEqual(self.safety.tick(self.now).motor, 12)

    def test_cannot_arm_near_obstacle(self):
        self.ready()
        self.distance(distance_cm=30)
        self.command("arm")
        self.assertFalse(self.safety.armed)
        self.assertTrue(self.safety.latched)

    def test_stale_raw_close_still_latches(self):
        self.moving()
        self.distance(distance_cm=20, distance_ts_ms=self.now - 10000)
        self.assertTrue(self.safety.latched)
        self.assertEqual(self.safety.tick(self.now).motor, 0)

    def test_flagged_invalid_raw_close_still_latches(self):
        self.moving()
        self.distance(distance_cm=20, distance_valid=False)
        self.assertTrue(self.safety.latched)

    def test_slowdown_is_independent_of_controller(self):
        self.moving()
        self.distance(distance_cm=45)
        self.command(motor=20)
        self.assertEqual(self.safety.tick(self.now).motor, 6)

    def test_disconnect_stops_and_reconnect_cannot_replay(self):
        self.moving()
        old = self.command(motor=12)
        self.safety.disconnect()
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.safety.connect()
        self.ready()
        with self.assertRaises(ProtocolError):
            self.safety.receive(old, self.now)
        self.assertFalse(self.safety.armed)

    def test_disarm_stops_nonzero_request(self):
        self.moving()
        self.command("disarm", motor=12)
        self.assertEqual(self.safety.tick(self.now).motor, 0)

    def test_observe_never_steers(self):
        self.safety = Safety(config("observe"))
        self.safety.connect()
        self.ready()
        self.command()
        result = self.safety.tick(self.now)
        self.assertIsNone(result.steering_deg)
        self.assertEqual(result.motor, 0)
        with self.assertRaises(ProtocolError):
            self.command(steering=1)

    def test_steering_mode_moves_only_servo(self):
        self.safety = Safety(config("steering"))
        self.safety.connect()
        self.ready()
        self.distance(distance_valid=False, distance_cm=0)
        self.command(steering=-8)
        result = self.safety.tick(self.now)
        self.assertEqual(result.steering_deg, -8)
        self.assertEqual(result.motor, 0)
        with self.assertRaises(ProtocolError):
            self.command(motor=1)

    def test_target_loss_and_excessive_error_stop(self):
        for change in ({"target_valid": False}, {"target_x": 639}, {"area": 5}):
            with self.subTest(change=change):
                self.ready()
                self.command("arm")
                self.command(motor=12)
                self.vision(**change)
                self.assertEqual(self.safety.tick(self.now).motor, 0)
                self.assertFalse(self.safety.armed)

    def test_future_sensor_time_and_sequence_regression_stop(self):
        self.moving()
        self.vision(vision_ts_ms=self.now + 6)
        self.assertEqual(self.safety.tick(self.now).motor, 0)
        self.assertEqual(self.safety.detections, 0)

    def test_command_envelope_rejections_stop(self):
        changes = [{"ts_ms": self.now + 10000}, {"ts_ms": 0}, {"motor": -1},
                   {"motor": 100}, {"motor": float("nan")}, {"steering_deg": 30},
                   {"steering_deg": True}, {"seq": True}, {"seq": 0}, {"obs_seq": 5000},
                   {"session": "wrong"}, {"version": True}, {"extra": 1}, {"motor": 10**1000}]
        for change in changes:
            with self.subTest(change=list(change)):
                self.ready()
                self.command("arm")
                self.command(motor=12)
                with self.assertRaises(ProtocolError):
                    self.command(**change)
                self.assertEqual(self.safety.tick(self.now).motor, 0)

    def test_command_sequence_replay_rejected(self):
        self.moving()
        command = self.command(motor=12)
        with self.assertRaises(ProtocolError):
            self.safety.receive(command, self.now)
        self.assertEqual(self.safety.tick(self.now).motor, 0)

    def test_observation_reference_used_once(self):
        self.ready()
        command = self.command()
        command["seq"] += 1
        with self.assertRaises(ProtocolError):
            self.safety.receive(command, self.now)

    def test_expired_reference_rejected(self):
        self.ready()
        observation = self.safety.observation(self.now)
        self.now += self.cfg["observation_timeout_ms"] + 1
        with self.assertRaises(ProtocolError):
            self.command(obs_seq=observation["seq"])

    def test_arm_must_be_zero(self):
        self.ready()
        with self.assertRaises(ProtocolError):
            self.command("arm", motor=1)

    def test_arm_queued_before_fault_cannot_rearm_after_recovery(self):
        self.ready()
        old_observation = self.safety.observation(self.now)
        self.safety.stop("test_fault")
        self.command("arm", obs_seq=old_observation["seq"])
        self.assertFalse(self.safety.armed)
        self.assertEqual(self.safety.reason, "arm_before_stop")
        self.command("arm")
        self.assertTrue(self.safety.armed)


class FramingTests(unittest.TestCase):
    def test_partial_and_multiple_frames(self):
        framer = Framer()
        self.assertEqual(framer.feed(b'{"a":'), [])
        self.assertEqual(framer.feed(b'1}\n{"b":2}\n'), [{"a": 1}, {"b": 2}])
        self.assertEqual(len(framer.buffer), 0)

    def test_strict_json(self):
        for data in (b'{"a":1,"a":2}', b'{"a":NaN}', b'{"a":Infinity}',
                     b'[]', b'null', b'\xff', b'{bad}', b''):
            with self.subTest(data=data), self.assertRaises(ProtocolError):
                decode_line(data)

    def test_bounded_partial_frame(self):
        framer = Framer()
        framer.feed(b" " * 4095)
        with self.assertRaises(ProtocolError):
            framer.feed(b" ")
        with self.assertRaises(ProtocolError):
            Framer().feed(b" " * 4096 + b"\n")

    def test_huge_integer_is_not_finite(self):
        self.assertFalse(finite_number(10**1000))
        self.assertFalse(finite_number(True))
        self.assertFalse(finite_number(float("nan")))


if __name__ == "__main__":
    unittest.main()
