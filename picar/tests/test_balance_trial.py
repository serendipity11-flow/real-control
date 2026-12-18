"""Hardware-free checks for the temporary straight-drive wheel comparison."""
import builtins
import hashlib
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tools"))
import balance_trial_daemon as trial


class FakeCar:
    def __init__(self, trim=None):
        self.cali_speed_value = [0, 0] if trim is None else trim
        self.forward_calls = []
        self.stop_calls = []
        self.steering_calls = []
        self.forward_error = None

    def forward(self, speed):
        self.forward_calls.append((speed, list(self.cali_speed_value)))
        if self.forward_error:
            raise self.forward_error

    def stop(self):
        self.stop_calls.append(self.cali_speed_value)

    def set_dir_servo_angle(self, angle):
        self.steering_calls.append(angle)


class BalanceTrialTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "avoidance.json").read_text())
        self.config.update(camera_pan_enabled=False, avoid_restore_heading=False,
                           avoid_counter_probe=False, avoid_trial_timeout_ms=2000.0,
                           avoid_cruise_motor=8.0, avoid_turn_motor=8.0,
                           avoid_motor_limit=8.0, motor_limit=8.0, motor_forward=8.0)
        self.car = FakeCar()
        self.vendor = types.ModuleType("picarx")
        self.vendor.Picarx = FakeCar

    def fake_base_init(self, hardware, config, mock=False):
        hardware.config, hardware.mock = config, mock
        hardware.motor = hardware.steering = 0.0
        hardware._car = None if mock else self.car
        hardware._private_config = hardware._disabled_pan = None

    def construct(self):
        def fake_init(hardware, config, mock=False):
            self.fake_base_init(hardware, config, mock)

        with patch.dict(sys.modules, picarx=self.vendor), \
                patch.object(trial, "verify_vendor") as verifier, \
                patch.object(trial.BaseHardware, "__init__", fake_init):
            hardware = trial.BalanceTrialHardware(self.config)
        verifier.assert_called_once_with(FakeCar)
        return hardware

    def test_mock_never_imports_vendor_or_runs_verifier(self):
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name == "picarx" or name.startswith("robot_hat"):
                raise AssertionError("mock attempted a hardware import")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", guarded_import), \
                patch.object(trial, "verify_vendor", side_effect=AssertionError("mock verified vendor")):
            hardware = trial.BalanceTrialHardware(self.config, mock=True)
            hardware.apply(0, 8)
            self.assertEqual(hardware.motor, 8)
            hardware.apply(0, 0)
            hardware.close()
            self.assertEqual(hardware.motor, 0)

    def test_trim_exists_only_during_forward_and_original_identity_survives(self):
        original = self.car.cali_speed_value
        hardware = self.construct()
        self.assertIs(self.car.cali_speed_value, original)
        hardware.apply(0, 8)
        self.assertEqual(self.car.forward_calls, [(8, [1, 0])])
        self.assertIs(self.car.cali_speed_value, original)
        self.assertEqual(original, [0, 0])
        hardware.apply(None, 8)
        self.assertEqual(self.car.forward_calls[-1], (8, [1, 0]))
        self.assertIs(self.car.cali_speed_value, original)
        hardware.close()

    def test_explicit_two_point_trim_is_scoped_and_preserves_original_identity(self):
        self.config["trial_left_pwm_reduction"] = 2
        original = self.car.cali_speed_value
        hardware = self.construct()
        self.assertIs(self.car.cali_speed_value, original)
        hardware.apply(0, 8)
        hardware.apply(None, 8)
        self.assertEqual(self.car.forward_calls, [(8, [2, 0]), (8, [2, 0])])
        self.assertIs(self.car.cali_speed_value, original)
        self.assertEqual(original, [0, 0])
        hardware.close()

    def test_two_point_trim_zero_close_and_forward_error_all_stop_untrimmed(self):
        for fail_forward in (False, True):
            with self.subTest(fail_forward=fail_forward):
                self.car = FakeCar()
                self.config["trial_left_pwm_reduction"] = 2
                hardware = self.construct()
                original = self.car.cali_speed_value
                if fail_forward:
                    self.car.forward_error = RuntimeError("second wheel write failed")
                    with self.assertRaisesRegex(RuntimeError, "second wheel write failed"):
                        hardware.apply(0, 8)
                else:
                    hardware.apply(0, 8)
                    hardware.apply(0, 0)
                self.assertEqual(self.car.forward_calls, [(8, [2, 0])])
                self.assertIs(self.car.cali_speed_value, original)
                self.assertTrue(self.car.stop_calls)
                self.assertTrue(all(trim is original for trim in self.car.stop_calls))
                self.assertEqual(hardware.motor, 0)
                hardware.close()
                self.assertTrue(all(trim is original for trim in self.car.stop_calls))
                self.assertEqual(original, [0, 0])

    def test_invalid_reduction_rejected_before_vendor_verification_or_hardware(self):
        for reduction in (True, False, 1.0, 2.0, "1", "2", 0, -1, 3, None):
            with self.subTest(reduction=reduction):
                config = dict(self.config, trial_left_pwm_reduction=reduction)
                with patch.dict(sys.modules, picarx=self.vendor), \
                        patch.object(trial, "verify_vendor") as verifier, \
                        patch.object(trial.BaseHardware, "__init__") as base_init:
                    with self.assertRaises(ValueError):
                        trial.BalanceTrialHardware(config)
                verifier.assert_not_called()
                base_init.assert_not_called()

    def test_zero_and_close_stop_with_unmodified_trim(self):
        hardware = self.construct()
        original = self.car.cali_speed_value
        hardware.apply(0, 8)
        hardware.apply(0, 0)
        hardware.close()
        self.assertGreaterEqual(len(self.car.stop_calls), 2)
        self.assertTrue(all(trim is original for trim in self.car.stop_calls))
        self.assertEqual(original, [0, 0])
        self.assertEqual(hardware.motor, 0)

    def test_partial_forward_failure_restores_trim_and_stops_before_reraising(self):
        hardware = self.construct()
        original = self.car.cali_speed_value
        self.car.forward_error = RuntimeError("second wheel write failed")
        with self.assertRaisesRegex(RuntimeError, "second wheel write failed"):
            hardware.apply(0, 8)
        self.assertIs(self.car.cali_speed_value, original)
        self.assertTrue(self.car.stop_calls)
        self.assertIs(self.car.stop_calls[-1], original)
        self.assertEqual(hardware.motor, 0)
        hardware.close()

    def test_nonstraight_or_unbounded_commands_stop_without_forwarding(self):
        for steering, motor in ((1, 8), (-1, 8), (0, 9), (0, 7),
                                (0, -1), (0, float("nan")),
                                (float("nan"), 8), (0, True)):
            with self.subTest(steering=steering, motor=motor):
                self.car = FakeCar()
                hardware = self.construct()
                hardware.apply(0, 8)
                calls_before = len(self.car.forward_calls)
                with self.assertRaises(ValueError):
                    hardware.apply(steering, motor)
                self.assertEqual(len(self.car.forward_calls), calls_before)
                self.assertTrue(self.car.stop_calls)
                self.assertEqual(hardware.motor, 0)
                self.assertEqual(self.car.cali_speed_value, [0, 0])
                hardware.close()

    def test_nonzero_or_malformed_existing_trim_closes_constructor(self):
        for trim in ([1, 0], [0, 1], [0.0, 0], [False, 0], (0, 0), [0], [0, 0, 0]):
            with self.subTest(trim=trim):
                self.car = FakeCar(trim)
                with self.assertRaises((ValueError, RuntimeError)):
                    self.construct()
                self.assertTrue(self.car.stop_calls)
                self.assertIs(self.car.cali_speed_value, trim)
                self.assertEqual(self.car.forward_calls, [])

    def test_unsafe_configuration_rejected_before_base_initialization(self):
        for updates in ({"camera_pan_enabled": True}, {"avoid_counter_probe": True},
                        {"avoid_restore_heading": True}, {"avoid_trial_timeout_ms": 3000},
                        {"avoid_cruise_motor": 9}, {"avoid_motor_limit": 9},
                        {"mode": "observe"}):
            with self.subTest(updates=updates):
                config = dict(self.config, **updates)
                with patch.object(trial.BaseHardware, "__init__") as base_init:
                    with self.assertRaises((ValueError, RuntimeError)):
                        trial.BalanceTrialHardware(config, mock=True)
                base_init.assert_not_called()

    def test_vendor_verification_failure_prevents_hardware_initialization(self):
        with patch.dict(sys.modules, picarx=self.vendor), \
                patch.object(trial, "verify_vendor", side_effect=RuntimeError("vendor changed")), \
                patch.object(trial.BaseHardware, "__init__") as base_init:
            with self.assertRaisesRegex(RuntimeError, "vendor changed"):
                trial.BalanceTrialHardware(self.config)
        base_init.assert_not_called()

    def test_vendor_source_must_match_reviewed_digest(self):
        source = b"reviewed vendor implementation"
        digest = hashlib.sha256(source).hexdigest()
        with patch.object(trial.inspect, "getfile", return_value="vendor.py"), \
                patch.object(trial, "SOURCE_SHA256", digest), \
                patch.object(Path, "read_bytes", return_value=source):
            trial.verify_vendor(FakeCar)
        with patch.object(trial.inspect, "getfile", return_value="vendor.py"), \
                patch.object(trial, "SOURCE_SHA256", digest), \
                patch.object(Path, "read_bytes", return_value=source + b" modified"):
            with self.assertRaises(RuntimeError):
                trial.verify_vendor(FakeCar)

    def test_trim_changed_between_commands_stops_without_new_drive(self):
        hardware = self.construct()
        hardware.apply(0, 8)
        self.car.cali_speed_value = [1, 0]
        with self.assertRaises(RuntimeError):
            hardware.apply(0, 8)
        self.assertEqual(self.car.forward_calls, [(8, [1, 0])])
        self.assertTrue(self.car.stop_calls)
        self.assertEqual(hardware.motor, 0)
        hardware.close()

    def test_temporary_comparison_does_not_write_calibration_files(self):
        with patch("builtins.open", side_effect=AssertionError("unexpected file I/O")), \
                patch.object(Path, "write_text", side_effect=AssertionError("file write")), \
                patch.object(Path, "write_bytes", side_effect=AssertionError("file write")):
            hardware = self.construct()
            hardware.apply(0, 8)
            hardware.apply(0, 0)
            hardware.close()


if __name__ == "__main__":
    unittest.main()
