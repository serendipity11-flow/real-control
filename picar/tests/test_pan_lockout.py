"""Exercise the broken-pan lockout without importing or driving real hardware."""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from configuration import load_config
from hardware import Hardware


CALIBRATION = (b"# preserved saved calibration\npicarx_dir_servo = -3.5\n"
               b"picarx_cam_pan_servo = 1\npicarx_cam_tilt_servo = -4\n"
               b"picarx_dir_motor = [1, -1]\nunrelated = keep me\n")

# A real source file lets inspect.getsource validate the same constructor shape
# as the vendor library. Every apparent hardware operation only appends an event.
VENDOR_SOURCE = '''\
from pathlib import Path
from types import SimpleNamespace

events = []
fail_servo_pin = None
fail_disable_once = False

def reset_mcu():
    events.append(("reset_mcu",))

utils = SimpleNamespace(reset_mcu=reset_mcu)

def pin_name(pin):
    return "P" + str(pin) if isinstance(pin, int) else pin

class PWM:
    def __init__(self, pin):
        self.pin = pin_name(pin)
        events.append(("PWM", self.pin))

    def pulse_width(self, value):
        global fail_disable_once
        events.append(("pulse_width", self.pin, value))
        if self.pin == "P0" and value == 0 and fail_disable_once:
            fail_disable_once = False
            raise RuntimeError("injected pan disable failure")

    def pulse_width_percent(self, value):
        events.append(("pulse_width_percent", self.pin, value))

class Servo:
    def __init__(self, pin):
        self.pin = pin_name(pin)
        events.append(("Servo", self.pin))
        if self.pin == fail_servo_pin:
            raise RuntimeError("injected servo failure")
        self.pwm = PWM(pin)
        self.angle(0)

    def angle(self, value):
        events.append(("angle", self.pin, value))
        self.pwm.pulse_width(1500 + value * 10)

class Sonar:
    def read(self, times=10):
        events.append(("distance", times))
        return 123.0

class Picarx:
    CONFIG = ""

    def __init__(self, servo_pins=['P0', 'P1', 'P2'], config=None):
        utils.reset_mcu()
        events.append(("config", config))
        self.cam_pan = Servo(servo_pins[0])
        self.cam_tilt = Servo(servo_pins[1])
        self.dir_servo_pin = Servo(servo_pins[2])
        values = {}
        for line in Path(config).read_text().splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
        self.cam_pan_cali_val = float(values["picarx_cam_pan_servo"])
        self.cam_tilt_cali_val = float(values["picarx_cam_tilt_servo"])
        self.dir_cali_val = float(values["picarx_dir_servo"])
        self.cam_pan.angle(self.cam_pan_cali_val)
        self.cam_tilt.angle(self.cam_tilt_cali_val)
        self.dir_servo_pin.angle(self.dir_cali_val)
        self.motor_speed_pins = [PWM('P13'), PWM('P12')]
        self.ultrasonic = Sonar()

    def set_cam_pan_angle(self, value):
        events.append(("set_pan", value))
        self.cam_pan.angle(self.cam_pan_cali_val - value)

    def set_cam_tilt_angle(self, value):
        events.append(("set_tilt", value))
        self.cam_tilt.angle(self.cam_tilt_cali_val - value)

    def set_dir_servo_angle(self, value):
        events.append(("set_steering", value))
        self.dir_servo_pin.angle(self.dir_cali_val + value)

    def forward(self, value):
        events.append(("forward", value))

    def stop(self):
        pins = self.motor_speed_pins
        events.append(("stop",))
        for pin in pins:
            pin.pulse_width_percent(0)

    def reset(self):
        self.stop()
        self.set_cam_pan_angle(0)
        self.set_cam_tilt_angle(0)
        self.set_dir_servo_angle(0)
'''


class PanLockoutTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="pan-lockout-test-")
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name)
        self.calibration = self.path / "calibration.conf"
        self.calibration.write_bytes(CALIBRATION)
        self.config = json.loads((ROOT / "config.json").read_text())
        self.config.update(camera_pan_enabled=False, camera_pan_deg=17,
                           camera_tilt_deg=9, mode="drive")
        self.vendor = self.install_vendor()

    def install_vendor(self, source=VENDOR_SOURCE):
        source_path = self.path / "fake_picarx.py"
        source_path.write_text(source, encoding="utf-8")
        vendor = types.ModuleType("picarx")
        vendor.__file__ = str(source_path)
        exec(compile(source, str(source_path), "exec"), vendor.__dict__)
        vendor.Picarx.CONFIG = str(self.calibration)
        module_patch = patch.dict(sys.modules, {"picarx": vendor})
        module_patch.start()
        self.addCleanup(module_patch.stop)
        return vendor

    def hardware(self, **changes):
        hardware = Hardware({**self.config, **changes})
        self.addCleanup(hardware.close)
        return hardware

    def pan_writes(self):
        return [event for event in self.vendor.events
                if event[0] in ("pulse_width", "pulse_width_percent") and event[1] == "P0"]

    def assert_pan_disabled(self):
        self.assertNotIn(("Servo", "P0"), self.vendor.events)
        self.assertTrue(self.pan_writes(), "pan PWM must explicitly be cleared")
        self.assertTrue(all(event[2] == 0 for event in self.pan_writes()), self.pan_writes())

    def test_startup_clears_pan_without_constructing_or_centering_its_servo(self):
        hardware = self.hardware()
        self.assert_pan_disabled()
        self.assertEqual(self.vendor.events[0], ("reset_mcu",))
        self.assertNotIn(("set_pan", 17), self.vendor.events)
        self.assertIn(("Servo", "P1"), self.vendor.events)
        self.assertIn(("Servo", "P2"), self.vendor.events)
        self.assertIn(("angle", "P1", -4.0), self.vendor.events)
        self.assertIn(("angle", "P2", -3.5), self.vendor.events)
        self.assertIn(("set_tilt", 9), self.vendor.events)
        self.assertEqual(self.calibration.read_bytes(), CALIBRATION)
        copied_path = next(event[1] for event in self.vendor.events if event[0] == "config")
        self.assertNotEqual(Path(copied_path), self.calibration)
        self.assertEqual(Path(copied_path).read_bytes(), CALIBRATION)
        hardware.close()
        self.assertFalse(Path(copied_path).exists())

    def test_pan_commands_reset_and_repeated_close_cannot_reenable_pan(self):
        hardware = self.hardware()
        hardware._car.set_cam_pan_angle(35)
        hardware._car.cam_pan.angle(-90)
        hardware._car.reset()
        previous_writes = len(self.pan_writes())
        hardware.close()
        hardware.close()
        self.assertGreater(len(self.pan_writes()), previous_writes)
        self.assert_pan_disabled()

    def test_other_controls_and_distance_continue_to_work(self):
        hardware = self.hardware()
        hardware.apply(10, 12)
        self.assertIn(("set_steering", 10), self.vendor.events)
        self.assertIn(("forward", 12), self.vendor.events)
        self.assertEqual(hardware.read_distance_cm(), 123.0)
        self.assertIn(("distance", 1), self.vendor.events)
        self.assert_pan_disabled()

    def test_vendor_class_methods_and_global_factories_are_unchanged(self):
        original_init = self.vendor.Picarx.__init__
        original_servo = self.vendor.Servo
        original_pwm = self.vendor.PWM
        hardware = self.hardware()
        self.assertIs(type(hardware._car), self.vendor.Picarx)
        self.assertIs(self.vendor.Picarx.__init__, original_init)
        self.assertIs(original_init.__globals__["Servo"], original_servo)
        self.assertIs(original_init.__globals__["PWM"], original_pwm)
        self.assertIs(self.vendor.Servo, original_servo)
        self.assertIs(self.vendor.PWM, original_pwm)

    def test_explicit_true_retains_vendor_pan_initialization_and_requested_angle(self):
        self.hardware(camera_pan_enabled=True)
        self.assertIn(("Servo", "P0"), self.vendor.events)
        self.assertIn(("set_pan", 17), self.vendor.events)
        self.assertTrue(any(event[2] != 0 for event in self.pan_writes()))

    def test_omitted_setting_disables_pan_for_direct_adapter_callers(self):
        self.config.pop("camera_pan_enabled")
        self.hardware()
        self.assert_pan_disabled()

    def test_malformed_setting_rejected_before_vendor_import(self):
        for value in (0, 1, "false", "true", None, [], {}):
            with self.subTest(value=value), patch.dict(sys.modules, {"picarx": None}):
                with self.assertRaisesRegex(ValueError, "camera_pan_enabled"):
                    Hardware({**self.config, "camera_pan_enabled": value})
        self.assertEqual(self.vendor.events, [])

    def test_partial_constructor_failure_reclears_pan_and_removes_private_calibration(self):
        self.vendor.fail_servo_pin = "P1"
        with self.assertRaisesRegex(RuntimeError, "injected servo failure"):
            self.hardware()
        self.assert_pan_disabled()
        self.assertGreaterEqual(len(self.pan_writes()), 2)
        copied_path = next(event[1] for event in self.vendor.events if event[0] == "config")
        self.assertFalse(Path(copied_path).exists())
        self.assertEqual(self.calibration.read_bytes(), CALIBRATION)

    def test_first_disable_failure_still_registers_pan_for_cleanup(self):
        self.vendor.fail_disable_once = True
        with self.assertRaisesRegex(RuntimeError, "injected pan disable failure"):
            self.hardware()
        self.assert_pan_disabled()
        self.assertGreaterEqual(len(self.pan_writes()), 2)

    def test_changed_servo_layout_is_rejected_before_any_hardware_operation(self):
        source = VENDOR_SOURCE.replace("self.cam_pan = Servo(servo_pins[0])",
                                       "self.cam_pan = Servo(servo_pins[1])")
        self.vendor = self.install_vendor(source)
        with self.assertRaises(RuntimeError):
            self.hardware()
        self.assertEqual(self.vendor.events, [])

    def test_missing_source_is_rejected_before_any_hardware_operation(self):
        Path(self.vendor.__file__).unlink()
        with self.assertRaises(RuntimeError):
            self.hardware()
        self.assertEqual(self.vendor.events, [])

    def test_noncallable_vendor_factory_rejected_before_hardware_operation(self):
        for name in ("Servo", "PWM"):
            with self.subTest(name=name), patch.object(self.vendor, name, None):
                with self.assertRaises(RuntimeError):
                    self.hardware()
                self.assertEqual(self.vendor.events, [])

    def test_local_servo_rebinding_is_rejected_before_hardware_operation(self):
        source = VENDOR_SOURCE.replace("        utils.reset_mcu()",
                                       "        Servo = globals()['Servo']\n        utils.reset_mcu()")
        self.vendor = self.install_vendor(source)
        with self.assertRaises(RuntimeError):
            self.hardware()
        self.assertEqual(self.vendor.events, [])

    def test_captured_local_factory_is_rejected_before_hardware_operation(self):
        source = VENDOR_SOURCE.replace("        utils.reset_mcu()",
                                       "        Servo = globals()['Servo']\n"
                                       "        def captured_factory():\n"
                                       "            return Servo\n"
                                       "        utils.reset_mcu()")
        self.vendor = self.install_vendor(source)
        self.assertIn("Servo", self.vendor.Picarx.__init__.__code__.co_cellvars)
        with self.assertRaises(RuntimeError):
            self.hardware()
        self.assertEqual(self.vendor.events, [])

    def test_direct_pan_pwm_request_is_rejected_without_forwarding_it(self):
        source = VENDOR_SOURCE.replace("        self.cam_tilt = Servo(servo_pins[1])",
                                       "        PWM('P0').pulse_width(1500)\n"
                                       "        self.cam_tilt = Servo(servo_pins[1])")
        self.vendor = self.install_vendor(source)
        with self.assertRaises(RuntimeError):
            self.hardware()
        self.assertFalse(any(event[2] != 0 for event in self.pan_writes()))
        self.assertNotIn(("Servo", "P0"), self.vendor.events)


class PanConfigurationTests(unittest.TestCase):
    def test_all_robot_configurations_disable_pan(self):
        for filename in ("config.json", "avoidance.json", "dogleg.json", "counter-probe.json"):
            with self.subTest(filename=filename):
                self.assertIs(load_config(ROOT / filename)["camera_pan_enabled"], False)

    def test_boolean_only_and_missing_setting_defaults_to_disabled(self):
        config = json.loads((ROOT / "config.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            config.pop("camera_pan_enabled", None)
            path.write_text(json.dumps(config), encoding="utf-8")
            self.assertIs(load_config(path)["camera_pan_enabled"], False)
            for value in (False, True):
                config["camera_pan_enabled"] = value
                path.write_text(json.dumps(config), encoding="utf-8")
                self.assertIs(load_config(path)["camera_pan_enabled"], value)
            for value in (0, 1, "false", "true", None, [], {}):
                with self.subTest(value=value):
                    config["camera_pan_enabled"] = value
                    path.write_text(json.dumps(config), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "camera_pan_enabled"):
                        load_config(path)


if __name__ == "__main__":
    unittest.main()
