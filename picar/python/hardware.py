"""Small SunFounder adapter. Importing this module never touches the hardware.

Real construction can centre servos. The daemon requires --hardware-ready first.
Installed API validation is deliberately strict; do not guess old tutorial aliases.
"""
import ast
import inspect
import math
from pathlib import Path
import re
import tempfile

from pan_lockout import initialize_without_pan


def calibrated_copy(source, destination):
    """Require saved calibration; leave the vendor's original bytes untouched."""
    source = Path(source)
    if not source.is_file():
        raise RuntimeError(f"Saved calibration missing: {source}. Run the inspector first.")
    data = source.read_bytes()
    values = {}
    for line in data.decode("utf-8").splitlines():
        match = re.match(r"^\s*([\w]+)\s*=\s*(.*?)\s*(?:#.*)?$", line)
        if match:
            values[match[1]] = match[2]
    for key in ("picarx_dir_servo", "picarx_cam_pan_servo", "picarx_cam_tilt_servo"):
        if key not in values:
            raise RuntimeError(f"Calibration key {key} absent from {source}; inspect/calibrate first.")
        value = float(values[key])
        if not math.isfinite(value) or abs(value) > 90:
            raise RuntimeError(f"Invalid saved servo calibration: {key}")
    directions = ast.literal_eval(values.get("picarx_dir_motor", "None"))
    if (not isinstance(directions, list) or len(directions) != 2
            or any(type(v) is not int or v not in (-1, 1) for v in directions)):
        raise RuntimeError("Saved picarx_dir_motor calibration must contain two directions (+1 or -1).")
    Path(destination).write_bytes(data)


class Hardware:
    def __init__(self, config, mock=False):
        self.config = config
        self.mock = mock
        self.motor = 0.0
        self.steering = 0.0
        self._car = None
        self._private_config = None
        self._disabled_pan = None
        pan_enabled = config.get("camera_pan_enabled", False)
        if type(pan_enabled) is not bool:
            raise ValueError("camera_pan_enabled must be boolean")
        if mock:
            return
        from picarx import Picarx
        required = ("forward", "stop", "set_dir_servo_angle", "set_cam_pan_angle", "set_cam_tilt_angle")
        missing = [name for name in required if not callable(getattr(Picarx, name, None))]
        if missing or "config" not in inspect.signature(Picarx).parameters:
            raise RuntimeError(f"Unsupported installed Picarx API (missing {missing} or config argument). Run inspector.")
        source = getattr(Picarx, "CONFIG", None)
        if not isinstance(source, str) or not Path(source).is_absolute():
            raise RuntimeError("Picarx.CONFIG is unavailable; inspect installed calibration API before adapting.")
        self._private_config = tempfile.TemporaryDirectory(prefix="picar-target-calibration-")
        try:
            destination = Path(self._private_config.name) / "calibration.conf"
            calibrated_copy(source, destination)
            # Retain a partially constructed instance for best-effort stop on errors.
            self._car = Picarx.__new__(Picarx)
            if pan_enabled:
                Picarx.__init__(self._car, config=str(destination))
            else:
                initialize_without_pan(self._car, Picarx, str(destination), self._register_disabled_pan)
            self._car.stop()
            if "times" not in inspect.signature(self._car.ultrasonic.read).parameters:
                raise RuntimeError("Unsupported ultrasonic.read API: requires explicit times=1; inspect installed source.")
            if pan_enabled:
                self._car.set_cam_pan_angle(config["camera_pan_deg"])
            self._car.set_cam_tilt_angle(config["camera_tilt_deg"])
        except BaseException:
            self.close()
            raise

    def _register_disabled_pan(self, pan):
        self._disabled_pan = pan

    def apply(self, steering_deg, motor):
        if not math.isfinite(motor) or not 0 <= motor <= self.config["motor_limit"]:
            self._stop()
            raise ValueError("Invalid motor command")
        if self.config["mode"] != "drive" and motor != 0:
            self._stop()
            raise ValueError("Drive motor requested outside drive mode")
        if steering_deg is not None and (not math.isfinite(steering_deg)
                or abs(steering_deg) > self.config["steering_limit_deg"]):
            self._stop()
            raise ValueError("Invalid steering command")
        # Stop before changing steering when a zero command arrives.
        if motor == 0:
            self._stop()
        if steering_deg is not None and self.config["mode"] != "observe":
            if not self.mock:
                self._car.set_dir_servo_angle(steering_deg)
            self.steering = steering_deg
        if motor > 0:
            if not self.mock:
                self._car.forward(motor)
            self.motor = motor

    def _stop(self):
        self.motor = 0.0
        if not self.mock and self._car is not None:
            self._car.stop()

    def read_distance_cm(self):
        if self.mock:
            return 100.0
        # No smoothing/retries: every raw close reading must reach the safety gate.
        return self._car.ultrasonic.read(times=1)

    def close(self):
        try:
            self._stop()
        except Exception:
            # Constructor may fail before it has all the pins needed by stop().
            for pin in getattr(self._car, "motor_speed_pins", ()):
                try:
                    pin.pulse_width_percent(0)
                except Exception:
                    pass
        finally:
            try:
                if self._disabled_pan is not None:
                    self._disabled_pan.disable()
            finally:
                if self._private_config is not None:
                    self._private_config.cleanup()
                    self._private_config = None
