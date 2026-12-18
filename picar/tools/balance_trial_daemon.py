#!/usr/bin/env python3
"""Single diagnostic trial: reduce only left rear PWM by one or two points.

Uses the existing independent daemon/interlock, with no persistent calibration
change. This empirical comparison does not establish the cause of a drift.
"""
import hashlib
import inspect
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from hardware import Hardware as BaseHardware
from straight_probe import validate_trial


SOURCE_SHA256 = "7a48b897cafe48b639cf532db72d97e6957003734bb7365b0e162df686e98d8f"


def verify_vendor(picar_class):
    source = Path(inspect.getfile(picar_class))
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("Motor trial requires the inspected PiCar-X source; inspect changes before using trim")


def untrimmed(value):
    return type(value) is list and len(value) == 2 and all(type(x) is int and x == 0 for x in value)


class BalanceTrialHardware(BaseHardware):
    def __init__(self, config, mock=False):
        validate_trial(config)
        self.left_pwm_reduction = config.get("trial_left_pwm_reduction", 1)
        if type(self.left_pwm_reduction) is not int or self.left_pwm_reduction not in (1, 2):
            raise ValueError("Trial left PWM reduction must be integer 1 or 2")
        if not mock:
            from picarx import Picarx
            verify_vendor(Picarx)
        super().__init__(config, mock=mock)
        if not mock and not untrimmed(getattr(self._car, "cali_speed_value", None)):
            self.close()
            raise RuntimeError("Motor trial requires original per-wheel trim [0, 0]")

    def apply(self, steering_deg, motor):
        # Restrict this adapter to exactly the tested straight command and stop.
        if steering_deg not in (None, 0) or motor not in (0, 8):
            self._stop()
            raise ValueError("Balance trial permits only straight motor 8 or stop")
        if self.mock or motor == 0:
            return super().apply(steering_deg, motor)
        original = self._car.cali_speed_value
        if not untrimmed(original):
            self._stop()
            raise RuntimeError("Unexpected per-wheel trim during trial")
        try:
            # Inspected vendor mapping: motor8 ->54%; left trim gives53 or52%.
            # Keep its trim clear outside this call, including every stop path.
            self._car.cali_speed_value = [self.left_pwm_reduction, 0]
            super().apply(steering_deg, motor)
        except BaseException:
            self._car.cali_speed_value = original
            self._stop()
            raise
        finally:
            self._car.cali_speed_value = original


def main():
    import hardware
    from avoid_daemon import main as run_daemon
    # This replacement is confined to this diagnostic daemon process. The
    # shared hardware module and all normal daemon entry points remain intact.
    hardware.Hardware = BalanceTrialHardware
    return run_daemon()


if __name__ == "__main__":
    raise SystemExit(main())
