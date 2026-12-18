"""Test-only subprocess fixture. Always synthetic; no real-hardware option exists."""
from functools import partial
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import hardware
from avoid_safety import AvoidSafety
from configuration import load_config
from daemon import run


class ScriptedHardware(hardware.Hardware):
    def __init__(self, config, mock=False):
        if mock is not True:
            raise RuntimeError("test fixture forbids real hardware")
        super().__init__(config, mock=True)
        self.scenario = config["test_mock_scenario"]
        self.first_drive = self.first_turn = None

    def apply(self, steering_deg, motor):
        super().apply(steering_deg, motor)
        if motor > 0:
            now = time.monotonic()
            if self.first_drive is None:
                self.first_drive = now
            if steering_deg and self.first_turn is None:
                self.first_turn = now

    def read_distance_cm(self):
        if self.scenario in ("clear", "counter_probe") or self.first_drive is None:
            return 100.0
        if self.scenario == "immediate_clear":
            elapsed = time.monotonic() - self.first_drive
            return 50.0 if 0.5 <= elapsed < 0.65 else 100.0
        if self.first_turn is not None and time.monotonic() - self.first_turn >= 0.5:
            return 100.0
        return 50.0 if time.monotonic() - self.first_drive >= 0.5 else 100.0


if __name__ == "__main__":
    config = load_config(sys.argv[1])
    hardware.Hardware = ScriptedHardware
    raise SystemExit(run(config, mock=True, duration=15,
                         safety_factory=partial(AvoidSafety, side=config.get("test_mock_side", "left"))))
