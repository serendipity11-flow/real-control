"""Cross-language pure policy/gate handshake; portable, never creates hardware.

Uses a test-only stdio bridge, not the production Unix socket transport.
"""
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from avoid_safety import AvoidSafety


class DoglegBridgeTests(unittest.TestCase):
    def simulate(self, side, fail_counter=False):
        name = "dogleg_core_bridge.exe" if sys.platform == "win32" else "dogleg_core_bridge"
        candidates = [ROOT / folder / name for folder in ("build-windows", "build", "build-linux")]
        binary = next((p for p in candidates if p.is_file()), None)
        if binary is None:
            self.skipTest("build dogleg_core_bridge first")
        config = json.loads((ROOT / "dogleg.json").read_text())
        gate = AvoidSafety(config, side)
        gate.connect()
        process = subprocess.Popen([str(binary), side], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        drive = turn = counter = None
        samples = []
        last_sensor = -1
        try:
            for step in range(220):
                now = 1000 + step * 50
                distance = 100 if drive is None or now - drive < 500 else 50
                if turn is not None and now - turn >= 450:
                    distance = 100
                valid = not (fail_counter and counter is not None)
                if int(now / 70) != last_sensor:
                    last_sensor = int(now / 70)
                    gate.update_distance(dict(distance_seq=last_sensor, distance_ts_ms=now,
                                              distance_cm=distance if valid else 0, distance_valid=valid), now)
                obs = gate.observation(now)
                fields = (now, obs["seq"], obs["distance_seq"], obs["distance_ts_ms"], obs["distance_cm"],
                          int(obs["distance_valid"]), int(obs["armed"]), int(obs["latched"]), int(obs["fault"]),
                          obs["reason"], int(step == 10))
                process.stdin.write(" ".join(map(str, fields)) + "\n")
                process.stdin.flush()
                line = process.stdout.readline().split()
                self.assertEqual(len(line), 6, "bridge exited unexpectedly")
                seq, action, motor, steering, state, reason = line
                gate.receive(dict(type="command", version=1, session=gate.session, seq=int(seq),
                                  ts_ms=now, obs_seq=obs["seq"], action=action, motor=float(motor),
                                  steering_deg=float(steering), state=state, reason=reason), now + 7)
                applied = gate.tick(now + 20)
                samples.append((now, applied))
                if applied.motor > 0:
                    if drive is None:
                        drive = now
                    if applied.reason == "avoid_turn" and turn is None:
                        turn = now
                    if applied.reason == "avoid_counter_turn" and counter is None:
                        counter = now
                if applied.reason == "avoid_done" or (fail_counter and counter and applied.state == "FAULT"):
                    break
            return samples
        finally:
            process.stdin.close()
            process.wait(timeout=3)
            process.stdout.close()

    def test_complete_handshake_both_sides(self):
        for side, sign in (("right", 1), ("left", -1)):
            with self.subTest(side=side):
                samples = self.simulate(side)
                phases = []
                for _, applied in samples:
                    if applied.motor and (not phases or phases[-1] != applied.reason):
                        phases.append(applied.reason)
                    if applied.reason == "avoid_counter_turn" and applied.motor:
                        self.assertEqual(applied.steering_deg, -25 * sign)
                self.assertEqual(phases, ["avoid_cruise", "avoid_turn", "avoid_bypass", "avoid_counter_turn", "avoid_continue"])
                self.assertEqual(samples[-1][1].reason, "avoid_done")
                self.assertEqual(samples[-1][1].motor, 0)

    def test_invalid_sonar_during_counter_steer_stops_both_components(self):
        samples = self.simulate("right", fail_counter=True)
        self.assertTrue(any(a.reason == "avoid_counter_turn" and a.motor > 0 for _, a in samples))
        self.assertEqual(samples[-1][1].motor, 0)
        self.assertEqual(samples[-1][1].state, "FAULT")


if __name__ == "__main__":
    unittest.main()
