"""Actual C++ policy/Python gate handshake, with synthetic monotonic input only."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from avoid_safety import AvoidSafety


class CounterProbeBridgeTests(unittest.TestCase):
    def simulate(self, side, fail_phase=None):
        name = "dogleg_core_bridge.exe" if sys.platform == "win32" else "dogleg_core_bridge"
        binary = next((ROOT / folder / name for folder in ("build-windows", "build", "build-linux")
                       if (ROOT / folder / name).is_file()), None)
        if binary is None:
            self.skipTest("build dogleg_core_bridge first")
        config = json.loads((ROOT / "counter-probe.json").read_text())
        gate = AvoidSafety(config, side)
        gate.connect()
        process = subprocess.Popen([str(binary), side, "probe"], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, text=True)
        samples, commands, starts = [], [], {}
        injected = terminal = None
        try:
            # Independent 70 ms sonar, 50 ms controller, 10 ms actuator clocks.
            # Continue fresh inputs after completion/fault to detect auto-restart.
            for step in range(550):
                now = 1000 + step * 10
                if step % 7 == 0:
                    if (injected is None and fail_phase in starts
                            and now - starts[fail_phase] >= 100):
                        injected = now
                    valid = injected is None or now - injected >= 210
                    gate.update_distance(dict(distance_seq=step // 7 + 1, distance_ts_ms=now,
                                              distance_cm=100 if valid else 0,
                                              distance_valid=valid), now)
                if step % 5 == 0:
                    obs = gate.observation(now)
                    fields = (now, obs["seq"], obs["distance_seq"], obs["distance_ts_ms"],
                              obs["distance_cm"], int(obs["distance_valid"]), int(obs["armed"]),
                              int(obs["latched"]), int(obs["fault"]), obs["reason"], int(step == 50))
                    process.stdin.write(" ".join(map(str, fields)) + "\n")
                    process.stdin.flush()
                    line = process.stdout.readline().split()
                    self.assertEqual(len(line), 6, "bridge exited unexpectedly")
                    seq, action, motor, steering, state, reason = line
                    message = dict(type="command", version=1, session=gate.session, seq=int(seq),
                                   ts_ms=now, obs_seq=obs["seq"], action=action, motor=float(motor),
                                   steering_deg=float(steering), state=state, reason=reason)
                    commands.append(message)
                    gate.receive(message, now)
                applied = gate.tick(now)
                samples.append((now, applied, gate.armed, gate.latched))
                if applied.motor > 0:
                    starts.setdefault(applied.reason, now)
                if terminal is None and (applied.reason == "avoid_probe_done"
                                         or (injected is not None and applied.state == "FAULT")):
                    terminal = now
                if terminal is not None and now - terminal >= 700:
                    break
            return config, samples, commands, injected
        finally:
            process.stdin.close()
            process.wait(timeout=3)
            process.stdout.close()

    def test_both_sides_complete_only_two_arcs_and_remain_latched(self):
        for side, sign in (("right", 1), ("left", -1)):
            with self.subTest(side=side):
                config, samples, commands, _ = self.simulate(side)
                phases = []
                for _, applied, _, _ in samples:
                    if applied.motor > 0:
                        if not phases or phases[-1] != applied.reason:
                            phases.append(applied.reason)
                        self.assertLessEqual(applied.motor, config["avoid_turn_motor"])
                self.assertEqual(phases, ["avoid_turn", "avoid_counter_turn"])
                self.assertFalse(any(c["reason"] in ("avoid_cruise", "avoid_bypass", "avoid_continue")
                                     for c in commands))
                for reason, angle in (("avoid_turn", 25 * sign), ("avoid_counter_turn", -25 * sign)):
                    indices = [i for i, (_, a, _, _) in enumerate(samples) if a.motor > 0 and a.reason == reason]
                    first, last = indices[0], indices[-1]
                    self.assertTrue(all(samples[i][1].steering_deg == angle for i in indices))
                    self.assertEqual(samples[last + 1][1].motor, 0)
                    self.assertEqual(samples[last + 1][0] - samples[first][0], config["avoid_probe_arc_ms"])
                    # Only stationary output at the eventual moving angle counts
                    # as steering preparation; earlier centred waiting cannot.
                    prepare = first
                    while (prepare > 0 and samples[prepare - 1][1].motor == 0
                           and samples[prepare - 1][1].steering_deg == angle):
                        prepare -= 1
                    self.assertGreaterEqual(samples[first][0] - samples[prepare][0], config["avoid_brake_ms"])
                done = next(i for i, (_, a, _, _) in enumerate(samples) if a.reason == "avoid_probe_done")
                self.assertGreaterEqual(samples[-1][0] - samples[done][0], 700)
                self.assertTrue(all(a.motor == 0 and a.state == "STOPPED" and not armed and latched
                                    for _, a, armed, latched in samples[done:]))
                self.assertEqual(sum(c["action"] == "arm" for c in commands), 1)

    def test_invalid_sonar_in_either_arc_stops_both_components_without_restart(self):
        for side in ("left", "right"):
            for phase in ("avoid_turn", "avoid_counter_turn"):
                with self.subTest(side=side, phase=phase):
                    _, samples, commands, injected = self.simulate(side, fail_phase=phase)
                    self.assertIsNotNone(injected, "requested fault phase never moved")
                    after = [(now, a, armed) for now, a, armed, _ in samples if now >= injected]
                    self.assertEqual(after[0][1].state, "FAULT")
                    self.assertEqual(after[0][1].reason, "invalid_distance")
                    self.assertTrue(all(a.motor == 0 and not armed for _, a, armed in after))
                    core_after = [c for c in commands if c["ts_ms"] >= injected]
                    self.assertTrue(core_after)
                    self.assertTrue(all(c["motor"] == 0 and c["state"] == "FAULT" for c in core_after))
                    self.assertGreaterEqual(after[-1][0] - injected, 700)
                    self.assertEqual(sum(c["action"] == "arm" for c in commands), 1)


if __name__ == "__main__":
    unittest.main()
