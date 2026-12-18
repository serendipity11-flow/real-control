"""Actual Linux C++/Python IPC; test-only synthetic actuator/sensor adapter."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == "linux", "Linux Unix socket integration")
class AvoidIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.binary = next((path for path in (ROOT / "build-linux" / "picar_avoid_controller",
                                             ROOT / "build" / "picar_avoid_controller") if path.is_file()), None)
        if self.binary is None:
            self.skipTest("build Linux picar_avoid_controller first")
        self.temporary = tempfile.TemporaryDirectory(prefix="picar-avoid-mock-")
        self.directory = Path(self.temporary.name)
        self.daemon = self.controller = None
        self.daemon_output = (self.directory / "daemon.txt").open("w+")
        self.controller_output = (self.directory / "controller.txt").open("w+")

    def tearDown(self):
        for process in (self.controller, self.daemon):
            if process is not None:
                if process.poll() is None:
                    process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
                if process.stdin:
                    process.stdin.close()
        self.daemon_output.close()
        self.controller_output.close()
        self.temporary.cleanup()

    def start(self, scenario):
        config_name = {"dogleg": "dogleg.json", "counter_probe": "counter-probe.json"}.get(
            scenario, "avoidance.json")
        config = json.loads((ROOT / config_name).read_text())
        side = "right" if scenario == "counter_probe" else "left"
        config.update(socket_path=str(self.directory / "control.sock"),
                      log_dir=str(self.directory / "logs"), preview_port=0,
                      test_mock_scenario=scenario, test_mock_side=side)
        self.config = config
        path = self.directory / "config.json"
        path.write_text(json.dumps(config))
        self.daemon = subprocess.Popen([sys.executable, str(ROOT / "tests" / "avoid_mock_daemon.py"), str(path)],
                                       stdout=self.daemon_output, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 5
        while not Path(config["socket_path"]).exists():
            self.assertIsNone(self.daemon.poll(), self.output())
            self.assertLess(time.monotonic(), deadline, self.output())
            time.sleep(0.02)
        self.controller_csv = self.directory / "controller.csv"
        self.controller = subprocess.Popen([str(self.binary), "--config", str(path), "--side", side,
                                            "--csv", str(self.controller_csv)], stdin=subprocess.PIPE,
                                           stdout=self.controller_output, stderr=subprocess.STDOUT, text=True)
        deadline = time.monotonic() + 5
        while True:
            rows = self.read_csv(self.controller_csv)
            if any(row.get("reason") == "avoid_ready" for row in rows):
                break
            self.assertIsNone(self.controller.poll(), self.output())
            self.assertLess(time.monotonic(), deadline, self.output())
            time.sleep(0.03)
        self.controller.stdin.write("arm\n")
        self.controller.stdin.flush()

    @staticmethod
    def read_csv(path):
        if not path.exists():
            return []
        with path.open() as stream:
            return list(csv.DictReader(stream))

    def rows(self):
        return [row for path in (self.directory / "logs").glob("daemon-*.csv") for row in self.read_csv(path)]

    def output(self):
        for stream in (self.daemon_output, self.controller_output):
            stream.flush()
            stream.seek(0)
        return self.daemon_output.read() + self.controller_output.read()

    def wait_rows(self, predicate, timeout=7):
        deadline = time.monotonic() + timeout
        while True:
            rows = self.rows()
            if predicate(rows):
                return rows
            self.assertIsNone(self.daemon.poll(), self.output())
            self.assertLess(time.monotonic(), deadline, self.output() + "\n" + str(rows[-3:]))
            time.sleep(0.03)

    def test_full_forward_brake_turn_continue_and_latched_stop(self):
        self.check_full_maneuver("maneuver")

    def test_immediate_clearance_waits_for_independent_daemon_samples(self):
        self.check_full_maneuver("immediate_clear")

    def check_full_maneuver(self, scenario):
        self.start(scenario)
        rows = self.wait_rows(lambda records: any(row.get("state") == "STOPPED" and row.get("reason") == "avoid_done"
                                                 for row in records))
        moving = [row for row in rows if row.get("applied_motor") and float(row["applied_motor"]) > 0]
        self.assertTrue(any(row["reason"] == "avoid_cruise" for row in moving), self.output())
        turning = [row for row in moving if row["reason"] == "avoid_turn"]
        self.assertTrue(turning, self.output())
        self.assertTrue(all(float(row["applied_steering_deg"]) == -25 and float(row["applied_motor"]) <= 8 for row in turning))
        self.assertTrue(any(row["reason"] == "avoid_continue" for row in moving))
        brake = [row for row in rows if row.get("reason") == "avoid_brake"]
        self.assertTrue(brake)
        self.assertTrue(all(float(row["applied_motor"]) == 0 for row in brake))
        first_turn = next(i for i, row in enumerate(rows)
                          if row.get("applied_motor") and float(row["applied_motor"]) > 0
                          and row.get("reason") == "avoid_turn")
        first_zero = first_turn
        while first_zero > 0 and float(rows[first_zero - 1]["applied_motor"]) == 0:
            first_zero -= 1
        self.assertLess(first_zero, first_turn)
        self.assertGreaterEqual(float(rows[first_turn]["monotonic_ms"])
                                - float(rows[first_zero]["monotonic_ms"]), 150.0)
        self.assertTrue(all(0 <= float(row["applied_motor"]) <= 10 for row in moving))
        stopped = [row for row in rows if row.get("reason") == "avoid_done"]
        self.assertTrue(all(float(row["applied_motor"]) == 0 and row["armed"] == "False" for row in stopped))
        self.controller.stdin.write("quit\n")
        self.controller.stdin.flush()
        self.assertEqual(self.controller.wait(timeout=3), 0, self.output())

    def test_dogleg_counter_steers_then_continues(self):
        self.start("dogleg")
        rows = self.wait_rows(lambda records: any(row.get("reason") == "avoid_done"
                                                 for row in records), timeout=12)
        phases = []
        for row in rows:
            if not row.get("applied_motor") or float(row["applied_motor"]) <= 0:
                continue
            if not phases or phases[-1] != row["reason"]:
                phases.append(row["reason"])
            if row["reason"] == "avoid_counter_turn":
                self.assertEqual(float(row["applied_steering_deg"]), 25)
                self.assertLessEqual(float(row["applied_motor"]), 8)
        self.assertEqual(phases, ["avoid_cruise", "avoid_turn", "avoid_bypass", "avoid_counter_turn", "avoid_continue"])
        self.assertEqual(float(rows[-1]["applied_motor"]), 0)
        self.assertEqual(rows[-1]["armed"], "False")

    def test_abrupt_cpp_exit_stops_applied_motor(self):
        self.start("clear")
        self.wait_rows(lambda rows: any(row.get("applied_motor") and float(row["applied_motor"]) > 0 for row in rows))
        killed_ms = time.monotonic_ns() / 1_000_000
        self.controller.kill()
        self.controller.wait(timeout=3)
        rows = self.wait_rows(lambda records: any(row.get("reason") == "disconnected"
                                                 and float(row["monotonic_ms"]) >= killed_ms for row in records), timeout=3)
        stopped = [row for row in rows if row.get("reason") == "disconnected"
                   and float(row["monotonic_ms"]) >= killed_ms]
        self.assertTrue(all(float(row["applied_motor"]) == 0 and row["armed"] == "False" for row in stopped))
        self.assertLess(float(stopped[0]["monotonic_ms"]) - killed_ms, 300)

    def test_counter_probe_two_short_arcs_with_stopped_steering_settles(self):
        self.start("counter_probe")
        rows = self.wait_rows(lambda records: any(row.get("reason") == "avoid_probe_done"
                                                 for row in records))
        phases = []
        for row in rows:
            if float(row["applied_motor"]) > 0 and (not phases or phases[-1] != row["reason"]):
                phases.append(row["reason"])
        self.assertEqual(phases, ["avoid_turn", "avoid_counter_turn"], self.output())
        # CSV records actual watchdog actuator output, including the stationary
        # steering interval before each arc and the zero immediately after it.
        tolerance_ms = 2 * 1000 / self.config["watchdog_hz"]
        for reason, angle in (("avoid_turn", 25), ("avoid_counter_turn", -25)):
            indices = [i for i, row in enumerate(rows)
                       if row["reason"] == reason and float(row["applied_motor"]) > 0]
            first, last = indices[0], indices[-1]
            self.assertTrue(all(float(rows[i]["applied_steering_deg"]) == angle
                                and 0 < float(rows[i]["applied_motor"]) <= 8 for i in indices))
            settle = first
            while (settle > 0 and float(rows[settle - 1]["applied_motor"]) == 0
                   and float(rows[settle - 1]["applied_steering_deg"]) == angle):
                settle -= 1
            self.assertLess(settle, first, self.output())
            self.assertGreaterEqual(float(rows[first]["monotonic_ms"])
                                    - float(rows[settle]["monotonic_ms"]),
                                    self.config["avoid_brake_ms"] - tolerance_ms)
            self.assertLess(last + 1, len(rows))
            self.assertEqual(float(rows[last + 1]["applied_motor"]), 0)
            self.assertLessEqual(float(rows[last + 1]["monotonic_ms"])
                                 - float(rows[first]["monotonic_ms"]),
                                 self.config["avoid_probe_arc_ms"] + tolerance_ms)
        done = next(i for i, row in enumerate(rows) if row["reason"] == "avoid_probe_done")
        done_ms = float(rows[done]["monotonic_ms"])
        rows = self.wait_rows(lambda records: records
                              and float(records[-1]["monotonic_ms"]) >= done_ms + 500)
        self.assertTrue(all(float(row["applied_motor"]) == 0 and row["armed"] == "False"
                            and row["latched"] == "True" for row in rows[done:]))
        controller_rows = self.read_csv(self.controller_csv)
        self.assertFalse(any(row.get("reason") in ("avoid_cruise", "avoid_bypass", "avoid_continue")
                             for row in controller_rows))


if __name__ == "__main__":
    unittest.main()
