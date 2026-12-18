"""Real Linux sockets/processes, synthetic sensors only. Never creates real hardware."""
import csv
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform == "linux", "Linux AF_UNIX process tests")
class ProcessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="picar-mock-test-")
        self.directory = Path(self.temp.name)
        self.config = json.loads((ROOT / "config.json").read_text())
        self.config.update(mode="drive", socket_path=str(self.directory / "control.sock"),
                           log_dir=str(self.directory / "logs"), preview_port=0)
        self.path = self.directory / "config.json"
        self.path.write_text(json.dumps(self.config))
        self.output = (self.directory / "daemon-output.txt").open("w+")
        self.process = subprocess.Popen([sys.executable, str(ROOT / "python" / "daemon.py"),
                                         "--config", str(self.path), "--mock", "--duration", "20"],
                                        stdout=self.output, stderr=subprocess.STDOUT)
        self.sock = None
        self.buffer = b""
        self.command_seq = 0
        deadline = time.monotonic() + 8
        while not Path(self.config["socket_path"]).exists():
            if self.process.poll() is not None or time.monotonic() > deadline:
                self.output.seek(0)
                self.fail("mock daemon did not start: " + self.output.read())
            time.sleep(0.02)

    def tearDown(self):
        if self.sock:
            self.sock.close()
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=2)
        self.output.close()
        self.temp.cleanup()

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(2)
        self.sock.connect(self.config["socket_path"])
        self.buffer = b""
        self.command_seq = 0

    def observation(self):
        deadline = time.monotonic() + 3
        while b"\n" not in self.buffer:
            self.assertLess(time.monotonic(), deadline, "observation timeout")
            data = self.sock.recv(4096)
            self.assertTrue(data, "unexpected daemon disconnect")
            self.buffer += data
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def command(self, observation, action="hold", motor=0.0, fragmented=False):
        self.command_seq += 1
        value = dict(type="command", version=1, session=observation["session"],
                     seq=self.command_seq, ts_ms=time.monotonic_ns() / 1_000_000,
                     obs_seq=observation["seq"], action=action, steering_deg=0.0,
                     motor=motor, state="DISARMED", reason="test")
        frame = (json.dumps(value) + "\n").encode()
        if fragmented:
            self.sock.sendall(frame[:17])
            time.sleep(0.01)
            self.sock.sendall(frame[17:])
        else:
            self.sock.sendall(frame)

    def armed(self):
        self.connect()
        deadline = time.monotonic() + 4
        while True:
            observation = self.observation()
            if observation["vision_seq"] >= 6 and observation["distance_valid"] and not observation["fault"]:
                break
            self.command(observation)
            self.assertLess(time.monotonic(), deadline)
        self.command(observation, action="arm", fragmented=True)
        observation = self.observation()
        self.assertTrue(observation["armed"])
        self.command(observation, motor=12.0)
        return observation

    def rows(self):
        rows = []
        for path in (self.directory / "logs").glob("daemon-*.csv"):
            with path.open() as stream:
                rows.extend(csv.DictReader(stream))
        return rows

    def finish(self):
        self.process.terminate()
        self.assertEqual(self.process.wait(timeout=5), 0)

    def wait_for_rows(self, predicate):
        deadline = time.monotonic() + 3
        while True:
            rows = self.rows()
            if predicate(rows):
                return rows
            self.assertLess(time.monotonic(), deadline, "expected daemon CSV evidence did not arrive")
            time.sleep(0.03)

    def test_command_watchdog_and_disarmed_reconnect(self):
        previous = self.armed()
        deadline = time.monotonic() + 2
        while True:
            observation = self.observation()
            if not observation["armed"] and observation["reason"] == "command_timeout":
                break
            self.assertLess(time.monotonic(), deadline)
        self.sock.close()
        self.sock = None
        time.sleep(0.08)
        self.connect()
        reconnected = self.observation()
        self.assertNotEqual(previous["session"], reconnected["session"])
        self.assertFalse(reconnected["armed"])
        self.finish()
        rows = self.rows()
        self.assertTrue(any(float(row["applied_motor"]) > 0 for row in rows if row["applied_motor"]))
        timed_out = [row for row in rows if row["reason"] == "command_timeout"]
        self.assertTrue(timed_out)
        self.assertTrue(all(float(row["applied_motor"]) == 0 for row in timed_out))

    def test_malformed_packet_stops_active_session(self):
        self.armed()
        time.sleep(0.08)
        self.sock.sendall(b'{"type": broken}\n')
        deadline = time.monotonic() + 2
        while self.sock.recv(4096):
            self.assertLess(time.monotonic(), deadline)
        # EOF is emitted before the next motor/log tick; await that tick's evidence.
        self.wait_for_rows(lambda rows: any(row["reason"] == "invalid_json" for row in rows))
        self.finish()
        rows = self.rows()
        self.assertTrue(any(float(row["applied_motor"]) > 0 for row in rows if row["applied_motor"]))
        stopped = [row for row in rows if row["reason"] == "invalid_json"]
        self.assertTrue(stopped)
        self.assertTrue(all(float(row["applied_motor"]) == 0 for row in stopped))

    def test_camera_process_freeze_cannot_block_safety_loop(self):
        self.armed()
        children_path = Path(f"/proc/{self.process.pid}/task/{self.process.pid}/children")
        children = [int(pid) for pid in children_path.read_text().split()]
        camera_pid = next((pid for pid in children if b"multiprocessing.spawn" in
                           Path(f"/proc/{pid}/cmdline").read_bytes()), None)
        self.assertIsNotNone(camera_pid, "mock camera child not found")
        os.kill(camera_pid, signal.SIGSTOP)
        try:
            deadline = time.monotonic() + 2
            while True:
                observation = self.observation()
                self.command(observation, motor=12.0)
                if observation["reason"] == "stale_vision":
                    self.assertFalse(observation["armed"])
                    self.assertTrue(observation["distance_valid"])
                    break
                self.assertLess(time.monotonic(), deadline, "frozen camera blocked stopping")
        finally:
            os.kill(camera_pid, signal.SIGCONT)
        self.finish()
        stopped = [row for row in self.rows() if row["reason"] == "stale_vision"]
        self.assertTrue(stopped)
        self.assertTrue(all(float(row["applied_motor"]) == 0 for row in stopped))

    def test_cpp_controller_arm_disarm_and_exit(self):
        candidates = [ROOT / "build" / "picar_controller", ROOT / "build-linux" / "picar_controller"]
        binary = next((path for path in candidates if path.is_file()), None)
        if binary is None:
            self.skipTest("build Linux picar_controller first")
        output = (self.directory / "controller-output.txt").open("w+")
        controller = subprocess.Popen([str(binary), "--config", str(self.path),
                                       "--csv", str(self.directory / "controller.csv")],
                                      stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT, text=True)
        try:
            time.sleep(1.2)
            controller.stdin.write("arm\n")
            controller.stdin.flush()
            deadline = time.monotonic() + 4
            while True:
                with (self.directory / "controller.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                if any(float(row["motor"]) > 0 for row in rows):
                    break
                self.assertLess(time.monotonic(), deadline, "C++ never approached")
                time.sleep(0.05)
            # A controller request precedes physical/mock application. Require the
            # daemon's applied output before injecting disarm, not a timing guess.
            self.wait_for_rows(lambda rows: any(float(row["applied_motor"]) > 0
                                               for row in rows if row["applied_motor"]))
            controller.stdin.write("disarm\n")
            controller.stdin.flush()
            time.sleep(0.3)
            controller.stdin.write("quit\n")
            controller.stdin.flush()
            self.assertEqual(controller.wait(timeout=3), 0)
            self.finish()
            daemon_rows = self.rows()
            self.assertTrue(any(float(row["applied_motor"]) > 0 for row in daemon_rows if row["applied_motor"]))
            self.assertEqual(float(daemon_rows[-1]["applied_motor"]), 0.0)
            self.assertTrue(any(row["reason"] in ("disconnected", "replayed_command")
                                and float(row["applied_motor"]) == 0 for row in daemon_rows if row["applied_motor"]))
        finally:
            if controller.poll() is None:
                controller.terminate()
                controller.wait(timeout=3)
            if controller.stdin:
                controller.stdin.close()
            output.close()


if __name__ == "__main__":
    unittest.main()
