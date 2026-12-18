"""Process integration uses only --mock. POSIX socket test skips on Windows."""
import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "python"))
from daemon import DistanceReader
from safety import Safety


class DistanceReaderTests(unittest.TestCase):
    def test_transient_close_sample_is_not_overwritten(self):
        config = json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))
        config["mode"] = "drive"
        config["distance_hz"] = 1000
        far_read = threading.Event()
        class Sensor:
            count = 0
            def read_distance_cm(self):
                self.count += 1
                if self.count == 1:
                    return 20.0
                far_read.set()
                return 100.0
        worker = DistanceReader(Sensor(), config)
        worker.start()
        try:
            self.assertTrue(far_read.wait(1))
            self.assertTrue(worker.close_event.is_set())
            safety = Safety(config)
            worker.drain(safety, time.monotonic_ns() / 1_000_000)
            self.assertTrue(safety.latched)
            self.assertEqual(safety.tick(time.monotonic_ns() / 1_000_000).motor, 0)
        finally:
            worker.close()


@unittest.skipUnless(os.name == "posix" and hasattr(socket, "AF_UNIX"), "Linux/POSIX integration")
class DaemonIntegrationTests(unittest.TestCase):
    def test_mock_arm_watchdog_disconnect_and_malformed_reconnect(self):
        with tempfile.TemporaryDirectory(prefix="picar-daemon-test-") as temporary:
            root = Path(temporary)
            private = root / "private"
            socket_path = private / "control.sock"
            process = subprocess.Popen([sys.executable, str(PROJECT / "python" / "daemon.py"),
                                        "--config", str(PROJECT / "config.json"), "--mock", "--mode", "drive",
                                        "--no-preview", "--socket", str(socket_path),
                                        "--log-dir", str(root / "logs"), "--duration", "10"],
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            client = stream = None
            try:
                deadline = time.monotonic() + 5
                while not socket_path.exists() and time.monotonic() < deadline:
                    if process.poll() is not None:
                        self.fail(str(process.communicate()))
                    time.sleep(0.01)
                self.assertTrue(socket_path.exists())
                self.assertEqual(socket_path.stat().st_mode & 0o777, 0o600)
                self.assertEqual(private.stat().st_mode & 0o777, 0o700)
                client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                client.settimeout(3)
                client.connect(str(socket_path))
                stream = client.makefile("rb")
                sequence = 0
                def read():
                    line = stream.readline()
                    self.assertTrue(line)
                    return json.loads(line)
                def reply(observation, action="hold", motor=0):
                    nonlocal sequence
                    sequence += 1
                    message = dict(type="command", version=1, session=observation["session"],
                                   seq=sequence, ts_ms=time.monotonic_ns() / 1_000_000,
                                   obs_seq=observation["seq"], action=action, steering_deg=0,
                                   motor=motor, state="DISARMED", reason="integration_test")
                    data = (json.dumps(message) + "\n").encode()
                    # Exercise partial read framing on a real socket.
                    client.sendall(data[:10])
                    client.sendall(data[10:])
                # The spawned camera can start after the socket is available.
                # Wait for valid samples and completed acquisition before arming.
                deadline = time.monotonic() + 5
                while True:
                    observation = read()
                    self.assertLess(time.monotonic(), deadline,
                                    f"Mock sensors did not become ready: {observation}")
                    if (not observation["fault"] and observation["reason"] == "disarmed"
                            and observation["target_valid"] and observation["distance_valid"]):
                        break
                    reply(observation)
                self.assertFalse(observation["fault"])
                first_session = observation["session"]
                reply(observation, "arm")
                observation = read()
                self.assertTrue(observation["armed"])
                reply(observation, motor=12)
                time.sleep(0.4)
                # Drain observations to the new post-watchdog sample.
                while True:
                    observation = read()
                    if time.monotonic_ns() / 1_000_000 - observation["ts_ms"] < 80:
                        break
                self.assertFalse(observation["armed"])
                reply(observation, motor=12)
                observation = read()
                self.assertFalse(observation["armed"])
                # A new explicit arm is necessary after watchdog recovery.
                reply(observation, "arm")
                observation = read()
                self.assertTrue(observation["armed"])
                reply(observation, motor=12)
                stream.close()
                stream = None
                client.close()
                client = None
                time.sleep(0.06)
                client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                client.settimeout(3)
                client.connect(str(socket_path))
                stream = client.makefile("rb")
                observation = read()
                self.assertFalse(observation["armed"])
                self.assertNotEqual(observation["session"], first_session)
                client.sendall(b'{"type":"command","motor":NaN}\n')
                self.assertEqual(stream.readline(), b"")
            finally:
                if stream:
                    stream.close()
                if client:
                    client.close()
                if process.poll() is None:
                    process.terminate()
                stdout, stderr = process.communicate(timeout=5)
            self.assertEqual(process.returncode, 0, stdout + stderr)
            with next((root / "logs").glob("*.csv")).open() as csv_stream:
                rows = list(csv.DictReader(csv_stream))
            moving = [i for i, row in enumerate(rows) if float(row["applied_motor"]) > 0]
            self.assertTrue(moving, stdout + stderr)
            self.assertTrue(any(row["reason"] == "command_timeout" for row in rows))
            self.assertEqual(float(rows[-1]["applied_motor"]), 0)
            self.assertTrue(all(row["apply_ok"] == "True" for row in rows))
            self.assertFalse(socket_path.exists())


if __name__ == "__main__":
    unittest.main()
