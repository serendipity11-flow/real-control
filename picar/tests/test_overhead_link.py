"""End-to-end: the PC-side PiLink drives the real daemon loop (mock hardware)
through the loopback TCP relay.  Linux only (Unix sockets)."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "overhead"))
sys.path.insert(0, str(ROOT / "tools"))


@unittest.skipUnless(os.name == "posix", "requires Unix-domain sockets")
class OverheadLinkTests(unittest.TestCase):
    PORT = 5699

    def setUp(self):
        from tcp_unix_relay import serve
        self.directory = tempfile.TemporaryDirectory(prefix="overhead-link-")
        base = Path(self.directory.name)
        self.socket_path = str(base / "s" / "control.sock")
        self.daemon = subprocess.Popen(
            [sys.executable, str(ROOT / "python" / "overhead_daemon.py"), "--mock", "--no-preview",
             "--duration", "20", "--socket", self.socket_path, "--log-dir", str(base / "logs")],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        deadline = time.monotonic() + 10
        while not Path(self.socket_path).exists():
            self.assertIsNone(self.daemon.poll(), "daemon exited early")
            self.assertLess(time.monotonic(), deadline, "daemon socket did not appear")
            time.sleep(0.05)
        threading.Thread(target=serve, args=(self.socket_path, self.PORT, True), daemon=True).start()
        time.sleep(0.2)

    def tearDown(self):
        self.daemon.terminate()
        self.daemon.wait(timeout=10)
        self.daemon.stdout.close()
        self.directory.cleanup()

    def rows(self):
        path = next((Path(self.directory.name) / "logs").glob("daemon-*.csv"))
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_arm_drive_watchdog_and_stop(self):
        from rig import PiLink
        link = PiLink(port=self.PORT)
        try:
            ok, reason = link.arm(timeout=4)
            self.assertTrue(ok, reason)
            end = time.monotonic() + 1.0
            while time.monotonic() < end:           # control loop refreshing its command
                link.set(-7.5, 10.0)
                time.sleep(0.05)
            self.assertIsNone(link.error)
            self.assertTrue(link.obs["armed"])
            time.sleep(0.6)                         # control loop stalls: link must send zero
            stalled_at = time.monotonic()
            self.assertTrue(link.obs["armed"], "a stalled controller holds position; it does not fault")
            end = time.monotonic() + 0.5
            while time.monotonic() < end:
                link.set(3.0, 9.0)
                time.sleep(0.05)
            link.stop("overhead_done")
            time.sleep(0.4)
            self.assertFalse(link.obs["armed"])
        finally:
            link.close()
        time.sleep(0.3)
        self.daemon.terminate()
        self.daemon.wait(timeout=10)
        rows = self.rows()
        driven = [r for r in rows if r["applied_motor"] not in ("", "0.0")]
        self.assertGreater(len(driven), 40)
        self.assertEqual({r["applied_motor"] for r in driven}, {"10.0", "9.0"})
        self.assertIn("-7.5", {r["applied_steering_deg"] for r in driven})
        self.assertTrue(all(r["apply_ok"] == "True" for r in rows))
        # A zero-motor gap while the controller was stalled, then driving again.
        motors = [r["applied_motor"] for r in rows]
        first, last = motors.index("10.0"), len(motors) - 1 - motors[::-1].index("9.0")
        self.assertIn("0.0", motors[first:last])
        # Nothing moves after the terminal stop.
        self.assertTrue(all(m in ("0.0", "") for m in motors[last + 1:]))
        self.assertGreater(len(motors) - last, 5)

    def test_disconnect_stops_motor(self):
        from rig import PiLink
        link = PiLink(port=self.PORT)
        ok, reason = link.arm(timeout=4)
        self.assertTrue(ok, reason)
        end = time.monotonic() + 0.5
        while time.monotonic() < end:
            link.set(0.0, 8.0)
            time.sleep(0.05)
        link.closing = True
        link.sock.close()                           # abrupt loss, no stop message
        time.sleep(0.6)
        self.daemon.terminate()
        self.daemon.wait(timeout=10)
        motors = [r["applied_motor"] for r in self.rows()]
        last = len(motors) - 1 - motors[::-1].index("8.0")
        self.assertGreater(len(motors) - last, 10)
        self.assertTrue(all(m in ("0.0", "") for m in motors[last + 1:]))


if __name__ == "__main__":
    unittest.main()
