"""The thing being driven: the real car (webcam + Pi daemon) or a simulator.

Both expose:
    read()            -> (t_seconds, (x, y, theta) or None); blocks until the next camera frame
    send(steer, motor)   latest command; the car keeps it until replaced (subject to watchdogs)
    arm()             -> (ok, reason)
    stop(reason)         terminal: zero motor and disarm
    armed, status()      what the car side reports
    show(lines)       -> pressed key or -1 (preview window; no-op in simulation)
"""
import json
import math
import socket
import threading
import time

import numpy as np


# ------------------------------------------------------------------ simulator

class SimRig:
    """Ground truth deliberately differs from the nominal model: PWM-style speed
    map, slower in turns, steering trim/gain/understeer, command and camera delay."""
    FRAME = 1 / 30

    def __init__(self, start=(0.5, 0.5, 0.0), seed=0, noise=True, dropout=0.0):
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.x, self.y, self.th = start         # rear axle
        self.v = 0.0
        self.d = 0.0
        self.armed = False
        self.cmd = (0.0, 0.0)
        self.pending = []                       # (apply_time, steer, motor)
        self.history = []                       # (t, pose) for camera latency
        self.noise, self.dropout = noise, dropout
        self.reason = "disarmed"

    L, A = 0.10, 0.06
    CMD_DELAY, CAM_DELAY = 0.12, 0.05

    def _advance(self, dt):
        for _ in range(round(dt / 0.005)):
            while self.pending and self.pending[0][0] <= self.t:
                _, s, m = self.pending.pop(0)
                self.cmd = (s, m if self.armed else 0.0)
            steer, motor = self.cmd
            if not self.armed:
                motor = 0.0
            self.d += 0.005 / 0.08 * (steer - self.d)
            v_ss = 0.0333 * (int(motor / 2) + 50 - 50) * (1 - 0.3 * abs(self.d) / 25) if motor > 0 else 0.0
            tau = 0.25 if v_ss > self.v else 0.12
            self.v += 0.005 / tau * (v_ss - self.v)
            curvature = math.tan(math.radians(-0.85 * (self.d + 1.5))) / self.L / (1 + 0.6 * self.v)
            self.th += self.v * curvature * 0.005
            self.x += self.v * math.cos(self.th) * 0.005
            self.y += self.v * math.sin(self.th) * 0.005
            self.t += 0.005

    def true_pose(self):
        return (self.x + self.A * math.cos(self.th), self.y + self.A * math.sin(self.th), self.th)

    def read(self):
        self._advance(self.FRAME)
        self.history.append((self.t, self.true_pose()))
        while len(self.history) > 2 and self.history[1][0] <= self.t - self.CAM_DELAY:
            self.history.pop(0)
        x, y, th = self.history[0][1]
        if self.dropout and self.rng.random() < self.dropout:
            return self.t, None
        if self.noise:
            x += self.rng.normal(0, 0.0015)
            y += self.rng.normal(0, 0.0015)
            th += self.rng.normal(0, math.radians(0.6))
        return self.t, (x, y, th)

    def send(self, steer, motor):
        self.pending.append((self.t + self.CMD_DELAY, float(steer), float(motor)))

    def arm(self):
        self.armed, self.reason = True, "armed"
        return True, "armed"

    def stop(self, reason="stop"):
        self.armed, self.reason = False, reason
        self.pending.clear()
        self.cmd = (0.0, 0.0)

    def status(self):
        return dict(armed=self.armed, reason=self.reason, distance_cm=100.0, distance_valid=True)

    def show(self, lines=()):
        return -1

    def close(self):
        self.stop("closed")


# ------------------------------------------------------------------ real car

class PiLink:
    """Client for the Pi daemon's socket, reached through an SSH tunnel
    (ssh -N -L 127.0.0.1:PORT:/tmp/picar-overhead-yi/control.sock yi@PI).

    The daemon paces the exchange: it sends an observation at 20 Hz and accepts
    one command per observation.  Command timestamps must be on the Pi's
    monotonic clock, so each reply is stamped with its observation's time plus
    the local time spent before replying; that never runs ahead of the Pi.
    If the control loop stops refreshing its command, replies fall back to zero.
    """
    def __init__(self, host="127.0.0.1", port=5601, stale_s=0.25):
        self.sock = socket.create_connection((host, port), timeout=3)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.settimeout(1.0)
        self.stale_s = stale_s
        self.lock = threading.Lock()
        self.cmd = (0.0, 0.0, 0.0)              # steer, motor, time set
        self.want_arm = False
        self.final = None                       # terminal stop reason, once requested
        self.obs = None
        self.obs_count = 0
        self.error = None
        self.seq = 0
        self.closing = False
        self.worst_gap_ms = 0.0                 # longest wait between two observations while armed
        self.last_received = None
        self.thread = threading.Thread(target=self._run, name="pi-link", daemon=True)
        self.thread.start()

    def _run(self):
        buffer = b""
        try:
            while not self.closing:
                chunk = self.sock.recv(4096)
                if not chunk:
                    raise ConnectionError("daemon closed the connection")
                received = time.monotonic()
                if self.last_received is not None and self.obs is not None and self.obs.get("armed"):
                    self.worst_gap_ms = max(self.worst_gap_ms, (received - self.last_received) * 1000)
                self.last_received = received
                buffer += chunk
                *lines, buffer = buffer.split(b"\n")
                if len(buffer) > 4096:
                    raise ConnectionError("oversize frame from daemon")
                for line in lines:
                    obs = json.loads(line)
                    if obs.get("type") != "observation":
                        raise ConnectionError("unexpected message from daemon")
                    with self.lock:
                        self.obs, self.obs_count = obs, self.obs_count + 1
                        steer, motor, set_at = self.cmd
                        arm, self.want_arm = self.want_arm, False
                        final = self.final
                    action, state, reason = "hold", "READY", "overhead_hold"
                    if final is not None:
                        steer = motor = 0.0
                        state, reason = "STOPPED", final
                    elif arm:
                        steer = motor = 0.0
                        action, reason = "arm", "overhead_arm"
                    elif not obs["armed"] or time.monotonic() - set_at > self.stale_s:
                        motor = 0.0
                        steer = 0.0 if not obs["armed"] else steer
                    elif motor > 0:
                        state, reason = "APPROACHING", "overhead_drive"
                    self.seq += 1
                    message = dict(type="command", version=1, session=obs["session"], seq=self.seq,
                                   ts_ms=obs["ts_ms"] + (time.monotonic() - received) * 1000,
                                   obs_seq=obs["seq"], action=action, steering_deg=float(steer),
                                   motor=float(motor), state=state, reason=reason)
                    self.sock.sendall((json.dumps(message, separators=(",", ":")) + "\n").encode())
        except Exception as exc:        # the daemon stops the car on any disconnect
            if not self.closing:
                self.error = f"{type(exc).__name__}: {exc}"

    def set(self, steer, motor):
        with self.lock:
            self.cmd = (float(steer), float(motor), time.monotonic())

    def wait_observation(self, after=None, timeout=1.0):
        deadline = time.monotonic() + timeout
        after = self.obs_count if after is None else after
        while time.monotonic() < deadline and self.error is None:
            if self.obs_count > after:
                return self.obs
            time.sleep(0.005)
        return None

    def arm(self, timeout=2.0):
        if self.wait_observation(after=0, timeout=timeout) is None:
            return False, self.error or "no observations from the daemon"
        # The daemon wants several consecutive clear sonar readings on this connection first.
        deadline = time.monotonic() + timeout
        while self.obs["reason"] != "overhead_ready":
            if time.monotonic() > deadline or self.error is not None:
                return False, self.error or self.obs["reason"]
            self.wait_observation(timeout=0.3)
        with self.lock:
            self.final, self.want_arm = None, True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self.error is None:
            obs = self.wait_observation(timeout=0.3)
            if obs and obs["armed"]:
                return True, "armed"
            if obs and not self.want_arm and obs["reason"] not in ("disarmed", "overhead_ready", "overhead_arm"):
                return False, obs["reason"]
        return False, self.error or (self.obs or {}).get("reason", "arm timed out")

    def stop(self, reason="overhead_stop"):
        with self.lock:
            self.cmd = (0.0, 0.0, 0.0)
            self.final = reason

    def close(self):
        self.stop("overhead_closed")
        self.wait_observation(timeout=0.3)      # let one terminal stop reach the daemon
        self.closing = True
        try:
            self.sock.close()
        except OSError:
            pass


class RealRig:
    def __init__(self, calibration, port=5601, window=True):
        from tracker import Camera, Tracker
        self.cal = calibration
        self.link = PiLink(port=port)
        try:
            self.camera = Camera(calibration.camera_index, tuple(calibration.image_size))
        except Exception:
            self.link.close()
            raise
        self.tracker = Tracker(calibration)
        self.window = "overhead control (any key except SPACE stops)" if window else None
        self.frame = self.pose = None
        self.obstacles = ()                     # (x, y, radius) circles drawn on the preview
        self.path = None                        # planned route (floor points) drawn on the preview
        self.note = None                        # extra line shown on the preview

    @property
    def armed(self):
        obs = self.link.obs
        return bool(obs and obs["armed"]) and self.link.error is None

    def read(self):
        t, self.frame = self.camera.read()
        self.pose = self.tracker.update(self.frame) if self.frame is not None else None
        return t, (None if self.pose is None else (self.pose.x, self.pose.y, self.pose.theta))

    def send(self, steer, motor):
        self.link.set(steer, motor)

    def arm(self):
        return self.link.arm()

    def stop(self, reason="overhead_stop"):
        self.link.stop(reason)

    def status(self):
        obs = self.link.obs or {}
        return dict(armed=self.armed, reason=self.link.error or obs.get("reason", "no_observation"),
                    distance_cm=obs.get("distance_cm", 0.0), distance_valid=obs.get("distance_valid", False),
                    latched=obs.get("latched", False), fault=obs.get("fault", False))

    def show(self, lines=()):
        if self.window is None or self.frame is None:
            return -1
        from tracker import draw, show
        lines = tuple(lines) + ((self.note,) if self.note else ())
        return show(self.window, draw(self.frame, self.pose, self.cal, lines, self.obstacles, self.path))

    def close(self):
        self.link.close()
        self.camera.close()
        if self.window is not None:
            import cv2
            cv2.destroyAllWindows()
