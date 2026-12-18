#!/usr/bin/env python3
"""Pi-local motor interlock. Camera/preview and logging never run in the motor loop."""
import argparse
import csv
from datetime import datetime
import multiprocessing
import os
from pathlib import Path
import queue
import selectors
import signal
import socket
import stat
import sys
import threading
import time

from configuration import load_config
from protocol import Framer, ProtocolError, encode_line, finite_number
from safety import Applied, Safety


def monotonic_ms():
    return time.monotonic_ns() / 1_000_000


def put_latest(destination, value):
    try:
        destination.put_nowait(value)
    except queue.Full:
        try:
            destination.get_nowait()
        except queue.Empty:
            pass
        try:
            destination.put_nowait(value)
        except queue.Full:
            pass


class DistanceReader:
    """Only this worker may block on ultrasound. Close samples have a sticky event."""
    def __init__(self, hardware, config):
        self.hardware = hardware
        self.config = config
        self.snapshots = queue.Queue(maxsize=64)
        self.close_event = threading.Event()
        self.overflow = threading.Event()
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name="ultrasound", daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        sequence = 0
        while not self.stopping.is_set():
            started = monotonic_ms()
            sequence += 1
            try:
                raw = self.hardware.read_distance_cm()
            except Exception:
                raw = None
            valid = finite_number(raw) and self.config["distance_min_cm"] <= raw <= self.config["distance_max_cm"]
            if valid and raw <= self.config["stop_distance_cm"]:
                self.close_event.set()
            sample = dict(distance_seq=sequence, distance_ts_ms=started,
                          distance_valid=bool(valid), distance_cm=float(raw) if valid else 0.0)
            try:
                self.snapshots.put_nowait(sample)
            except queue.Full:
                self.overflow.set()
            elapsed = (monotonic_ms() - started) / 1000
            self.stopping.wait(max(0, 1 / self.config["distance_hz"] - elapsed))

    def drain(self, safety, now_ms):
        if self.close_event.is_set():
            self.close_event.clear()
            safety.latch()
        if self.overflow.is_set():
            safety.stop("distance_backpressure")
            raise RuntimeError("distance_backpressure")
        for _ in range(64):
            try:
                safety.update_distance(self.snapshots.get_nowait(), now_ms)
            except queue.Empty:
                break

    def close(self):
        self.stopping.set()
        self.thread.join(timeout=0.5)


CSV_FIELDS = ["monotonic_ms", "session", "observation_seq", "vision_seq", "vision_ts_ms", "vision_age_ms",
              "distance_seq", "distance_ts_ms", "distance_age_ms", "distance_valid", "distance_cm",
              "target_valid", "target_x", "area", "width", "height", "mode",
              "armed", "latched", "fault", "state", "reason", "requested_steering_deg", "requested_motor",
              "applied_steering_deg", "applied_motor", "apply_ok"]


class CsvLog:
    def __init__(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / f"daemon-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.csv"
        self.stream = self.path.open("x", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.stream, fieldnames=CSV_FIELDS)
        self.writer.writeheader()
        self.stream.flush()
        self.rows = queue.Queue(maxsize=4096)
        self.error = None
        self.thread = threading.Thread(target=self._run, name="csv-log", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            last_flush = time.monotonic()
            while True:
                row = self.rows.get()
                if row is None:
                    break
                self.writer.writerow(row)
                if time.monotonic() - last_flush > 0.5:
                    self.stream.flush()
                    last_flush = time.monotonic()
        except Exception as exc:
            self.error = str(exc)
        finally:
            try:
                self.stream.close()
            except Exception as exc:
                self.error = str(exc)

    def record(self, safety, applied, now_ms, ok=True):
        command = safety.command or {}
        row = dict(monotonic_ms=round(now_ms, 3), session=safety.session or "",
                   observation_seq=safety.observation_seq,
                   vision_seq=safety.vision["vision_seq"],
                   vision_ts_ms=safety.vision["vision_ts_ms"],
                   vision_age_ms=round(now_ms - safety.vision["vision_ts_ms"], 3),
                   distance_seq=safety.distance["distance_seq"],
                   distance_ts_ms=safety.distance["distance_ts_ms"],
                   distance_age_ms=round(now_ms - safety.distance["distance_ts_ms"], 3),
                   distance_valid=safety.distance["distance_valid"], distance_cm=safety.distance["distance_cm"],
                   target_valid=safety.vision["target_valid"], target_x=safety.vision["target_x"],
                   area=safety.vision["area"], width=safety.vision["width"], height=safety.vision["height"],
                   mode=safety.mode, armed=safety.armed,
                   latched=safety.latched, fault=safety.fault, state=applied.state, reason=applied.reason,
                   requested_steering_deg=command.get("steering_deg", 0), requested_motor=command.get("motor", 0),
                   applied_steering_deg=applied.steering_deg if ok else "",
                   applied_motor=applied.motor if ok else "", apply_ok=ok)
        if self.error:
            raise RuntimeError("log_error: " + self.error)
        try:
            self.rows.put_nowait(row)
        except queue.Full as exc:
            raise RuntimeError("log_backpressure") from exc

    def close(self):
        try:
            self.rows.put_nowait(None)
        except queue.Full:
            pass
        self.thread.join(timeout=2)


def create_server(path):
    """Never chmod a shared directory or replace an existing socket/file."""
    path = Path(path)
    parent = path.parent
    if parent.is_symlink():
        raise RuntimeError("socket directory may not be a symlink")
    parent.mkdir(mode=0o700, parents=False, exist_ok=True)
    info = parent.stat()
    if os.name != "posix":
        raise RuntimeError("daemon requires Linux/POSIX Unix sockets and permissions")
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise RuntimeError("socket directory must be owned by this user with mode 0700")
    if path.exists() or path.is_symlink():
        raise RuntimeError(f"socket path already exists; stop its owner or remove a confirmed stale socket: {path}")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        server.bind(str(path))
        path.chmod(0o600)
        server.listen(1)
        server.setblocking(False)
        return server
    except Exception:
        server.close()
        raise


def run(config, *, mock=False, duration=None, safety_factory=Safety):
    from hardware import Hardware
    from vision import camera_worker
    safety = safety_factory(config)
    stopping = threading.Event()
    for name in ("SIGINT", "SIGTERM"):
        signal.signal(getattr(signal, name), lambda _signum, _frame: stopping.set())
    selector = selectors.DefaultSelector()
    server = client = hardware = camera = distance = logger = None
    camera_stop = None
    socket_created = False
    error = None
    framer = None
    outbound = bytearray()

    def close_client(reason):
        nonlocal client, framer, outbound
        safety.disconnect(reason)
        if client is not None:
            try:
                selector.unregister(client)
            except (KeyError, ValueError):
                pass
            client.close()
        client = None
        framer = None
        outbound.clear()

    try:
        # Fail configuration, filesystem and socket checks before moving a servo.
        server = create_server(config["socket_path"])
        socket_created = True
        selector.register(server, selectors.EVENT_READ, "listen")
        logger = CsvLog(config["log_dir"])
        context = multiprocessing.get_context("spawn")
        vision_queue = context.Queue(maxsize=1)
        status_queue = context.Queue(maxsize=1)
        camera_stop = context.Event()
        camera = context.Process(target=camera_worker,
                                 args=(config, vision_queue, camera_stop, mock, status_queue),
                                 name="camera-preview", daemon=True)
        camera.start()
        hardware = Hardware(config, mock=mock)
        hardware.apply(None if config["mode"] == "observe" else 0.0, 0.0)
        distance = DistanceReader(hardware, config)
        distance.start()
        print(f"Daemon {config['mode']} {'MOCK' if mock else 'HARDWARE'}; socket {config['socket_path']}; CSV {logger.path}", flush=True)
        started = time.monotonic()
        next_tick = next_observation = started
        last_applied = safety.tick(monotonic_ms())
        while not stopping.is_set():
            now = time.monotonic()
            if duration is not None and now - started >= duration:
                break
            # At most one bounded network read per event; no unbounded drain loop.
            for key, mask in selector.select(max(0, min(next_tick - now, 0.02))):
                if key.data == "listen":
                    try:
                        incoming, _ = server.accept()
                    except BlockingIOError:
                        continue
                    if client is not None:
                        incoming.close()
                        continue
                    incoming.setblocking(False)
                    client = incoming
                    framer = Framer()
                    outbound.clear()
                    safety.connect()
                    selector.register(client, selectors.EVENT_READ, "client")
                    next_observation = 0
                else:
                    if mask & selectors.EVENT_READ:
                        try:
                            data = client.recv(4096)
                            if not data:
                                close_client("disconnected")
                            else:
                                for command in framer.feed(data):
                                    safety.receive(command, monotonic_ms())
                        except BlockingIOError:
                            pass
                        except (OSError, ProtocolError) as exc:
                            close_client(str(exc) if isinstance(exc, ProtocolError) else "receive_error")
                    if client is not None and mask & selectors.EVENT_WRITE and outbound:
                        try:
                            count = client.send(outbound)
                            if count == 0:
                                close_client("send_error")
                            else:
                                del outbound[:count]
                        except BlockingIOError:
                            pass
                        except OSError:
                            close_client("send_error")
            now_ms = monotonic_ms()
            distance.drain(safety, now_ms)
            for _ in range(4):
                try:
                    safety.update_vision(vision_queue.get_nowait(), now_ms)
                except queue.Empty:
                    break
            now = time.monotonic()
            if now >= next_tick:
                last_applied = safety.tick(now_ms)
                try:
                    hardware.apply(last_applied.steering_deg, last_applied.motor)
                except Exception:
                    logger.record(safety, last_applied, now_ms, ok=False)
                    safety.stop("hardware_error")
                    raise
                logger.record(safety, last_applied, now_ms)
                next_tick = now + 1 / config["watchdog_hz"]
            if now >= next_observation:
                if client is not None:
                    observation = safety.observation(now_ms)
                    frame = encode_line(observation)
                    if len(outbound) + len(frame) > 4096:
                        close_client("send_backpressure")
                    else:
                        outbound.extend(frame)
                else:
                    observation = dict(safety.vision, **safety.distance, mode=safety.mode,
                                       armed=False, latched=safety.latched, fault=safety.fault,
                                       reason=last_applied.reason)
                status = dict(observation, actual_motor=last_applied.motor,
                              actual_steering_deg=last_applied.steering_deg,
                              state=last_applied.state, mock=mock)
                put_latest(status_queue, status)
                next_observation = now + 1 / config["observation_hz"]
            if client is not None:
                selector.modify(client, selectors.EVENT_READ | (selectors.EVENT_WRITE if outbound else 0), "client")
    except Exception as exc:
        error = exc
    finally:
        # Stop motors before joining any worker or touching potentially slow files.
        safety.stop("shutdown")
        if hardware is not None:
            try:
                shutdown = Applied(None, 0.0, "DISARMED", "shutdown")
                hardware.apply(None, 0.0)
                if logger is not None:
                    logger.record(safety, shutdown, monotonic_ms())
            except Exception as exc:
                error = error or exc
        close_client("shutdown")
        if server is not None:
            server.close()
        selector.close()
        if socket_created:
            try:
                Path(config["socket_path"]).unlink()
            except FileNotFoundError:
                pass
        if camera_stop is not None:
            camera_stop.set()
        if distance is not None:
            distance.close()
        if hardware is not None:
            try:
                hardware.close()
            except Exception as exc:
                error = error or exc
        if camera is not None:
            camera.join(timeout=2)
            if camera.is_alive():
                camera.terminate()
                camera.join(timeout=1)
        if logger is not None:
            logger.close()
        if error is not None:
            print(f"Daemon stopped: {error}", file=sys.stderr)
    return 1 if error else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config.json"))
    parser.add_argument("--mode", choices=("observe", "steering", "drive"))
    parser.add_argument("--socket", dest="socket_path")
    parser.add_argument("--log-dir")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--mock", action="store_true", help="use synthetic sensors and no hardware imports")
    parser.add_argument("--hardware-ready", action="store_true",
                        help="acknowledge secured car, saved calibration, and startup servo centring")
    parser.add_argument("--duration", type=float, help="exit safely after this many seconds")
    args = parser.parse_args(argv)
    if not args.mock and not args.hardware_ready:
        parser.error("real hardware initializes servos; prepare the secured car, then pass --hardware-ready")
    if args.duration is not None and (not finite_number(args.duration) or args.duration <= 0):
        parser.error("--duration must be a positive finite number")
    try:
        config = load_config(args.config, mode=args.mode, socket_path=args.socket_path,
                             log_dir=args.log_dir, no_preview=args.no_preview)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return run(config, mock=args.mock, duration=args.duration)


if __name__ == "__main__":
    raise SystemExit(main())
