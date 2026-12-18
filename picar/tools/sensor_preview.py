#!/usr/bin/env python3
"""Camera/ultrasonic diagnostic without initializing any car actuators.

This tool does not stop, arm or control motors. Stop other camera/controller
processes first. It never constructs Picarx or calls servo, PWM or HAT-reset APIs.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import multiprocessing
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "python"))

from configuration import load_config
from protocol import finite_number
from vision import camera_worker, latest_put


CSV_FIELDS = [
    "monotonic_ms", "session", "vision_seq", "vision_ts_ms", "vision_age_ms",
    "width", "height", "target_valid", "target_x", "area",
    "distance_seq", "distance_ts_ms", "distance_age_ms", "distance_valid",
    "distance_cm", "mode", "state", "reason", "actuators_initialized",
]


def monotonic_ms():
    return time.monotonic_ns() / 1_000_000


def run(config, duration, csv_path):
    # Import only inside the actual diagnostic run, never for --help or import.
    # The installed robot_hat Pin/Ultrasonic API was inspected before deployment.
    from robot_hat import Pin, Ultrasonic

    stopping = threading.Event()
    for signal_name in ("SIGINT", "SIGTERM"):
        signal.signal(getattr(signal, signal_name), lambda _signum, _frame: stopping.set())
    context = multiprocessing.get_context("spawn")
    observations = context.Queue(maxsize=1)
    statuses = context.Queue(maxsize=1)
    camera_stop = context.Event()
    camera = sonar = trigger = echo = None
    latest = dict(vision_seq=0, vision_ts_ms=0.0, width=config["camera_width"],
                  height=config["camera_height"], target_valid=False,
                  target_x=0.0, area=0.0)
    error = None
    try:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
            writer.writeheader()
            stream.flush()
            # These are the ultrasonic sensor's trigger/echo pins only.
            trigger = Pin("D2")
            echo = Pin("D3", mode=Pin.IN, pull=Pin.PULL_DOWN)
            sonar = Ultrasonic(trigger, echo)
            camera = context.Process(target=camera_worker,
                                     args=(config, observations, camera_stop, False, statuses),
                                     name="sensor-camera-preview", daemon=True)
            camera.start()
            print("Sensor preview only: no actuator initialization or motor commands.", flush=True)
            print(f"CSV: {csv_path}", flush=True)
            if config["preview_port"]:
                print(f"Browser preview uses port {config['preview_port']} on the Pi's LAN address.", flush=True)
            started = time.monotonic()
            next_report = started
            distance_seq = 0
            session = f"sensor-preview-{os.getpid()}"
            while not stopping.is_set() and time.monotonic() - started < duration:
                read_start = monotonic_ms()
                distance_seq += 1
                try:
                    raw_distance = sonar.read(times=1)
                except Exception:
                    raw_distance = None
                now_ms = monotonic_ms()
                distance_valid = (finite_number(raw_distance)
                                  and config["distance_min_cm"] <= raw_distance <= config["distance_max_cm"]
                                  and now_ms - read_start <= config["distance_timeout_ms"])
                distance_cm = float(raw_distance) if distance_valid else 0.0
                # Queue length is one: bound work even if capture is much faster.
                try:
                    latest = observations.get_nowait()
                except queue.Empty:
                    pass
                vision_age = now_ms - latest["vision_ts_ms"]
                vision_fresh = (latest["vision_seq"] > 0
                                and -5 <= vision_age <= config["vision_timeout_ms"])
                row = dict(
                    monotonic_ms=round(now_ms, 3), session=session, **latest,
                    vision_age_ms=round(vision_age, 3), distance_seq=distance_seq,
                    distance_ts_ms=read_start, distance_age_ms=round(now_ms - read_start, 3),
                    distance_valid=bool(distance_valid), distance_cm=distance_cm,
                    mode="sensor_preview", state="SENSORS_ONLY",
                    reason="no_actuator_init", actuators_initialized=False,
                )
                row["target_valid"] = bool(latest["target_valid"] and vision_fresh)
                writer.writerow(row)
                # Reuse the annotated preview; there is no controller socket.
                latest_put(statuses, row)
                if time.monotonic() >= next_report:
                    distance_text = f"{distance_cm:.1f} cm" if distance_valid else "INVALID"
                    if not vision_fresh:
                        target_text = "camera unavailable/stale"
                    elif row["target_valid"]:
                        target_text = f"target x={latest['target_x']:.1f}/{latest['width']}"
                    else:
                        target_text = "target not detected"
                    print(f"distance={distance_text}; {target_text}; no actuator initialization", flush=True)
                    stream.flush()
                    next_report = time.monotonic() + 1.0
                elapsed = (monotonic_ms() - read_start) / 1000
                stopping.wait(max(0.0, min(1.0 / 15.0 - elapsed,
                                          duration - (time.monotonic() - started))))
    except Exception as exc:
        error = exc
    finally:
        camera_stop.set()
        if sonar is not None:
            try:
                sonar.close()
            except Exception as exc:
                error = error or exc
        else:
            for pin in (echo, trigger):
                if pin is not None:
                    try:
                        pin.close()
                    except Exception as exc:
                        error = error or exc
        if camera is not None and camera.pid is not None:
            camera.join(timeout=2)
            if camera.is_alive():
                camera.terminate()
                camera.join(timeout=1)
        for destination in (observations, statuses):
            destination.cancel_join_thread()
            destination.close()
    if error is not None:
        print(f"Sensor preview stopped: {error}", file=sys.stderr)
        return 1
    print("Sensor preview finished; no actuator commands were issued.", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "config.json")
    parser.add_argument("--duration", type=float, default=120.0,
                        help="diagnostic duration in seconds (default: 120)")
    parser.add_argument("--csv", type=Path,
                        help="new CSV file; defaults to this project's logs/sensors-TIME-PID.csv")
    args = parser.parse_args(argv)
    if not finite_number(args.duration) or args.duration <= 0:
        parser.error("--duration must be positive and finite")
    try:
        config = load_config(args.config, mode="observe")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    csv_path = args.csv or PROJECT / "logs" / f"sensors-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.csv"
    return run(config, args.duration, csv_path)


if __name__ == "__main__":
    raise SystemExit(main())
