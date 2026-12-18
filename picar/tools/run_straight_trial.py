#!/usr/bin/env python3
"""Run one 20 cm probe with a separate, bounded hardware safety daemon."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request

from straight_probe import ROOT, StraightProbe, run_client, validate_trial
from configuration import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true")
    mode.add_argument("--hardware-ready", action="store_true")
    parser.add_argument("--balance-left", action="store_true",
                        help="diagnostic only: reduce left rear PWM for this trial")
    parser.add_argument("--left-pwm-reduction", type=int, choices=(1, 2), default=1,
                        help="left PWM reduction in percentage points; default 1, requires --balance-left for 2")
    parser.add_argument("--timed-ms", type=float,
                        help="supervised timed trial, 100..1600 ms; does not use sonar as a travel estimate")
    args = parser.parse_args()
    if args.left_pwm_reduction != 1 and not args.balance_left:
        parser.error("--left-pwm-reduction 2 requires --balance-left")
    try:
        StraightProbe(timed_motion_ms=args.timed_ms)
    except ValueError as exc:
        parser.error(str(exc))
    directory = Path(tempfile.mkdtemp(prefix="straight-20cm-", dir=ROOT / "logs"))
    print(f"Evidence: {directory}", flush=True)
    config = load_config(str(ROOT / "avoidance.json"))
    config.update(camera_pan_enabled=False, avoid_restore_heading=False, avoid_counter_probe=False,
                  avoid_trial_timeout_ms=2000.0, avoid_cruise_motor=8.0, avoid_turn_motor=8.0,
                  avoid_motor_limit=8.0, motor_limit=8.0, motor_forward=8.0,
                  log_dir=str(directory), preview_host="127.0.0.1", preview_port=8080)
    if args.balance_left:
        config["trial_left_pwm_reduction"] = args.left_pwm_reduction
    validate_trial(config)
    process = None
    exit_code = 1
    with tempfile.TemporaryDirectory(prefix="picar-straight-") as socket_directory:
        config["socket_path"] = str(Path(socket_directory) / "control.sock")
        config_path = directory / "config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        calibration = Path("/opt/picar-x/picar-x.conf")
        # Record the known vendor calibration if present, without importing hardware.
        calibration_before = hashlib.sha256(calibration.read_bytes()).hexdigest() if calibration.exists() else None
        if not args.mock:
            power = subprocess.check_output(["vcgencmd", "get_throttled"], text=True).strip()
            (directory / "power-before.txt").write_text(power + "\n")
            if power != "throttled=0x0":
                raise RuntimeError(f"Power check failed before startup: {power}")
        try:
            with (directory / "daemon.txt").open("w") as daemon_output:
                daemon_path = (ROOT / "tools" / "balance_trial_daemon.py" if args.balance_left
                               else ROOT / "python" / "avoid_daemon.py")
                (directory / "trial-kind.json").write_text(json.dumps(dict(
                    balance_left=args.balance_left,
                    left_pwm_reduction_points=args.left_pwm_reduction if args.balance_left else 0,
                    control_mode="timed" if args.timed_ms is not None else "sonar",
                    timed_motion_limit_ms=args.timed_ms)))
                command = [sys.executable, str(daemon_path),
                           "--config", str(config_path), "--side", "left", "--duration", "30",
                           "--mock" if args.mock else "--hardware-ready"]
                process = subprocess.Popen(command, stdout=daemon_output, stderr=subprocess.STDOUT)
                deadline = time.monotonic() + 18
                while True:
                    if process.poll() is not None:
                        raise RuntimeError("Safety daemon exited before the trial; see daemon.txt")
                    if args.mock and Path(config["socket_path"]).exists():
                        # Synthetic camera deliberately exposes no HTTP server.
                        time.sleep(0.5)
                        break
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:8080/status", timeout=0.3) as response:
                            status = json.load(response)
                        now_ms = time.monotonic_ns() / 1_000_000
                        if (status.get("mock") is args.mock and not status.get("armed")
                                and status.get("actual_motor") == 0
                                and status.get("distance_valid") is True
                                and 80 <= status.get("distance_cm", 0) <= 250
                                and -5 <= now_ms - status.get("distance_ts_ms", 0) < 200
                                and Path(config["socket_path"]).exists()):
                            (directory / "status-before.json").write_text(json.dumps(status, indent=2))
                            with urllib.request.urlopen("http://127.0.0.1:8080/frame.jpg", timeout=0.5) as response:
                                (directory / "before.jpg").write_bytes(response.read())
                            break
                    except (OSError, ValueError):
                        pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Fresh stationary camera/sonar status was not available")
                    time.sleep(0.1)
                probe = run_client(config, directory / "result.json", timed_motion_ms=args.timed_ms)
                exit_code = 0 if probe.reason in ("straight_distance_reached", "straight_time_complete") else 2
                if not args.mock:
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:8080/frame.jpg", timeout=0.5) as response:
                            (directory / "after.jpg").write_bytes(response.read())
                    except OSError:
                        pass
        finally:
            # The client socket is already closed. SIGTERM runs daemon motor stop
            # and pan PWM cleanup before camera/log workers are joined.
            if process is not None:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=8)
            if not args.mock:
                power = subprocess.check_output(["vcgencmd", "get_throttled"], text=True).strip()
                (directory / "power-after.txt").write_text(power + "\n")
                calibration_after = hashlib.sha256(calibration.read_bytes()).hexdigest() if calibration.exists() else None
                (directory / "cleanup.json").write_text(json.dumps(dict(
                    daemon_exit_code=process.returncode if process else None,
                    calibration_before=calibration_before, calibration_after=calibration_after,
                    power=power, camera_pan_enabled=config["camera_pan_enabled"]), indent=2))
                print(f"After trial: {power}; daemon exit {process.returncode if process else None}", flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
