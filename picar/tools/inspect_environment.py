#!/usr/bin/env python3
"""Read-only Pi inventory. Never imports hardware modules or creates devices.

Run with the SAME Python interpreter/user that will run the daemon. JSON is sent
to stdout; redirect it inside this project if you want to save the report.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys


MODULES = ("picarx", "robot_hat", "picamera2", "cv2", "numpy", "vilib")
CALIBRATION_KEYS = {
    "picarx_dir_servo", "picarx_cam_pan_servo", "picarx_cam_tilt_servo",
    "picarx_cam1_servo", "picarx_cam2_servo", "picarx_dir_motor",
    "picarx_speed_motor", "picarx_grayscale_reference",
}
INTERESTING_METHODS = {
    "__init__", "set_dir_servo_angle", "dir_servo_angle_calibration",
    "set_cam_pan_angle", "set_cam_tilt_angle", "cam_pan_servo_calibrate",
    "cam_tilt_servo_calibrate", "set_camera_servo1_angle",
    "set_camera_servo2_angle", "set_motor_speed", "forward", "backward",
    "stop", "read", "read_distance", "get_distance", "reset_mcu",
    "get", "set", "write", "capture_array", "capture_request",
    "create_video_configuration", "configure", "start", "close",
    "angle", "pulse_width", "pulse_width_percent",
}
MAX_SOURCE_BYTES = 512 * 1024


def command(argv: list[str]) -> dict:
    try:
        result = subprocess.run(argv, capture_output=True, text=True,
                                timeout=8, check=False)
        return {"exit_code": result.returncode,
                "stdout": result.stdout.strip()[:12000],
                "stderr": result.stderr.strip()[:2000]}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    # Parameter names only: defaults can contain unrelated private settings.
    args = [arg.arg for arg in node.args.posonlyargs + node.args.args]
    if node.args.vararg:
        args.append("*" + node.args.vararg.arg)
    elif node.args.kwonlyargs:
        args.append("*")
    args += [arg.arg for arg in node.args.kwonlyargs]
    if node.args.kwarg:
        args.append("**" + node.args.kwarg.arg)
    return node.name + "(" + ", ".join(args) + ")"


def inspect_source(path: Path) -> dict:
    result: dict = {"path": str(path)}
    try:
        if path.stat().st_size > MAX_SOURCE_BYTES:
            return {**result, "skipped": "source exceeds size bound"}
        data = path.read_bytes()
        tree = ast.parse(data, filename=str(path))
        result["sha256"] = hashlib.sha256(data).hexdigest()
        methods = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for member in node.body:
                    if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if member.name in INTERESTING_METHODS:
                            methods.append(node.name + "." + signature(member))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name == "reset_mcu":
                    methods.append(signature(node))
        result["selected_api"] = sorted(set(methods))
        literals = {node.value for node in ast.walk(tree)
                    if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        result["calibration_keys_in_source"] = sorted(literals & CALIBRATION_KEYS)
        result["calibration_paths_in_source"] = sorted(
            value for value in literals
            if len(value) < 300 and value.startswith("/")
            and "picar" in Path(value).name.lower()
            and Path(value).suffix in {".conf", ".json", ".ini"})
        result["reset_calls_present"] = any(
            isinstance(node, ast.Call)
            and ((isinstance(node.func, ast.Name) and node.func.id == "reset_mcu")
                 or (isinstance(node.func, ast.Attribute) and node.func.attr == "reset_mcu"))
            for node in ast.walk(tree))
    except (OSError, SyntaxError, ValueError) as error:
        result["error"] = str(error)
    return result


def module_inventory() -> tuple[dict, set[Path]]:
    inventory = {}
    calibration_paths: set[Path] = set()
    for name in MODULES:
        # Top-level find_spec searches locations without importing the module.
        # Never call find_spec('picarx.picarx'): that imports the parent package.
        try:
            spec = importlib.util.find_spec(name)
            if spec is None:
                inventory[name] = {"available": False}
                continue
            item: dict = {"available": True, "origin": spec.origin,
                          "package_dirs": list(spec.submodule_search_locations or ())}
            try:
                item["distribution_version"] = importlib.metadata.version(name.replace("_", "-"))
            except importlib.metadata.PackageNotFoundError:
                item["distribution_version"] = "not recorded by package metadata"
            if name in {"picarx", "robot_hat", "picamera2"}:
                candidates: set[Path] = set()
                if spec.origin and spec.origin.endswith(".py"):
                    candidates.add(Path(spec.origin))
                for directory in spec.submodule_search_locations or ():
                    root = Path(directory)
                    # Inspect only directly contained Python source, never import it.
                    candidates.update(sorted(root.glob("*.py"))[:60])
                item["sources"] = [inspect_source(path) for path in sorted(candidates)]
                for source in item["sources"]:
                    calibration_paths.update(Path(value) for value in
                                             source.get("calibration_paths_in_source", ()))
            inventory[name] = item
        except (ImportError, AttributeError, ValueError, OSError) as error:
            inventory[name] = {"available": False, "error": str(error)}
    return inventory, calibration_paths


def numeric_value(value: str):
    """Allow only short numeric scalars/lists, never arbitrary configuration text."""
    if len(value) > 256:
        return "present; oversized value omitted"
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return "present; nonnumeric value omitted"
    def safe(item):
        try:
            return type(item) in (int, float) and math.isfinite(item)
        except OverflowError:
            return False
    if safe(parsed):
        return parsed
    if isinstance(parsed, (list, tuple)) and len(parsed) <= 16 and all(safe(x) for x in parsed):
        return list(parsed)
    return "present; nonnumeric value omitted"


def inspect_calibration(path: Path) -> dict:
    result: dict = {"path": str(path)}
    try:
        result["exists"] = path.is_file()
        if not result["exists"]:
            return result
        stat = path.stat()
        result.update(size_bytes=stat.st_size, mode=oct(stat.st_mode & 0o777),
                      writable_by_current_user=os.access(path, os.W_OK))
        if stat.st_size > 65536:
            result["skipped"] = "calibration file exceeds size bound"
            return result
        data = path.read_bytes()
        result["sha256"] = hashlib.sha256(data).hexdigest()
        selected = {}
        for line in data.decode("utf-8", errors="replace").splitlines():
            match = re.match(r"\s*([A-Za-z0-9_]+)\s*[:=]\s*(.*?)\s*(?:#.*)?$", line)
            if match and match.group(1) in CALIBRATION_KEYS:
                selected[match.group(1)] = numeric_value(match.group(2))
        result["selected_offsets"] = selected
        result["note"] = "Presence does not establish correct physical calibration. No values changed."
    except OSError as error:
        result["error"] = str(error)
    return result


def discover_projects(home: Path) -> list[Path]:
    """Bound discovery to home and common source folders, no broad home crawl."""
    results: set[Path] = set()
    parents = [home, home / "Projects", home / "projects", home / "src",
               home / "Downloads", home / "SunFounder", Path("/opt")]
    for parent in parents:
        try:
            entries = sorted(parent.iterdir())[:500]
        except OSError:
            continue
        for path in entries:
            if path.is_dir() and not path.is_symlink() and any(
                    name in path.name.lower() for name in ("picar", "robot-hat", "robot_hat", "vilib")):
                results.add(path)
    return sorted(results)


def project_examples(root: Path) -> dict:
    files = []
    # Exactly these directories and at most one nested directory, 100 results.
    for name in ("example", "examples", "tests"):
        folder = root / name
        try:
            for path in sorted(folder.glob("*.py")) + sorted(folder.glob("*/*.py")):
                if len(files) >= 100:
                    break
                files.append(str(path))
        except OSError:
            pass
    return {"root": str(root), "example_files": files,
            "note": "Listed only; no example has been run."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, action="append", default=[],
                        help="Additional known calibration path to inspect (repeatable)")
    args = parser.parse_args()
    report: dict = {
        "inspection": "read-only; hardware modules not imported; no devices initialized",
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine(), "python": platform.python_version(),
                     "python_executable": sys.executable,
                     "python_pointer_bits": struct.calcsize("P") * 8},
    }
    if hasattr(os, "geteuid"):
        report["platform"]["effective_uid"] = os.geteuid()
        report["platform"]["group_ids"] = os.getgroups()
    try:
        report["os_release"] = {key: value for key, value in platform.freedesktop_os_release().items()
                                if key in {"PRETTY_NAME", "ID", "ID_LIKE", "VERSION_ID", "VERSION_CODENAME"}}
    except (OSError, AttributeError):
        report["os_release"] = "not available (run on Raspberry Pi Linux for final inventory)"
    model_path = Path("/proc/device-tree/model")
    if model_path.exists():
        report["board_model"] = model_path.read_bytes()[:256].decode(errors="replace").rstrip("\x00")
    if shutil.which("dpkg-query"):
        report["debian_packages"] = command([
            "dpkg-query", "-W", "-f=${binary:Package}\t${Version}\n",
            "python3-opencv", "python3-picamera2", "python3-numpy", "rpicam-apps",
            "libcamera-apps", "i2c-tools", "cmake", "g++", "nlohmann-json3-dev"])
    report["executables"] = {name: shutil.which(name) for name in
                             ("rpicam-hello", "libcamera-hello", "cmake", "g++", "i2cdetect")}
    modules, calibration_paths = module_inventory()
    report["python_modules"] = modules
    projects = discover_projects(Path.home())
    report["source_projects"] = [project_examples(root) for root in projects]
    calibration_paths.update(args.calibration)
    calibration_paths.update((Path("/opt/picar-x/picar-x.conf"),
                              Path.home() / ".config/picar-x/picar-x.conf"))
    for root in projects:
        calibration_paths.add(root / "picar-x.conf")
    report["calibration"] = [inspect_calibration(path) for path in sorted(calibration_paths)]
    devices = []
    for pattern in ("i2c-*", "video*", "media*"):
        for path in sorted(Path("/dev").glob(pattern))[:20]:
            devices.append({"path": str(path), "readable": os.access(path, os.R_OK),
                            "writable": os.access(path, os.W_OK)})
    report["device_permissions"] = devices
    report["pending_physical_checks"] = [
        "Installed API review against hardware.py, camera operation and real frame timing",
        "Saved calibration correctness, steering sign, ultrasonic errors and update timing",
        "Motor command direction and magnitude, coast distance, watchdog stop latency",
    ]
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
