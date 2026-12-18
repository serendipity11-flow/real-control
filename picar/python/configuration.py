"""Load one shared JSON configuration, rejecting unsafe or ambiguous settings."""
import json
from pathlib import PurePosixPath

from protocol import finite_number


def load_config(path, *, mode=None, socket_path=None, log_dir=None, no_preview=False):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate configuration key: " + key)
            result[key] = value
        return result
    with open(path, encoding="utf-8") as stream:
        config = json.load(stream, object_pairs_hook=unique)
    if not isinstance(config, dict):
        raise ValueError("configuration must be an object")
    if mode is not None:
        config["mode"] = mode
    if socket_path is not None:
        config["socket_path"] = socket_path
    if log_dir is not None:
        config["log_dir"] = log_dir
    if no_preview:
        config["preview_port"] = 0
    if config.get("mode") not in ("observe", "steering", "drive"):
        raise ValueError("mode must be observe, steering, or drive")
    config.setdefault("target_shape", "rectangle")
    if config["target_shape"] not in ("rectangle", "round", "any"):
        raise ValueError("target_shape must be rectangle, round, or any")
    config.setdefault("camera_pan_enabled", False)
    if type(config["camera_pan_enabled"]) is not bool:
        raise ValueError("camera_pan_enabled must be a boolean")
    numeric_ranges = {
        "stop_distance_cm": (1, 10000), "slow_distance_cm": (1, 10000),
        "distance_min_cm": (0.1, 10000), "distance_max_cm": (1, 10000),
        "motor_forward": (0, 100), "motor_limit": (0, 100),
        "steering_kp": (0, 180), "steering_sign": (-1, 1),
        "steering_limit_deg": (0, 30), "steering_smoothing": (0, 1),
        "max_target_error": (0, 1), "command_timeout_ms": (50, 1000),
        "vision_timeout_ms": (50, 1000), "distance_timeout_ms": (50, 1000),
        "observation_timeout_ms": (25, 1000), "observation_hz": (1, 100),
        "watchdog_hz": (10, 200), "distance_hz": (1, 30),
        "camera_fps": (1, 60), "camera_pan_deg": (-35, 35),
        "camera_tilt_deg": (-35, 35), "min_area_px": (1, 100000000),
        "min_fill_ratio": (0, 1), "min_aspect_ratio": (0.01, 100),
        "max_aspect_ratio": (0.01, 100), "preview_fps": (0.1, 30),
    }
    for name, (lower, upper) in numeric_ranges.items():
        value = config.get(name)
        if not finite_number(value) or not lower <= value <= upper:
            raise ValueError(f"{name} must be finite in [{lower}, {upper}]")
    for name, lower, upper in (("camera_width", 64, 4096), ("camera_height", 64, 4096),
                               ("required_detections", 1, 1000), ("preview_port", 0, 65535)):
        value = config.get(name)
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
    if config["steering_sign"] not in (-1, 1):
        raise ValueError("steering_sign must be -1 or 1")
    for name in ("motor_limit", "steering_limit_deg", "steering_smoothing", "max_target_error"):
        if config[name] <= 0:
            raise ValueError(name + " must be positive")
    if not (config["distance_min_cm"] < config["stop_distance_cm"]
            < config["slow_distance_cm"] <= config["distance_max_cm"]):
        raise ValueError("distance thresholds must satisfy min < stop < slow <= max")
    if config["motor_forward"] > config["motor_limit"]:
        raise ValueError("motor_forward exceeds motor_limit")
    if config["min_aspect_ratio"] > config["max_aspect_ratio"]:
        raise ValueError("min_aspect_ratio exceeds max_aspect_ratio")
    if config["min_area_px"] > config["camera_width"] * config["camera_height"]:
        raise ValueError("min_area_px exceeds image area")
    for name in ("socket_path", "log_dir", "preview_host", "target_color"):
        if not isinstance(config.get(name), str) or not config[name] or "\0" in config[name]:
            raise ValueError(name + " must be a nonempty string")
    if not PurePosixPath(config["socket_path"]).is_absolute() or len(config["socket_path"].encode("utf-8")) >= 108:
        raise ValueError("socket_path must be an absolute Linux path shorter than 108 bytes")
    ranges = config.get("hsv_ranges")
    if not isinstance(ranges, list) or not 1 <= len(ranges) <= 8:
        raise ValueError("hsv_ranges must contain 1 to 8 ranges")
    for bounds in ranges:
        if not isinstance(bounds, list) or len(bounds) != 6 or any(type(x) is not int for x in bounds):
            raise ValueError("HSV ranges are [low_h,low_s,low_v,high_h,high_s,high_v]")
        for index, maximum in enumerate((179, 255, 255)):
            if not 0 <= bounds[index] <= bounds[index + 3] <= maximum:
                raise ValueError("invalid HSV range")
    return config
