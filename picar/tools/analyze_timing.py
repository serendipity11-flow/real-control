#!/usr/bin/env python3
"""Summarize recorded sample/command timing; does not interact with hardware."""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path
import statistics


def number(row, key):
    try:
        value = float(row[key])
        return value if math.isfinite(value) else None
    except (KeyError, ValueError, TypeError):
        return None


def summary(values):
    if not values:
        return {"samples": 0}
    ordered = sorted(values)
    return {"samples": len(values), "mean_ms": round(statistics.fmean(values), 3),
            "p95_ms": round(ordered[math.ceil(0.95 * len(ordered)) - 1], 3),
            "max_ms": round(ordered[-1], 3)}


def analyze(path, config):
    gaps, vision_ages, distance_ages = [], [], []
    sensor_gaps = {"vision": [], "distance": []}
    last_sensor = {}
    last_row = None
    rows = 0
    positive_motor_rows = 0
    non_drive_positive_rows = 0
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or [])
        controller = "action" in columns and "ts_ms" in columns
        for row in reader:
            now = number(row, "ts_ms" if controller else "monotonic_ms")
            if now is None:
                continue
            rows += 1
            session = row.get("session", "")
            if last_row is not None and session == last_row[0] and now >= last_row[1]:
                gaps.append(now - last_row[1])
            last_row = (session, now)
            for kind, ages in (("vision", vision_ages), ("distance", distance_ages)):
                age = number(row, kind + "_age_ms")
                sample_ts = number(row, kind + "_ts_ms")
                if age is None and sample_ts is not None:
                    age = now - sample_ts
                if sample_ts is None and age is not None:
                    sample_ts = now - age
                sequence = number(row, kind + "_seq")
                # Sequence zero denotes no completed sample, not a huge sensor age.
                if sequence is not None and sequence > 0:
                    if age is not None:
                        ages.append(age)
                    old = last_sensor.get(kind)
                    if old and old[0] == session and sequence > old[1] and sample_ts is not None:
                        if old[2] is not None and sample_ts >= old[2]:
                            sensor_gaps[kind].append(sample_ts - old[2])
                    if old is None or old[0] != session or sequence != old[1]:
                        last_sensor[kind] = (session, sequence, sample_ts)
            motor = number(row, "motor" if controller else "applied_motor")
            if motor is not None and motor > 0:
                positive_motor_rows += 1
                if row.get("mode") in ("observe", "steering"):
                    non_drive_positive_rows += 1
    result = {
        "file": str(path), "kind": "controller" if controller else "daemon",
        "rows": rows, "row_interval": summary(gaps),
        "vision_age": summary(vision_ages), "distance_age": summary(distance_ages),
        "observed_vision_sample_interval": summary(sensor_gaps["vision"]),
        "observed_distance_sample_interval": summary(sensor_gaps["distance"]),
        "positive_motor_rows": positive_motor_rows,
        "non_drive_positive_motor_rows": non_drive_positive_rows,
        "note": "CSV row/sample cadence is not measured physical stop latency; skipped samples can enlarge intervals.",
    }
    if gaps and statistics.fmean(gaps) > 0:
        result["mean_row_hz"] = round(1000 / statistics.fmean(gaps), 2)
    for kind, ages in (("vision", vision_ages), ("distance", distance_ages)):
        limit = config.get(kind + "_timeout_ms")
        if limit is not None:
            result[kind + "_age"]["configured_limit_ms"] = limit
            result[kind + "_age"]["rows_over_limit"] = sum(age > limit for age in ages)
    if controller and "command_timeout_ms" in config:
        limit = config["command_timeout_ms"]
        result["row_interval"]["command_timeout_ms"] = limit
        result["row_interval"]["gaps_over_command_timeout"] = sum(gap > limit for gap in gaps)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="CSV paths or quoted glob patterns")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    paths = sorted({Path(name) for pattern in args.paths for name in glob.glob(pattern)})
    if not paths:
        parser.error("no CSV files matched")
    for path in paths:
        print(json.dumps(analyze(path, config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
