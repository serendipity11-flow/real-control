#!/usr/bin/env python3
"""Preview a geometric bypass from explicit dimensions. Never controls hardware."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from html import escape
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from trajectory_planner import (  # noqa: E402
    Obstacle, Pose, VehicleGeometry, footprint_corners, plan_bypass,
)


def svg_preview(vehicle, obstacle, plan, label, error=None):
    """A standalone drawing in the planner's rear-axle coordinate frame."""
    start = Pose(0.0, 0.0, 0.0)
    poses = plan.poses if plan is not None else (start,)
    world = [point for pose in poses for point in footprint_corners(vehicle, pose)]
    world += [(obstacle.x_min_cm, obstacle.y_min_cm),
              (obstacle.x_max_cm, obstacle.y_max_cm)]
    margin = plan.clearance_cm if plan is not None else 0.0
    x0 = min(x for x, _ in world) - margin - 12
    x1 = max(x for x, _ in world) + margin + 12
    y0 = min(y for _, y in world) - margin - 12
    y1 = max(y for _, y in world) + margin + 12
    scale = min(620 / (x1 - x0), 540 / (y1 - y0))
    plot_left, plot_top = 55.0, 100.0

    def pixel(x, y):
        return plot_left + (y - y0) * scale, plot_top + (x1 - x) * scale

    def points(values):
        return " ".join(f"{a:.2f},{b:.2f}" for a, b in (pixel(x, y) for x, y in values))

    def box(xmin, xmax, ymin, ymax, style):
        a, b = pixel(xmax, ymin)
        return (f'<rect x="{a:.2f}" y="{b:.2f}" width="{(ymax-ymin)*scale:.2f}" '
                f'height="{(xmax-xmin)*scale:.2f}" {style}/>')

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="850" viewBox="0 0 1000 850">',
        '<rect width="1000" height="850" fill="#f5f7fb"/>',
        '<g font-family="Arial, sans-serif" fill="#16283f">',
        '<text x="35" y="38" font-size="25" font-weight="bold">Planned obstacle bypass</text>',
        '<text x="35" y="66" font-size="15">Geometry preview only — no motor control or measured vehicle pose</text>',
    ]
    # Forward is up; the requested right-hand offset is right on the drawing.
    ax, ay = pixel(0, 0)
    parts.append(f'<path d="M {ax:.2f} {plot_top:.2f} V {plot_top+(x1-x0)*scale:.2f}" '
                 'stroke="#bbc5d3" stroke-dasharray="5 5" fill="none"/>')
    parts.append(box(obstacle.x_min_cm - margin, obstacle.x_max_cm + margin,
                     obstacle.y_min_cm - margin, obstacle.y_max_cm + margin,
                     'fill="#faece7" stroke="#c87d65" stroke-dasharray="5 4"'))
    parts.append(box(obstacle.x_min_cm, obstacle.x_max_cm, obstacle.y_min_cm, obstacle.y_max_cm,
                     'fill="#565f6c" stroke="#303c4b"'))
    ox, oy = pixel((obstacle.x_min_cm + obstacle.x_max_cm) / 2,
                   (obstacle.y_min_cm + obstacle.y_max_cm) / 2)
    parts.append(f'<text x="{ox:.2f}" y="{oy:.2f}" text-anchor="middle" fill="white" '
                 'font-size="12">Obstacle</text>')
    if plan is not None:
        interval = max(1, len(poses) // 14)
        for pose in poses[::interval]:
            parts.append(f'<polygon points="{points(footprint_corners(vehicle, pose))}" '
                         'fill="#4d84bd" fill-opacity="0.05" stroke="#9ab5d0" stroke-width="1"/>')
        parts.append(f'<polyline points="{points((p.x_cm, p.y_cm) for p in poses)}" '
                     'fill="none" stroke="#175db3" stroke-width="3"/>')
        parts.append(f'<polygon points="{points(footprint_corners(vehicle, poses[-1]))}" '
                     'fill="#33856d" fill-opacity="0.25" stroke="#28785d" stroke-width="2"/>')
    parts.append(f'<polygon points="{points(footprint_corners(vehicle, start))}" '
                 'fill="#175db3" fill-opacity="0.2" stroke="#175db3" stroke-width="2"/>')
    parts.append(f'<circle cx="{ax:.2f}" cy="{ay:.2f}" r="3" fill="#175db3"/>')
    parts.append(f'<text x="{ax:.2f}" y="{ay+32:.2f}" text-anchor="middle" font-size="12">Start / rear axle</text>')

    text_x, text_y = 650, 130
    lines = [("Forward ↑   Right →", True), ("Units: centimetres", False)]
    if plan is not None:
        lines += [("Clear under the supplied model", True),
                  (f"Lateral offset: {plan.lateral_offset_cm:.2f} cm", False),
                  (f"Peak heading: {math.degrees(plan.max_heading_rad):.2f}°", False),
                  (f"Final heading: {math.degrees(plan.poses[-1].heading_rad):.3f}°", False),
                  (f"Requested clearance: {plan.clearance_cm:g} cm", False)]
        for segment in plan.segments:
            lines += [(segment.kind.replace("_", " ").capitalize(), True),
                      (f"Travel {segment.length_cm:.2f} cm", False)]
        lines += [("No timed diagonal extension", True),
                  ("Arcs restore the original heading.", False),
                  ("Straight travel then passes the obstacle.", False),
                  ("Blue outlines: sampled car footprints", False),
                  ("Dashed area: requested obstacle margin", False)]
    else:
        lines += [("PLAN REJECTED", True), (str(error), False)]
    for line, bold in lines:
        parts.append(f'<text x="{text_x}" y="{text_y}" font-size="14" '
                     f'font-weight="{"bold" if bold else "normal"}">{escape(line)}</text>')
        text_y += 27
    parts += [f'<text x="35" y="780" font-size="14" font-weight="bold">{escape(label)}</text>',
              '<text x="35" y="805" font-size="13">Actual driving also needs measured motion, steering response and stopping uncertainty.</text>',
              '<text x="35" y="826" font-size="13">The drawing is not evidence of physical clearance. The existing sonar stop remains necessary.</text>',
              '</g></svg>']
    return "\n".join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="JSON with explicit vehicle and obstacle geometry")
    parser.add_argument("--json", dest="json_path", type=Path)
    parser.add_argument("--svg", type=Path, help="write a standalone geometry drawing")
    args = parser.parse_args(argv)
    plan = None
    vehicle = obstacle = None
    label = "Unverified input geometry"
    try:
        def reject_constant(value):
            raise ValueError(f"nonfinite JSON number: {value}")

        scene = json.loads(args.scene.read_text(encoding="utf-8"), parse_constant=reject_constant)
        source = scene["geometry_source"]
        if not isinstance(source, str) or not source.strip() or len(source) > 180:
            raise ValueError("geometry_source must describe the input provenance (1–180 characters)")
        label = source
        vehicle = VehicleGeometry(**scene["vehicle"])
        obstacle = Obstacle(**scene["obstacle"])
        plan = plan_bypass(vehicle, obstacle, scene["side"], scene["clearance_cm"],
                           scene["max_heading_deg"], scene["sample_step_cm"])
        payload = dict(status="geometrically_clear_under_model", hardware_execution=False,
                       geometry_source=label, scene=scene, plan=asdict(plan))
        error = None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        error = str(exc)
        payload = dict(status="rejected", hardware_execution=False,
                       geometry_source=label, error=error)
    if args.json_path:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.svg:
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        if plan is not None:
            drawing = svg_preview(vehicle, obstacle, plan, label, error)
        else:
            drawing = ('<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="120">'
                       '<rect width="100%" height="100%" fill="#f5f7fb"/>'
                       f'<text x="20" y="50" font-family="Arial" fill="#902b2b">Plan rejected: {escape(error or "invalid geometry")}</text></svg>')
        args.svg.write_text(drawing + "\n", encoding="utf-8")
    summary = {key: payload[key] for key in ("status", "hardware_execution", "geometry_source")}
    if plan is not None:
        summary.update(lateral_offset_cm=plan.lateral_offset_cm,
                       max_heading_deg=math.degrees(plan.max_heading_rad),
                       segments=[dict(kind=s.kind, length_cm=s.length_cm,
                                      curvature_per_cm=s.curvature_per_cm) for s in plan.segments])
    else:
        summary["error"] = error
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if plan is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
