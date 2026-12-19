"""Render an ORFS sky130 GDS layout to PNG with a small built-in GDSII reader (numpy + matplotlib only).

    python analysis/plot_layout.py <6_final.gds> <out.png> [title]

Draws the whole die and a zoom on the centre: diffusion, poly, local interconnect and metals 1-5,
from the bottom up, each semi-transparent so the layer stack stays visible.
"""
import struct
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch

# sky130 drawing layers (layer, datatype) -> (name, colour), bottom to top
LAYERS = [((64, 20), "n-well", "#d9d9d9"), ((65, 20), "diffusion", "#2ca02c"), ((66, 20), "poly", "#d62728"),
          ((67, 20), "local interconnect (li1)", "#9467bd"), ((68, 20), "metal 1", "#1f77b4"),
          ((69, 20), "metal 2", "#ff7f0e"), ((70, 20), "metal 3", "#17becf"), ((71, 20), "metal 4", "#e377c2"),
          ((72, 20), "metal 5", "#8c564b")]
WANTED = {k for k, _, _ in LAYERS}


def gds_real(b):
    sign = -1.0 if b[0] & 0x80 else 1.0
    exp = (b[0] & 0x7F) - 64
    mant = int.from_bytes(b[1:8], "big") / 2.0 ** 56
    return sign * mant * 16.0 ** exp


def read_gds(path):
    """Return (cells, unit_um). cells: name -> {'polys': [(layer, Nx2 array)], 'refs': [(sname, xy, mag, angle, reflect)]}"""
    data = open(path, "rb").read()
    cells, cur, el, i, unit_um = {}, None, None, 0, 1e-3
    while i < len(data):
        n, rt, dt = struct.unpack(">HBB", data[i:i + 4])
        body = data[i + 4:i + n]
        i += n
        if n == 0:
            break
        if rt == 0x03:  # UNITS: user units per db unit, metres per db unit
            unit_um = gds_real(body[8:16]) * 1e6
        elif rt == 0x06:  # STRNAME
            cur = cells.setdefault(body.rstrip(b"\0").decode(), {"polys": [], "refs": []})
        elif rt in (0x08, 0x09):  # BOUNDARY, PATH
            el = {"kind": "poly" if rt == 0x08 else "path", "width": 0}
        elif rt in (0x0A, 0x0B):  # SREF, AREF
            el = {"kind": "ref", "mag": 1.0, "angle": 0.0, "reflect": False, "colrow": None}
        elif el is None:
            continue
        elif rt == 0x0D:
            el["layer"] = struct.unpack(">h", body)[0]
        elif rt == 0x0E:
            el["datatype"] = struct.unpack(">h", body)[0]
        elif rt == 0x0F:
            el["width"] = abs(struct.unpack(">i", body)[0])
        elif rt == 0x10:
            el["xy"] = np.frombuffer(body, ">i4").reshape(-1, 2).astype(float)
        elif rt == 0x12:
            el["sname"] = body.rstrip(b"\0").decode()
        elif rt == 0x13:
            el["colrow"] = struct.unpack(">hh", body)
        elif rt == 0x1A:
            el["reflect"] = bool(body[0] & 0x80)
        elif rt == 0x1B:
            el["mag"] = gds_real(body)
        elif rt == 0x1C:
            el["angle"] = gds_real(body)
        elif rt == 0x11:  # ENDEL
            if el["kind"] == "ref":
                pts = el["xy"]
                if el["colrow"]:
                    (c, r), o = el["colrow"], pts[0]
                    dc, dr = (pts[1] - o) / c, (pts[2] - o) / r
                    for a in range(c):
                        for b in range(r):
                            cur["refs"].append((el["sname"], o + a * dc + b * dr, el["mag"], el["angle"], el["reflect"]))
                else:
                    cur["refs"].append((el["sname"], pts[0], el["mag"], el["angle"], el["reflect"]))
            else:
                key = (el.get("layer"), el.get("datatype"))
                if key in WANTED:
                    pts = el["xy"]
                    if el["kind"] == "path":
                        pts = path_to_poly(pts, el["width"])
                    if pts is not None:
                        cur["polys"].append((key, pts))
            el = None
    return cells, unit_um


def path_to_poly(pts, w):
    if w == 0 or len(pts) < 2:
        return None
    left, right = [], []
    for k in range(len(pts)):
        d = pts[min(k + 1, len(pts) - 1)] - pts[max(k - 1, 0)]
        d = d / (np.hypot(*d) or 1.0)
        nrm = np.array([-d[1], d[0]]) * w / 2
        left.append(pts[k] + nrm)
        right.append(pts[k] - nrm)
    return np.array(left + right[::-1])


def flatten(cells, top):
    out = {k: [] for k in WANTED}
    cache = {}

    def local(name):  # all polygons of a cell in its own coordinates
        if name in cache:
            return cache[name]
        res = {k: [] for k in WANTED}
        cell = cells.get(name, {"polys": [], "refs": []})
        for key, p in cell["polys"]:
            res[key].append(p)
        for sname, org, mag, ang, refl in cell["refs"]:
            t = np.deg2rad(ang)
            rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) * mag
            if refl:
                rot = rot @ np.diag([1.0, -1.0])
            for key, plist in local(sname).items():
                res[key].extend(p @ rot.T + org for p in plist)
        cache[name] = res
        return res

    for key, plist in local(top).items():
        out[key] = plist
    return out


def top_cell(cells):
    referenced = {r[0] for c in cells.values() for r in c["refs"]}
    tops = [n for n in cells if n not in referenced]
    return max(tops, key=lambda n: len(cells[n]["refs"]))


def draw(ax, geo, unit, window=None):
    for key, name, colour in LAYERS:
        polys = [p * unit for p in geo[key]]
        if window is not None:
            (x0, x1), (y0, y1) = window
            polys = [p for p in polys if p[:, 0].max() > x0 and p[:, 0].min() < x1
                     and p[:, 1].max() > y0 and p[:, 1].min() < y1]
        alpha = 0.25 if key == (64, 20) else 0.55
        ax.add_collection(PolyCollection(polys, facecolors=colour, edgecolors="none", alpha=alpha))
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")


def main(gds, out, title="gcd, sky130hd"):
    cells, unit = read_gds(gds)
    top = top_cell(cells)
    geo = flatten(cells, top)
    allpts = np.vstack([p for plist in geo.values() for p in plist]) * unit
    (xmin, ymin), (xmax, ymax) = allpts.min(0), allpts.max(0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), constrained_layout=True)
    draw(axes[0], geo, unit)
    axes[0].set_xlim(xmin, xmax)
    axes[0].set_ylim(ymin, ymax)
    axes[0].set_title(f"{title}: whole die, {xmax - xmin:.0f} × {ymax - ymin:.0f} µm", fontsize=10)
    cx, cy, h = (xmin + xmax) / 2, (ymin + ymax) / 2, 6.0
    win = ((cx - h, cx + h), (cy - h, cy + h))
    draw(axes[1], geo, unit, win)
    axes[1].set_xlim(*win[0])
    axes[1].set_ylim(*win[1])
    axes[1].set_title(f"zoom on the centre, {2 * h:.0f} × {2 * h:.0f} µm: rows of standard cells and wires", fontsize=10)
    axes[0].add_patch(plt.Rectangle((win[0][0], win[1][0]), 2 * h, 2 * h, fill=False, ec="k", lw=1.2))
    fig.legend(handles=[Patch(color=c, alpha=0.6, label=n) for _, n, c in LAYERS], loc="outside right center",
               fontsize=9)
    fig.savefig(out, dpi=170)
    n = sum(len(v) for v in geo.values())
    print(f"top cell {top}, {len(cells)} cells, {n} shapes drawn -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
