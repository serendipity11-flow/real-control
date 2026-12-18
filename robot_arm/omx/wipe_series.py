"""Interactive series of sponge-wiping runs: every speed x press-depth combination, in ONE session.

    .venv\\Scripts\\python.exe -m omx.wipe_series                       # 3 speeds x 3 depths
    .venv\\Scripts\\python.exe -m omx.wipe_series --speeds 0.02 0.06 --zs 0.025 0.019

Start with the sponge held flat below the down-pointing gripper, arm resting, torque off.
The session squeezes the sponge once, then parks the arm IN THE AIR beside the wiping area
(sponge ~16 cm up over the plate's right edge, torque on). While it is parked, a live camera
window shows the next condition: spray / add foam on the area, then press in the window
    Enter / space = start this run    s = skip it    r = redo the previous run    q = quit
After each run the arm parks again. Quitting (or Ctrl+C, or a fault) returns it to the start
pose and switches torque off.

Everything goes to ONE recording, data/<stamp>_task_wipe_series/: joints.csv (seg names carry
the run, e.g. r03_above / r03_wipe_down / r03_wipe / r03_wipe_up; `park` between runs),
camera.mp4 (also while parked, so the foam spraying is on video), meta.json (events), and
runs.json with one summary line per run.
Order: firm -> medium -> light press (--press-order light-first reverses it), slow -> fast
within each press.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json

import numpy as np

from .dxl import DxlError
from .kinematics import IKError
from .record import SafetyAbort
from .session import Robot
from .tasks import wipe

PRESS = {0.025: "light", 0.022: "medium", 0.019: "firm"}
PARK = ([0.05, -0.16, 0.16], 1.2)        # gripper centre [m], pitch [rad]: up, beside the area


def park(rob: Robot) -> None:
    rob.move_to(*PARK, seg="to_park")


def wait_parked(rob: Robot, text: list[str]) -> str:
    """Hold the park pose (logging, safety checks) and show the camera until a key.
    Returns 'run', 'skip', 'redo' or 'quit'."""
    frame = getattr(rob.cam, "last_frame", None) if rob.cam else None
    try:
        import cv2
        if frame is None:
            raise RuntimeError("no camera frames")
        win = "wipe series - Enter: run | s: skip | r: redo previous | q: quit"
        while True:
            rob.hold(0.03, "park")
            f = rob.cam.last_frame.copy()
            for i, line in enumerate(text):
                for col, th in (((0, 0, 0), 5), ((255, 255, 255), 2)):
                    cv2.putText(f, line, (20, 40 + 36 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, th)
            cv2.imshow(win, cv2.resize(f, (960, 540)))
            k = cv2.waitKey(1) & 0xFF
            if k in (13, 10, 32):
                return "run"
            if k in (ord("s"), ord("r"), ord("q"), 27):
                return {ord("s"): "skip", ord("r"): "redo"}.get(k, "quit")
    except RuntimeError as ex:                    # no camera: terminal prompt (servos hold the pose)
        print(f"  (no preview: {ex})")
        k = input("  Enter = run, s = skip, r = redo previous, q = quit: ").strip().lower()
        return {"": "run", "s": "skip", "r": "redo", "q": "quit"}.get(k, "run")
    finally:
        with contextlib.suppress(Exception):
            cv2.destroyAllWindows()
            cv2.waitKey(1)


class CurrentTap:
    """Collects |current| of joints 1-4 per seg while the session logs."""

    def __init__(self, rob: Robot):
        self.rows: list[tuple[str, np.ndarray]] = []
        if rob.log is None:
            return
        orig = rob.log.row

        def row(t, t_io, seg, q_cmd, si):
            self.rows.append((seg, np.abs(np.asarray(si["current"][:4], float))))
            orig(t, t_io, seg, q_cmd, si)
        rob.log.row = row

    def summary(self, label: str) -> dict:
        """In contact the plate carries the arm: shoulder+elbow current drops below its value
        in the air just above the start point; the base current is the sideways drag."""
        get = lambda seg: np.array([c for s, c in self.rows if s == label + seg]).reshape(-1, 4)
        above, wipe_ = get("above"), get("wipe")
        if not len(wipe_):
            return {}
        return dict(shoulder_elbow_air_A=float(np.median(above[:, 1] + above[:, 2])) if len(above) else None,
                    shoulder_elbow_wipe_A=float(np.median(wipe_[:, 1] + wipe_[:, 2])),
                    base_drag_A=float(np.median(wipe_[:, 0])),
                    max_current_A=float(wipe_.max()))


def recover(rob: Robot, z_above: float) -> None:
    """After a safety abort / bus dropout mid-run: lift straight up from where the arm is, park."""
    rob.state = rob.arm.to_si(rob.bus._retry(rob.bus.read_state, tries=10))   # fresh reading
    rob.q_cmd = rob.state["q"][:4].copy()
    x, y = rob.kin.fk(rob.q_cmd)[:2]
    rob.move_line([x, y, z_above], 1.57, seg="recover_up")
    park(rob)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.02, 0.04, 0.06], help="[m/s]")
    ap.add_argument("--press-order", choices=["firm-first", "light-first"], default="firm-first")
    ap.add_argument("--zs", type=float, nargs="+", default=[0.025, 0.022, 0.019],
                    help="gripper-centre heights while wiping [m], lower = firmer press")
    ap.add_argument("--pattern", choices=["zigzag", "m", "circle"], default="m",
                    help="m: forward-back strokes (M shape); zigzag: sideways lines; circle")
    ap.add_argument("--loops", type=int, default=2, help="zigzag passes (forth and back) / circle turns")
    ap.add_argument("--centre", type=float, nargs=2, default=[0.155, 0.0])
    ap.add_argument("--size", type=float, nargs=2, default=[0.09, 0.16],
                    help="x and y extent of the gripper path [m]; the sponge wipes ~10 cm more")
    ap.add_argument("--spacing", type=float, default=0.02)
    ap.add_argument("--sponge", type=float, nargs=3, default=[0.05, 0.05, 0.10])
    ap.add_argument("--max-current", type=float, default=1.2)
    ap.add_argument("--squeeze", type=float, default=0.25)
    ap.add_argument("--dry-run", action="store_true", help="plan and check everything, no hardware")
    a = ap.parse_args(argv)

    zs = sorted(a.zs, reverse=(a.press_order == "light-first"))     # lower z = firmer press
    conds = [dict(z=z, speed=v) for z, v in itertools.product(zs, a.speeds)]
    kw = dict(centre=a.centre, size=a.size, z_above=0.08, pitch=1.57, pattern=a.pattern,
              spacing=a.spacing, loops=a.loops, max_current=a.max_current, sponge=a.sponge)

    # plan the whole series (park -> run -> park for every condition) before anything moves
    print(f"planning {len(conds)} runs ...")
    try:
        with contextlib.redirect_stdout(io.StringIO()), Robot(tag="dry", dry_run=True) as rob:
            park(rob)
            for c in conds:
                wipe(rob, z=c["z"], speed=c["speed"], squeeze=0, **kw)
                park(rob)
    except IKError as ex:
        print(f"REFUSED: {ex}")
        return 2
    print("all runs planned and checked OK\n")
    if a.dry_run:
        return 0

    log: list[dict] = []
    try:
        with Robot(tag="wipe_series") as rob:
            tap = CurrentTap(rob)
            res = rob.gripper_close(a.squeeze)
            print(f"  sponge grip: {res}")
            if res["grasped"] is False:
                print("  gripper closed fully - no sponge in hand? stopping")
                return 1
            park(rob)
            i = 0
            while i < len(conds):
                c = conds[i]
                press = PRESS.get(c["z"], f"z {c['z'] * 100:.1f} cm")
                title = (f"run {i + 1}/{len(conds)}: speed {c['speed'] * 100:.0f} cm/s, "
                         f"press {press} (z {c['z'] * 100:.1f} cm)")
                print(title)
                k = wait_parked(rob, [title, "add foam, then Enter = run   s = skip   r = redo previous   q = quit"])
                if k == "quit":
                    break
                if k == "redo":
                    i = max(0, i - 1)
                    continue
                label = f"r{i + 1:02d}_"
                entry = dict(n=i + 1, label=label, **c, press=press)
                if k == "skip":
                    entry["status"] = "skipped"
                else:
                    rob._event("run_start", **entry)
                    try:
                        wipe(rob, z=c["z"], speed=c["speed"], squeeze=0, label=label, **kw)
                        entry["status"] = "ok"
                        park(rob)
                    except SafetyAbort as ex:
                        entry["status"] = f"aborted: {ex}"
                        print(f"  ABORTED: {ex} - lifting and parking")
                        recover(rob, kw["z_above"])      # if this fails, the session returns to rest
                    except DxlError as ex:                 # bus dropout (cable glitch): re-sync, park
                        entry["status"] = f"bus error: {ex}"
                        print(f"  BUS ERROR: {ex} - re-syncing, lifting and parking (check the servo cables)")
                        recover(rob, kw["z_above"])
                    entry.update(tap.summary(label))
                    rob._event("run_end", **entry)
                log.append(entry)
                (rob.out / "runs.json").write_text(json.dumps(dict(series=vars(a), runs=log), indent=1))
                if "base_drag_A" in entry:
                    print(f"  -> {entry['status']}; shoulder+elbow {entry['shoulder_elbow_air_A']:.2f} A in air "
                          f"-> {entry['shoulder_elbow_wipe_A']:.2f} A wiping, base drag "
                          f"{entry['base_drag_A']:.2f} A, max {entry['max_current_A']:.2f} A\n")
                else:
                    print(f"  -> {entry['status']}\n")
                i += 1
            print("series finished - returning to the start pose")
    except IKError as ex:
        print(f"REFUSED: {ex}")
        return 2
    except SafetyAbort as ex:
        print(f"ABORTED: {ex}")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
