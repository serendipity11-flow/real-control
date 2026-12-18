"""Record OpenManipulator-X data (dynamics ID / state estimation / optimal control).

    python -m omx.record passive  [--duration 60]          torque off, move by hand
    python -m omx.record fourier  [--seed 3] [--periods 4] multisine excitation (all joints)
    python -m omx.record chirp    [--joint joint2]         single-joint chirp
    python -m omx.record prbs     [--joint joint3]         single-joint random steps
    add --dry-run to only build/check the plan, --no-camera to skip video, --yes to skip the prompt.

Output: robotarm/data/<YYYYmmdd_HHMMSS>_<mode>/ with
    joints.csv              one row per control tick (SI units, host clock t [s])
    camera.mp4 + camera_timestamps.csv   frames on the same host clock
    plan.npz                full reference (t, q, seg)
    meta.json               config, servo register snapshot, plan info, timing stats
"""
from __future__ import annotations

import argparse
import datetime as dt_
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from .arm import ROOT, Arm, load_config
from .camera import CameraRecorder
from .dxl import OPMODE_NAMES, Bus, DxlError, ftdi_latency_ms
from .trajectories import Plan, build_plan, quintic

FIELDS = ("q_cmd", "q", "dq", "current", "pwm", "voltage", "temp", "tick_ms", "moving")


class SafetyAbort(RuntimeError):
    pass


def wait_until(t_target: float) -> None:
    while True:
        rem = t_target - time.perf_counter()
        if rem <= 0:
            return
        if rem > 0.002:
            time.sleep(rem - 0.0015)


class Logger:
    def __init__(self, path: Path, names: list[str]):
        self.f = open(path, "w", buffering=1 << 20)
        cols = ["t", "t_io", "seg"] + [f"{n}_{f}" for n in names for f in FIELDS]
        self.f.write(",".join(cols) + "\n")
        self.n = 0

    def row(self, t, t_io, seg, q_cmd, si):
        vals = []
        for k in range(len(q_cmd)):
            vals += [q_cmd[k], si["q"][k], si["dq"][k], si["current"][k], si["pwm"][k],
                     si["voltage"][k], si["temp"][k], si["tick_ms"][k], si["moving"][k]]
        self.f.write(f"{t:.6f},{t_io:.6f},{seg}," + ",".join(f"{v:.6g}" for v in vals) + "\n")
        self.n += 1

    def close(self):
        self.f.close()


class Recorder:
    def __init__(self, cfg: dict, bus: Bus, arm: Arm, log: Logger, clock0: float):
        self.cfg, self.bus, self.arm, self.log, self.clock0 = cfg, bus, arm, log, clock0
        self.dt = 1.0 / cfg["control"]["rate_hz"]
        self.t_io, self.late = [], 0

    def read(self):
        a = time.perf_counter()
        si = self.arm.to_si(self.bus.read_state())
        b = time.perf_counter()
        self.t_io.append(b - a)
        return si, a - self.clock0

    def passive(self, duration: float) -> None:
        nan = np.full(len(self.arm.motors), np.nan)
        t0 = time.perf_counter()
        k = 0
        while time.perf_counter() - t0 < duration:
            wait_until(t0 + k * self.dt)
            if time.perf_counter() - (t0 + k * self.dt) > self.dt:
                self.late += 1
            si, t = self.read()
            self.log.row(t, self.t_io[-1], "passive", nan, si)
            k += 1
            if k % int(2 / self.dt) == 0:
                print("  t=%5.1fs  q=%s" % (t, np.round(si["q"][:4], 3)), flush=True)

    def track(self, t_rel: np.ndarray, q: np.ndarray, seg: np.ndarray, grip: float,
              check: bool = True) -> np.ndarray:
        s = self.cfg["safety"]
        errs = 0
        q_last = None
        t0 = time.perf_counter()
        for k in range(len(t_rel)):
            wait_until(t0 + t_rel[k])
            if time.perf_counter() - (t0 + t_rel[k]) > self.dt:
                self.late += 1
            q_all = np.append(q[k], grip)
            self.bus.write_goal_positions(self.arm.ticks(q_all))
            try:
                si, t = self.read()
                errs = 0
            except DxlError as ex:
                errs += 1
                if errs >= s["max_comm_errors"]:
                    raise SafetyAbort(f"communication: {ex}")
                continue
            self.log.row(t, self.t_io[-1], seg[k], q_all, si)
            q_last = si["q"][:4]
            if check:
                e = np.abs(q_last - q[k]).max()
                if e > s["max_tracking_error"]:
                    raise SafetyAbort(f"tracking error {e:.2f} rad at t={t:.2f}s ({seg[k]})")
                if np.abs(si["current"]).max() > s["max_current_A"]:
                    raise SafetyAbort(f"current {np.abs(si['current']).max():.2f} A")
                if si["temp"].max() > s["max_temp_C"]:
                    raise SafetyAbort(f"temperature {si['temp'].max():.0f} C")
            if k % int(2 / self.dt) == 0:
                print(f"  {t:6.1f}s {seg[k]:9s} |e|max={np.abs(si['q'][:4]-q[k]).max():.3f} "
                      f"I={np.round(si['current'][:4], 2)}", flush=True)
        return q_last

    def go_to(self, q_from, q_to, T, grip, label="return"):
        traj = quintic(np.asarray(q_from), np.asarray(q_to), T, self.dt)
        traj = np.vstack([traj, np.repeat(np.asarray(q_to)[None], int(0.5 / self.dt), 0)])
        self.track(np.arange(len(traj)) * self.dt, traj, np.full(len(traj), label, object), grip,
                   check=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["passive", "fourier", "chirp", "prbs"])
    ap.add_argument("--config")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--yes", action="store_true", help="do not ask before moving")
    ap.add_argument("--tag", default="", help="suffix for the run directory")
    ap.add_argument("--duration", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--periods", type=int)
    ap.add_argument("--joint")
    ap.add_argument("--amplitude", type=float, help="chirp/prbs amplitude [rad]")
    ap.add_argument("--rate", type=float, help="override control.rate_hz")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    if a.rate:
        cfg["control"]["rate_hz"] = a.rate
    arm = Arm(cfg)
    dt = 1.0 / cfg["control"]["rate_hz"]
    ov = {k: v for k, v in dict(duration=a.duration, seed=a.seed, periods=a.periods,
                                joint=a.joint, amplitude=a.amplitude).items() if v is not None}
    if a.mode == "fourier":
        ov.pop("duration", None)

    bus = None
    try:
        q_rest, models = None, None
        try:  # also in dry-run, so the plan starts from the real rest pose
            bus = Bus(cfg["bus"]["port"], cfg["bus"]["baudrate"], arm.ids)
            models = bus.ping_all()
            q_rest = arm.to_si(bus.read_state())["q"]
        except DxlError as ex:
            if not a.dry_run:
                print(f"bus error: {ex}\nIs the 12 V supply on and the U2D2 on {cfg['bus']['port']}?")
                return 2
            bus = None
        if q_rest is None:  # dry run without hardware: nominal folded rest pose
            q_rest = np.array([0.0, -0.08, 1.52, -0.77, 0.9])
        print(f"rest pose q = {np.round(q_rest, 3)}")

        plan: Plan | None = None
        if a.mode != "passive":
            plan = build_plan(a.mode, arm, cfg, q_rest[:4], dt, ov)
            c = plan.info.get("check", {})
            print(f"plan: {a.mode}, {plan.t[-1]:.1f} s, seed={plan.info.get('seed')}, "
                  f"q range = {np.round(plan.q.min(0), 2)} .. {np.round(plan.q.max(0), 2)}")
            print(f"      check: {c}")
        if a.dry_run:
            return 0

        lat = ftdi_latency_ms(cfg["bus"]["port"])
        if lat is not None and lat > 2:
            print(f"WARNING: FTDI latency timer is {lat} ms (set 1 ms for >=100 Hz; see README).")

        if plan is not None and not a.yes:
            if input("The arm will MOVE. Clear the workspace. Type 'go' to start: ").strip() != "go":
                print("aborted")
                return 1

        stamp = dt_.datetime.now().strftime("%Y%m%d_%H%M%S")
        out = ROOT / "data" / f"{stamp}_{a.mode}{('_' + a.tag) if a.tag else ''}"
        out.mkdir(parents=True)
        clock0 = time.perf_counter()
        meta = dict(mode=a.mode, args=vars(a), start_wallclock=dt_.datetime.now().isoformat(),
                    clock="t = time.perf_counter() - clock0 (host), shared by joints.csv and camera",
                    config=cfg, ftdi_latency_ms=lat, models=models,
                    servos={i: dict(bus.snapshot(i), control_table_hex=bus.control_table_hex(i))
                            for i in arm.ids},
                    versions=dict(python=sys.version, platform=platform.platform()),
                    units=dict(q="rad", dq="rad/s", current="A (sign = joint direction)",
                               pwm="duty fraction of input voltage", voltage="V", temp="degC",
                               tick_ms="servo realtime tick, wraps at 32768 ms",
                               t_io="duration of the sync read [s]"))
        if plan is not None:
            np.savez_compressed(out / "plan.npz", t=plan.t, q=plan.q, seg=plan.seg.astype(str))
            meta["plan_info"] = plan.info

        cam = None
        if cfg["camera"]["enabled"] and not a.no_camera:
            cam = CameraRecorder(cfg["camera"], out, clock0)
            cam.start()
            cam.ready.wait(30)
            if cam.error:
                print(f"camera: {cam.error} (continuing without video)")

        log = Logger(out / "joints.csv", arm.names)
        rec = Recorder(cfg, bus, arm, log, clock0)
        status = "ok"
        restore = ("operating_mode", "profile_velocity", "profile_acceleration",
                   "position_p", "position_i", "position_d", "ff1", "ff2")
        orig = {i: {k: bus.read(i, k) for k in restore + ("torque_enable",)} for i in arm.ids}
        try:
            if plan is None:
                for i in arm.ids:
                    bus.write(i, "torque_enable", 0)
                print(f"passive: torque OFF, move the arm by hand. Ctrl+C to stop. -> {out}")
                try:
                    rec.passive(ov.get("duration", cfg["experiments"]["passive"]["duration"]))
                except KeyboardInterrupt:
                    status = "stopped by user"
            else:
                if any(o["torque_enable"] for o in orig.values()):
                    raise SystemExit("torque already enabled on some servo; disable it at the rest pose first")
                for m in arm.joints:
                    if orig[m.id]["operating_mode"] != 3:
                        print(f"  {m.name}: operating mode {OPMODE_NAMES.get(orig[m.id]['operating_mode'])}"
                              f" -> position (restored afterwards)")
                        bus.write(m.id, "operating_mode", 3)
                for i in arm.ids:
                    bus.write(i, "profile_velocity", 0)
                    bus.write(i, "profile_acceleration", 0)
                gains = {"P": "position_p", "I": "position_i", "D": "position_d", "FF1": "ff1", "FF2": "ff2"}
                for m in arm.joints:      # tuned position-loop gains (RAM, restored below)
                    for k, v in cfg.get("servo_gains", {}).get(m.name, {}).items():
                        bus.write(m.id, gains[k], v)
                raw = bus.read_state()
                for k, i in enumerate(arm.ids):
                    bus.write(i, "goal_position", int(raw[k, 5]))
                grip_hold = cfg["gripper"]["mode"] == "hold"
                for i in (arm.ids if grip_hold else arm.ids[:4]):
                    bus.write(i, "torque_enable", 1)
                grip = float(arm.to_si(raw)["q"][4])
                print(f"recording {a.mode} -> {out}")
                try:
                    rec.track(plan.t, plan.q, plan.seg, grip)
                except (SafetyAbort, KeyboardInterrupt) as ex:
                    status = f"aborted: {ex!r}"
                    print(f"\n{status}\nreturning to rest pose ...")
                    q_now = arm.to_si(bus.read_state())["q"][:4]
                    try:
                        rec.go_to(q_now, q_rest[:4], cfg["safety"]["approach_time"], grip)
                    except (DxlError, KeyboardInterrupt) as ex2:
                        print(f"return failed ({ex2!r}); torque left ON - support the arm, then power off.")
                        raise SystemExit(3)
                for i in arm.ids:
                    bus.write(i, "torque_enable", 0)
                for i, o in orig.items():
                    for k in restore:
                        if bus.read(i, k) != o[k]:
                            bus.write(i, k, o[k])
        finally:
            log.close()
            if cam:
                cam.stop()
            t_io = np.asarray(rec.t_io)
            meta.update(status=status, samples=log.n, late_ticks=rec.late,
                        t_io_ms=dict(mean=float(t_io.mean() * 1e3), p95=float(np.percentile(t_io, 95) * 1e3),
                                     max=float(t_io.max() * 1e3)) if len(t_io) else None,
                        camera=dict(frames=cam.frames, error=cam.error, **cam.props) if cam else None)
            with open(out / "meta.json", "w") as f:
                json.dump(meta, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        print(f"done ({status}): {log.n} samples, {rec.late} late ticks, "
              f"camera frames {cam.frames if cam else 0} -> {out}")
        return 0
    finally:
        if bus:
            bus.close()


if __name__ == "__main__":
    raise SystemExit(main())
