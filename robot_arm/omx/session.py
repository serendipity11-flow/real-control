"""High-level robot session: joint / Cartesian moves and gripper, with continuous logging.

    from omx.session import Robot
    with Robot(tag="pick") as rob:          # rest -> ready (centre) pose, torque on, logging
        rob.gripper_open()
        rob.move_to([0.18, 0.0, 0.08], pitch=1.57)
        rob.move_line([0.18, 0.0, 0.03], pitch=1.57)
        res = rob.gripper_close()            # {'grasped': bool, 'width_frac': ...}
    # on exit (also on error / Ctrl+C): ready pose -> rest pose, torque off, modes restored

Every motion is planned and checked (IK, joint limits, plate/base clearance) before it starts.
Every control tick is logged to data/<stamp>_task_<tag>/joints.csv, with the action name in
column `seg`; events (targets, grasp results) go to meta.json. Robot(dry_run=True) runs the same
code against a simulated perfect arm (no hardware, no waiting).
"""
from __future__ import annotations

import datetime as dt_
import json
import time

import numpy as np
import yaml

from .arm import ROOT, Arm, load_config
from .camera import CameraRecorder
from .dxl import A_PER_UNIT, RAD_PER_TICK, Bus, DxlError, ftdi_latency_ms
from .kinematics import IKError, Kinematics
from .record import Logger, SafetyAbort, wait_until
from .trajectories import smoothstep

CALIB_FILE = ROOT / "config" / "gripper_calib.yaml"
RESTORE_KEYS = ("operating_mode", "profile_velocity", "profile_acceleration", "goal_current",
                "position_p", "position_i", "position_d", "ff1", "ff2")
GAIN_KEYS = {"P": "position_p", "I": "position_i", "D": "position_d", "FF1": "ff1", "FF2": "ff2"}


class Robot:
    def __init__(self, cfg: dict | None = None, tag: str = "session", camera: bool = True,
                 dry_run: bool = False, rate_hz: float | None = None):
        self.cfg = cfg or load_config()
        self.arm = Arm(self.cfg)
        self.kin = Kinematics(self.cfg)
        self.tag, self.use_camera, self.dry = tag, camera, dry_run
        self.dt = 1.0 / (rate_hz or self.cfg["control"]["rate_hz"])
        self.gid = self.arm.gripper.id
        self.events: list[dict] = []
        self.obstacles: list[dict] = []
        self.obstacle_margin = 0.03     # m, horizontal clearance around the gripper centre
        self.finger_drop = 0.03         # m, fingertips below the gripper centre (conservative)
        self.calib = yaml.safe_load(CALIB_FILE.read_text()) if CALIB_FILE.exists() else None
        if dry_run and self.calib is None:
            self.calib = dict(open_tick=3000, closed_tick=2300)   # placeholder for planning only
        self.bus = self.log = self.cam = None
        self._enabled = False
        self.late = 0
        self.t_io: list[float] = []

    # ================================================================ lifecycle
    def __enter__(self):
        try:
            self.open()
        except BaseException as ex:   # __exit__ is not called if __enter__ fails
            self.close(ex)
            raise
        return self

    def __exit__(self, et, ev, tb):
        self.close(ev)
        return False

    def open(self) -> None:
        cfg = self.cfg
        self.clock0 = time.perf_counter()
        if self.dry:
            self.q_rest = np.array([0.514, -0.091, 1.516, -0.877])
            self.q_cmd = self.q_rest.copy()
            self.g_goal = 2647
            self.state = None
            self._enabled = True
            self._go_ready()
            return

        self.bus = Bus(cfg["bus"]["port"], cfg["bus"]["baudrate"], self.arm.ids)
        models = self.bus.ping_all()
        raw = self.bus.read_state()
        si = self.arm.to_si(raw)
        self.q_rest = si["q"][:4].copy()
        lo, hi = self.kin.lo, self.kin.hi
        bad = (self.q_rest < lo - 0.02) | (self.q_rest > hi + 0.02)
        if bad.any():                     # refuse before torque goes on: no path in or out
            j = int(np.argmax(bad))
            raise IKError(f"start pose outside the joint limits: joint{j + 1} = {self.q_rest[j]:.2f} rad, "
                          f"limits [{lo[j]}, {hi[j]}]. Move the arm by hand into its rest pose first.")
        self.orig = {i: {k: self.bus.read(i, k) for k in RESTORE_KEYS + ("torque_enable",)}
                     for i in self.arm.ids}
        if any(o["torque_enable"] for o in self.orig.values()):
            raise RuntimeError("torque already enabled on some servo; disable it at the rest pose first")

        stamp = dt_.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.out = ROOT / "data" / f"{stamp}_task_{self.tag}"
        self.out.mkdir(parents=True)
        self.meta = dict(mode="task", tag=self.tag, start_wallclock=dt_.datetime.now().isoformat(),
                         clock="t = time.perf_counter() - clock0 (host)", config=cfg, models=models,
                         ftdi_latency_ms=ftdi_latency_ms(cfg["bus"]["port"]), gripper_calib=self.calib,
                         servos={i: dict(self.bus.snapshot(i),
                                         control_table_hex=self.bus.control_table_hex(i))
                                 for i in self.arm.ids})
        if self.use_camera and cfg["camera"]["enabled"]:
            self.cam = CameraRecorder(cfg["camera"], self.out, self.clock0)
            self.cam.start()
            self.cam.ready.wait(30)
        self.log = Logger(self.out / "joints.csv", self.arm.names)

        b, g = self.bus, cfg["gripper"]
        for m in self.arm.joints:
            b.write(m.id, "operating_mode", 3)
            b.write(m.id, "profile_velocity", 0)
            b.write(m.id, "profile_acceleration", 0)
        if cfg.get("servo_gains"):
            self.set_gains(cfg["servo_gains"])
        b.write(self.gid, "operating_mode", 5)           # current-based position
        b.write(self.gid, "profile_velocity", 0)        # host ramps the goal (see _gripper_go)
        b.write(self.gid, "profile_acceleration", 0)
        b.write(self.gid, "goal_current", round(g["open_current_A"] / A_PER_UNIT))
        for k, i in enumerate(self.arm.ids):
            b.write(i, "goal_position", int(raw[k, 5]))
        self.g_goal = int(raw[self.arm.ids.index(self.gid), 5])
        for i in self.arm.ids:
            b.write(i, "torque_enable", 1)
        self._enabled = True
        self.q_cmd = self.q_rest.copy()
        self._next = None
        print(f"robot session -> {self.out}")
        self._go_ready()

    def _lifted(self) -> np.ndarray:
        """Ready pose but still yawed like the rest pose (lift first, turn the base later)."""
        q = np.asarray(self.cfg["poses"]["centre"], float).copy()
        q[0] = self.q_rest[0]
        return q

    def _go_ready(self) -> None:
        T = self.cfg["safety"]["approach_time"]
        self._joint_move(self._lifted(), T, "lift", check_fk=False)
        self._joint_move(np.asarray(self.cfg["poses"]["centre"], float), None, "ready", check_fk=False)

    def close(self, error: BaseException | None = None) -> None:
        if self.dry:
            self._go_rest(check_safety=True)
            return
        status = "ok" if error is None else f"error: {error!r}"
        try:
            if self._enabled:
                if error is not None:
                    print(f"\n{status}\nreturning to rest pose ...")
                try:
                    q_now = self.arm.to_si(self.bus._retry(self.bus.read_state, tries=5))["q"][:4]
                    self.q_cmd = q_now
                    self._go_rest(check_safety=False)
                except (DxlError, KeyboardInterrupt) as ex:
                    status += f"; return failed: {ex!r}"
                    print("return to rest failed; torque left ON - support the arm, then power off.")
                    raise
                for i in self.arm.ids:
                    self.bus.write(i, "torque_enable", 0)
                self._enabled = False
                for i, o in self.orig.items():
                    for k in RESTORE_KEYS:
                        if self.bus.read(i, k) != o[k]:
                            self.bus.write(i, k, o[k])
        finally:
            if self.log:
                self.log.close()
            if self.cam:
                self.cam.stop()
            if self.bus and not hasattr(self, "meta"):     # failed before the run dir existed
                self.bus.close()
            elif self.bus:
                t_io = np.asarray(self.t_io)
                self.meta.update(status=status, samples=self.log.n if self.log else 0,
                                 late_ticks=self.late, events=self.events,
                                 comm_errors=self.bus.comm_errors,
                                 t_io_ms=dict(mean=float(t_io.mean() * 1e3), max=float(t_io.max() * 1e3))
                                 if len(t_io) else None,
                                 camera=dict(frames=self.cam.frames, error=self.cam.error, **self.cam.props)
                                 if self.cam else None)
                with open(self.out / "meta.json", "w") as f:
                    json.dump(self.meta, f, indent=1,
                              default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
                self.bus.close()
                print(f"session closed ({status}) -> {self.out}")

    def _go_rest(self, check_safety: bool) -> None:
        """Up (vertical, if low) -> ready -> lifted (rest yaw) -> rest. No keep-out checks:
        the route is chosen to stay above / beside the workspace."""
        if np.abs(self.q_cmd - self.q_rest).max() < 0.02:
            return                                     # never left the rest pose
        T = self.cfg["safety"]["approach_time"]
        p = self.kin.fk(self.q_cmd)
        if p[2] < 0.10:
            try:
                Q = self._line_q(np.array([p[0], p[1], 0.10, p[3]]), None)
                self._check_path(np.vstack([self.q_cmd, Q]), "retreat_up", check_fk=False, check_obst=False)
                self._run(Q, "retreat_up", check_safety)
            except IKError:
                pass                                   # cannot go straight up: use the joint path
        kw = dict(check_fk=False, check_safety=check_safety, check_obst=False)
        self._joint_move(np.asarray(self.cfg["poses"]["centre"], float), T, "to_ready", **kw)
        self._joint_move(self._lifted(), None, "to_lifted", **kw)
        self._joint_move(self.q_rest, T, "to_rest", **kw)

    def add_obstacle(self, name: str, x: tuple, y: tuple, ztop: float) -> None:
        """Keep-out box on the plate: x=(min,max), y=(min,max) [m], height ztop [m]."""
        self.obstacles.append(dict(name=name, x=tuple(x), y=tuple(y), ztop=float(ztop)))
        self._event("add_obstacle", obstacle=self.obstacles[-1])

    def remove_obstacle(self, name: str) -> None:
        self.obstacles = [o for o in self.obstacles if o["name"] != name]

    # ================================================================ low level
    def _tick(self, q: np.ndarray, seg: str, check: bool = True) -> dict | None:
        if self.dry:
            self.q_cmd = q
            return None
        now = time.perf_counter()
        if self._next is None or now - self._next > 0.1:   # first tick / pause between actions
            self._next = now
        elif now - self._next > self.dt:
            self.late += 1
        wait_until(self._next)
        self._next += self.dt
        ticks = self.arm.ticks(np.append(q, 0.0))
        ticks[self.gid] = self.g_goal
        a = time.perf_counter()
        try:
            self.bus.write_goal_positions(ticks)
            si = self.arm.to_si(self.bus.read_state())
            self._comm_fail = 0
        except DxlError:
            # a corrupted packet: the servos keep their last goal; skip this tick's log row
            self._comm_fail = getattr(self, "_comm_fail", 0) + 1
            if self._comm_fail >= self.cfg["safety"]["max_comm_errors"]:
                raise
            return self.state
        self.t_io.append(time.perf_counter() - a)
        g_cmd = (self.g_goal - self.arm.gripper.zero_tick) * RAD_PER_TICK * self.arm.gripper.sign
        self.log.row(a - self.clock0, self.t_io[-1], seg, np.append(q, g_cmd), si)
        self.state = si
        if check:
            s = self.cfg["safety"]
            e = np.abs(si["q"][:4] - q).max()
            if e > s["max_tracking_error"]:
                raise SafetyAbort(f"tracking error {e:.2f} rad during {seg}")
            if np.abs(si["current"]).max() > s["max_current_A"]:
                raise SafetyAbort(f"current {np.abs(si['current']).max():.2f} A during {seg}")
            if si["temp"].max() > s["max_temp_C"]:
                raise SafetyAbort(f"temperature {si['temp'].max():.0f} C")
        return si

    def _check_path(self, Q: np.ndarray, what: str, check_fk: bool = True,
                    check_obst: bool = True) -> None:
        t = self.cfg["tasks"]
        if check_obst and self.obstacles:
            P = self.kin.fk(Q)
            m = self.obstacle_margin
            for o in self.obstacles:
                inside = ((P[:, 0] > o["x"][0] - m) & (P[:, 0] < o["x"][1] + m) &
                          (P[:, 1] > o["y"][0] - m) & (P[:, 1] < o["y"][1] + m) &
                          (P[:, 2] - self.finger_drop < o["ztop"] + 0.01))
                if inside.any():
                    k = int(np.argmax(inside))
                    raise IKError(f"{what}: gripper would hit keep-out '{o['name']}' at "
                                  f"({P[k, 0]:.3f}, {P[k, 1]:.3f}, {P[k, 2]:.3f})")
        lo, hi = self.kin.lo, self.kin.hi
        if (Q < lo - 1e-9).any() or (Q > hi + 1e-9).any():
            j = int(np.argmax(((Q < lo) | (Q > hi)).any(0)))
            raise IKError(f"{what}: joint{j + 1} leaves its limits")
        if len(Q) > 1:
            step = np.abs(np.diff(Q, axis=0)).max()
            if step > 2.5 * t["max_joint_speed"] * self.dt + 0.02:
                raise IKError(f"{what}: joint jump {step:.3f} rad in one tick (IK branch switch?)")
        if check_fk:
            p = self.kin.points_rz(Q)
            for name, lim in (("tip", t["min_tip_height"]), ("wrist", t["min_wrist_height"])):
                zmin = p[name][:, 1].min()
                if zmin < lim:
                    raise IKError(f"{what}: {name} height {zmin:.3f} m < {lim} m")
            rmin = p["tip"][:, 0].min()
            if rmin < t["min_tip_radius"]:
                raise IKError(f"{what}: tip radius {rmin:.3f} m < {t['min_tip_radius']} m")

    def set_gains(self, gains: dict) -> None:
        """Servo position-loop gains (raw register units), e.g. {"P": 800, "I": 100, "D": 0}
        for all joints, or {"joint2": {"P": 1200, "I": 200}, ...} per joint. RAM only;
        the original values are restored when the session closes."""
        per = gains if any(k in gains for k in self.arm.names) else {m.name: gains for m in self.arm.joints}
        for m in self.arm.joints:
            for k, v in per.get(m.name, {}).items():
                if not self.dry:
                    self.bus.write(m.id, GAIN_KEYS[k], int(v))
        self._event("set_gains", gains=per)

    def follow(self, Q: np.ndarray, seg: str = "follow") -> None:
        """Track an arbitrary joint trajectory (N, 4) sampled at the control rate."""
        Q = np.asarray(Q, float)
        self._check_path(np.vstack([self.q_cmd, Q]), seg)
        self._run(Q, seg)

    def _run(self, Q: np.ndarray, seg: str, check_safety: bool = True) -> None:
        for q in Q:
            self._tick(q, seg, check_safety)
        self.q_cmd = Q[-1].copy()

    def _joint_move(self, q_goal, T, seg, check_fk=True, check_safety=True, check_obst=True):
        q0 = self.q_cmd
        if T is None:
            T = max(0.5, 1.875 * np.abs(q_goal - q0).max() / self.cfg["tasks"]["max_joint_speed"])
        s = smoothstep(np.arange(1, int(np.ceil(T / self.dt)) + 1) * self.dt / T)
        Q = q0 + (np.asarray(q_goal) - q0) * s[:, None]
        self._check_path(Q, seg, check_fk, check_obst)
        self._run(Q, seg, check_safety)

    def _line_q(self, p1: np.ndarray, T: float | None) -> np.ndarray:
        """Joint samples of a straight Cartesian line from the current pose to p1 (x,y,z,pitch)."""
        t = self.cfg["tasks"]
        p0 = self.kin.fk(self.q_cmd)
        dist, dpitch = np.linalg.norm(p1[:3] - p0[:3]), abs(p1[3] - p0[3])
        if T is None:
            T = max(0.5, 1.875 * dist / t["max_linear_speed"], 1.875 * dpitch / t["max_pitch_speed"])
        s = smoothstep(np.arange(1, int(np.ceil(T / self.dt)) + 1) * self.dt / T)
        P = p0 + (p1 - p0) * s[:, None]
        Q = np.empty((len(P), 4))
        q1_ref = self.q_cmd[0]
        for k, p in enumerate(P):
            Q[k] = self.kin.ik(*p, q1_ref=q1_ref)
            q1_ref = Q[k, 0]
        return Q

    # ================================================================ motion API
    def pose(self) -> np.ndarray:
        """Measured (x, y, z, pitch) (commanded in dry-run)."""
        q = self.q_cmd if self.dry or self.state is None else self.state["q"][:4]
        return self.kin.fk(q)

    def move_joints(self, q, T: float | None = None, seg: str = "move_joints") -> None:
        self._event("move_joints", q=list(map(float, q)))
        self._joint_move(np.asarray(q, float), T, seg)

    def move_to(self, xyz, pitch: float, T: float | None = None, seg: str = "move_to") -> None:
        """Joint-interpolated move to a Cartesian pose (path is not a straight line)."""
        q = self.kin.ik(*xyz, pitch, q1_ref=self.q_cmd[0])
        self._event("move_to", xyz=list(map(float, xyz)), pitch=float(pitch))
        self._joint_move(q, T, seg)

    def move_line(self, xyz, pitch: float | None = None, T: float | None = None,
                  seg: str = "move_line") -> None:
        """Straight-line Cartesian move of the gripper centre, pitch interpolated linearly."""
        p0 = self.kin.fk(self.q_cmd)
        p1 = np.array([*xyz, p0[3] if pitch is None else pitch], float)
        Q = self._line_q(p1, T)
        self._check_path(np.vstack([self.q_cmd, Q]), seg)
        self._event("move_line", xyz=list(map(float, xyz)), pitch=float(p1[3]), T=len(Q) * self.dt)
        self._run(Q, seg)

    def hold(self, seconds: float, seg: str = "hold") -> None:
        for _ in range(int(round(seconds / self.dt))):
            self._tick(self.q_cmd, seg)

    # ================================================================ gripper
    def _gripper_tick_pos(self, si) -> int:
        gi = self.arm.ids.index(self.gid)
        return int(round(si["q"][gi] / RAD_PER_TICK * self.arm.gripper.sign + self.arm.gripper.zero_tick))

    def _gripper_go(self, target_tick: int, current_A: float, seg: str, squeeze: bool = False,
                    timeout: float = 8.0) -> tuple[int, bool]:
        """Ramp the gripper goal towards target at `gripper.speed` with a current cap.

        Returns (final tick, stalled). Stalled = the gripper fell more than stall_lag_ticks
        behind the ramp (end stop or object). On a stall the goal is left `squeeze` ticks
        past the stall position if squeeze (keeps gripping at the current cap), else at it."""
        g = self.cfg["gripper"]
        if self.dry:
            self.g_goal = int(target_tick)
            return self.g_goal, False
        self.bus.write(self.gid, "goal_current", max(1, round(current_A / A_PER_UNIT)))
        si = self._tick(self.q_cmd, seg)
        pos = self._gripper_tick_pos(si)
        goal = float(pos)
        d = np.sign(target_tick - pos)
        step = g["speed"] * self.dt / RAD_PER_TICK
        t0 = time.perf_counter()
        while True:
            goal = goal + d * step
            if d * (goal - target_tick) > 0:
                goal = float(target_tick)
            self.g_goal = int(round(goal))
            si = self._tick(self.q_cmd, seg)
            pos = self._gripper_tick_pos(si)
            if abs(pos - target_tick) <= 10:
                return pos, False
            if d * (self.g_goal - pos) > g["stall_lag_ticks"]:
                self.g_goal = int(pos + d * (40 if squeeze else 0))
                self._tick(self.q_cmd, seg)
                return pos, True
            if time.perf_counter() - t0 > timeout:
                return pos, False

    def _need_calib(self):
        if not self.calib:
            raise RuntimeError("gripper not calibrated: run  python -m omx.tasks calibrate-gripper")

    def gripper_open(self, frac: float = 1.0) -> float:
        """Open to a fraction of the calibrated stroke (1 = fully open, 0 = closed)."""
        self._need_calib()
        c, o = self.calib["closed_tick"], self.calib["open_tick"]
        margin = 15 * np.sign(o - c)
        goal = c + margin + np.clip(frac, 0, 1) * (o - c - 2 * margin)
        pos, stalled = self._gripper_go(int(goal), self.cfg["gripper"]["open_current_A"], "grip_open")
        w = (pos - c) / (o - c)
        self._event("gripper_open", frac=float(frac), width_frac=float(w), blocked=bool(stalled))
        return float(w)

    def gripper_close(self, current_A: float | None = None) -> dict:
        """Close with a current cap (= squeeze force limit). Keeps squeezing afterwards."""
        self._need_calib()
        c, o = self.calib["closed_tick"], self.calib["open_tick"]
        cur = current_A or self.cfg["gripper"]["close_current_A"]
        pos, stalled = self._gripper_go(int(c - 40 * np.sign(o - c)), cur, "grip_close", squeeze=True)
        w = (pos - c) / (o - c)
        res = dict(grasped=bool(stalled and w > self.cfg["gripper"]["grasp_min_frac"]),
                   width_frac=float(w), current_A=float(cur))
        if self.dry:
            res["grasped"] = None
        self._event("gripper_close", **res)
        return res

    def gripper_calibrate(self, open_direction: int | None = None) -> dict:
        """Find both mechanical end stops at low current and write config/gripper_calib.yaml.

        open_direction: +1 if increasing ticks open the gripper (default: config). A camera
        frame is saved at each end stop (grip_plus.jpg / grip_minus.jpg) to verify it."""
        import cv2
        g = self.cfg["gripper"]
        open_direction = open_direction or g["open_direction"]
        start = self.g_goal
        ends = {}
        for d in (-open_direction, open_direction):          # close first, then open
            pos, stalled = self._gripper_go(start + d * 3000, g["calib_current_A"],
                                            f"grip_calib{d:+d}", timeout=8.0)
            if not stalled and not self.dry:
                raise RuntimeError(f"no end stop found in {d:+d} direction (reached tick {pos})")
            ends[d] = pos
            self.g_goal = pos                     # stop pushing on the end stop
            self.hold(0.5, "grip_calib_snap")
            if self.cam is not None and self.cam.last_frame is not None:
                cv2.imwrite(str(self.out / f"grip_{'plus' if d > 0 else 'minus'}.jpg"), self.cam.last_frame)
            print(f"  end stop in {'+' if d > 0 else '-'} direction: tick {ends[d]}")
        if abs(ends[1] - ends[-1]) < 100:
            raise RuntimeError(f"gripper stroke only {abs(ends[1] - ends[-1])} ticks - blocked or too little current")
        res = dict(open_tick=int(ends[open_direction]), closed_tick=int(ends[-open_direction]),
                   tick_plus=int(ends[1]), tick_minus=int(ends[-1]), open_direction=int(open_direction),
                   date=dt_.date.today().isoformat())
        self.calib = res
        if not self.dry:
            CALIB_FILE.write_text(yaml.safe_dump(res, sort_keys=False))
        self._event("gripper_calibrate", **res)
        self.gripper_open(0.5)
        return res

    def _event(self, name: str, **kw) -> None:
        t = (time.perf_counter() - self.clock0) if not self.dry else None
        self.events.append(dict(t=t, event=name, **kw))
        if self.dry:
            print(f"  [dry] {name} {kw}  -> q = {np.round(self.q_cmd, 3)}")
