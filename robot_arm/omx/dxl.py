"""Thin Dynamixel X-series (protocol 2.0) bus wrapper used by the recorder."""
from __future__ import annotations

import math

import numpy as np
from dynamixel_sdk import (COMM_SUCCESS, GroupSyncRead, GroupSyncWrite,
                           PacketHandler, PortHandler)

# XM430 control table
ADDR = dict(
    return_delay=9, drive_mode=10, operating_mode=11, pwm_limit=36, current_limit=38,
    velocity_limit=44, max_position=48, min_position=52, torque_enable=64,
    hardware_error=70, velocity_i=76, velocity_p=78, position_d=80, position_i=82,
    position_p=84, ff2=88, ff1=90, goal_pwm=100, goal_current=102, goal_velocity=104,
    profile_acceleration=108, profile_velocity=112, goal_position=116,
)
SIZE = dict(return_delay=1, drive_mode=1, operating_mode=1, pwm_limit=2, current_limit=2,
            velocity_limit=4, max_position=4, min_position=4, torque_enable=1,
            hardware_error=1, velocity_i=2, velocity_p=2, position_d=2, position_i=2,
            position_p=2, ff2=2, ff1=2, goal_pwm=2, goal_current=2, goal_velocity=4,
            profile_acceleration=4, profile_velocity=4, goal_position=4)

# One contiguous sync read: realtime_tick(120) .. present_temperature(146)
STATE_ADDR, STATE_LEN = 120, 27
STATE_FIELDS = ("tick_ms", "moving", "pwm", "current", "velocity", "position", "voltage", "temp")

RAD_PER_TICK = 2 * math.pi / 4096
RAD_S_PER_UNIT = 0.229 * 2 * math.pi / 60
A_PER_UNIT = 2.69e-3
DUTY_PER_UNIT = 0.00113
OPMODE_NAMES = {0: "current", 1: "velocity", 3: "position", 4: "ext_position",
                5: "current_position", 16: "pwm"}


def _signed(v: int, bits: int) -> int:
    return v - (1 << bits) if v >= 1 << (bits - 1) else v


class DxlError(RuntimeError):
    pass


class Bus:
    def __init__(self, port: str, baudrate: int, ids: list[int]):
        self.ids = list(ids)
        self.comm_errors = 0
        self.port = PortHandler(port)
        self.ph = PacketHandler(2.0)
        if not self.port.openPort():
            raise DxlError(f"cannot open {port}")
        if not self.port.setBaudRate(baudrate):
            raise DxlError(f"cannot set baudrate {baudrate}")
        self._sr = GroupSyncRead(self.port, self.ph, STATE_ADDR, STATE_LEN)
        for i in self.ids:
            self._sr.addParam(i)
        self._sw = GroupSyncWrite(self.port, self.ph, ADDR["goal_position"], 4)

    def close(self) -> None:
        self.port.closePort()

    # ---- single-register access -------------------------------------------------
    def _check(self, i, res, err, what):
        if res != COMM_SUCCESS:
            raise DxlError(f"id {i} {what}: {self.ph.getTxRxResult(res)}")
        if err:
            raise DxlError(f"id {i} {what}: {self.ph.getRxPacketError(err)}")

    def _retry(self, f, tries=3):
        for k in range(tries):
            try:
                return f()
            except DxlError:
                self.comm_errors += 1
                self.port.clearPort()
                if k == tries - 1:
                    raise

    def read(self, i: int, name: str) -> int:
        size = SIZE[name]
        fn = {1: self.ph.read1ByteTxRx, 2: self.ph.read2ByteTxRx, 4: self.ph.read4ByteTxRx}[size]

        def once():
            v, res, err = fn(self.port, i, ADDR[name])
            self._check(i, res, err, f"read {name}")
            return _signed(v, 8 * size) if size > 1 else v
        return self._retry(once)

    def write(self, i: int, name: str, value: int) -> None:
        size = SIZE[name]
        fn = {1: self.ph.write1ByteTxRx, 2: self.ph.write2ByteTxRx, 4: self.ph.write4ByteTxRx}[size]

        def once():
            res, err = fn(self.port, i, ADDR[name], int(value) & ((1 << (8 * size)) - 1))
            self._check(i, res, err, f"write {name}")
        self._retry(once)

    def ping_all(self) -> dict[int, int]:
        out = {}
        for i in self.ids:
            model, res, err = self.ph.ping(self.port, i)
            self._check(i, res, err, "ping")
            out[i] = model
        return out

    def control_table_hex(self, i: int) -> str:
        data, res, err = self.ph.readTxRx(self.port, i, 0, 148)
        self._check(i, res, err, "dump")
        return bytes(data).hex()

    def snapshot(self, i: int) -> dict:
        return {name: self.read(i, name) for name in ADDR}

    # ---- fast group access ------------------------------------------------------
    def read_state(self) -> np.ndarray:
        """Raw state, shape (n_ids, 8) in STATE_FIELDS order (signed raw units)."""
        res = self._sr.txRxPacket()
        if res != COMM_SUCCESS:
            self.comm_errors += 1
            self.port.clearPort()          # drop any partial packet before the next transaction
            raise DxlError(f"sync read: {self.ph.getTxRxResult(res)}")
        out = np.empty((len(self.ids), len(STATE_FIELDS)))
        for k, i in enumerate(self.ids):
            if not self._sr.isAvailable(i, STATE_ADDR, STATE_LEN):
                raise DxlError(f"sync read: id {i} missing")
            g = self._sr.getData
            out[k] = (g(i, 120, 2), g(i, 122, 1), _signed(g(i, 124, 2), 16),
                      _signed(g(i, 126, 2), 16), _signed(g(i, 128, 4), 32),
                      _signed(g(i, 132, 4), 32), g(i, 144, 2), g(i, 146, 1))
        return out

    def write_goal_positions(self, ticks: dict[int, int]) -> None:
        self._sw.clearParam()
        for i, t in ticks.items():
            self._sw.addParam(i, list((int(t) & 0xFFFFFFFF).to_bytes(4, "little")))
        res = self._sw.txPacket()
        if res != COMM_SUCCESS:
            raise DxlError(f"sync write: {self.ph.getTxRxResult(res)}")


def ftdi_latency_ms(port: str) -> int | None:
    """Windows FTDI driver latency timer for a COM port (None if unknown)."""
    try:
        import winreg
        root = r"SYSTEM\CurrentControlSet\Enum\FTDIBUS"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root) as k:
            for n in range(winreg.QueryInfoKey(k)[0]):
                sub = winreg.EnumKey(k, n)
                try:
                    with winreg.OpenKey(k, sub + r"\0000\Device Parameters") as p:
                        if winreg.QueryValueEx(p, "PortName")[0].upper() == port.upper():
                            return int(winreg.QueryValueEx(p, "LatencyTimer")[0])
                except OSError:
                    continue
    except Exception:
        return None
    return None
