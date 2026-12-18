"""Read-only bus check: python -m omx.status  (never enables torque)."""
from __future__ import annotations

import time

import numpy as np

from .arm import Arm, load_config
from .dxl import OPMODE_NAMES, Bus, ftdi_latency_ms


def main() -> int:
    cfg = load_config()
    arm = Arm(cfg)
    bus = Bus(cfg["bus"]["port"], cfg["bus"]["baudrate"], arm.ids)
    try:
        models = bus.ping_all()
        si = arm.to_si(bus.read_state())
        print(f"{'motor':8s} {'id':>3s} {'model':>5s} {'mode':>16s} {'torque':>6s} {'q[rad]':>8s} "
              f"{'I[A]':>6s} {'V':>5s} {'T':>4s} {'hwerr':>5s}")
        for k, m in enumerate(arm.motors):
            print(f"{m.name:8s} {m.id:3d} {models[m.id]:5d} "
                  f"{OPMODE_NAMES.get(bus.read(m.id, 'operating_mode'), '?'):>16s} "
                  f"{bus.read(m.id, 'torque_enable'):6d} {si['q'][k]:8.3f} {si['current'][k]:6.3f} "
                  f"{si['voltage'][k]:5.1f} {si['temp'][k]:4.0f} {bus.read(m.id, 'hardware_error'):5d}")
        tip = arm.tip_xyz(si["q"][:4])[0]
        print(f"tip (FK) = {np.round(tip, 3)} m")
        n, t0 = 200, time.perf_counter()
        for _ in range(n):
            bus.read_state()
        rt = (time.perf_counter() - t0) / n
        lat = ftdi_latency_ms(cfg["bus"]["port"])
        print(f"sync read: {rt * 1e3:.2f} ms/read -> max ~{1 / rt:.0f} Hz; FTDI latency timer = {lat} ms")
    finally:
        bus.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
