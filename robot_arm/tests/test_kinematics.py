"""Offline checks: python -m pytest tests  (or python tests/test_kinematics.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omx.arm import Arm, load_config  # noqa: E402
from omx.kinematics import IKError, Kinematics  # noqa: E402

CFG = load_config()
K = Kinematics(CFG)


def test_fk_matches_arm_fk():
    rng = np.random.default_rng(0)
    q = rng.uniform(K.lo, K.hi, size=(500, 4))
    tip_old = Arm(CFG).fk_rz(q)["tip"]
    np.testing.assert_allclose(K.points_rz(q)["tip"], tip_old, atol=1e-12)


def test_ik_roundtrip():
    rng = np.random.default_rng(1)
    q = rng.uniform(K.lo, K.hi, size=(5000, 4))
    q = q[(q[:, 2] > -K.phi2 + 0.05)]           # elbow-up branch only (gamma = phi2 + q3 > 0)
    q = q[K.points_rz(q)["tip"][:, 0] > 0.02]   # tip in front of the base axis (else q1 flips by pi)
    n = 0
    for qi in q:
        p = K.fk(qi)
        q_ik = K.ik(*p, check_limits=False)
        np.testing.assert_allclose(K.fk(q_ik), p, atol=1e-9)
        np.testing.assert_allclose(q_ik, qi, atol=1e-7)
        n += 1
    assert n > 1000


def test_known_pose():
    # q = 0: link2 up (with 24 mm forward offset), links 3+4 horizontal forward
    p = K.fk(np.zeros(4))
    np.testing.assert_allclose(p, [0.012 + 0.024 + 0.124 + 0.126, 0, 0.077 + 0.128, 0], atol=1e-12)


def test_unreachable():
    try:
        K.ik(0.6, 0, 0.1, 0)
    except IKError:
        return
    raise AssertionError("expected IKError")


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
