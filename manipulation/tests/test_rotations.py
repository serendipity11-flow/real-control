import numpy as np
import pytest

from src.rotations import from_axis_angle, multiply, orientation_error


@pytest.mark.parametrize("angle", [0.0, 1e-6, 0.3, -1.2, 3.0])
def test_orientation_error_recovers_a_known_rotation(angle: float) -> None:
    axis = np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5])
    start = from_axis_angle(np.array([0.0, 1.0, 0.0]), 0.7)
    desired = multiply(from_axis_angle(axis, angle), start)
    np.testing.assert_allclose(orientation_error(desired, start), axis * angle, atol=1e-9)


def test_orientation_error_ignores_the_quaternion_sign() -> None:
    a = from_axis_angle(np.array([0.0, 0.0, 1.0]), 0.2)
    b = from_axis_angle(np.array([0.0, 0.0, 1.0]), 0.5)
    np.testing.assert_allclose(orientation_error(-b, a), orientation_error(b, a), atol=1e-12)
