from math import pi

import pytest

from src.robot_motion import Pose, step


def test_forward_motion_uses_world_heading():
    result = step(Pose(2, 3, pi / 2), speed=2, yaw_rate=0, dt=2)
    assert (result.x, result.y, result.heading) == pytest.approx((2, 7, pi / 2))


@pytest.mark.parametrize("direction", [-1, 1])
def test_quarter_circle(direction):
    result = step(Pose(), speed=2, yaw_rate=direction, dt=pi / 2)
    assert (result.x, result.y, result.heading) == pytest.approx(
        (2, direction * 2, direction * pi / 2)
    )


def test_turn_in_place():
    assert step(Pose(2, 3, 1), speed=0, yaw_rate=0.5, dt=2) == Pose(2, 3, 2)


def test_zero_duration_preserves_pose():
    pose = Pose(2, 3, 1)
    assert step(pose, speed=2, yaw_rate=1, dt=0) == pose


def test_nearly_straight_motion():
    result = step(Pose(), speed=2, yaw_rate=1e-14, dt=1)
    assert (result.x, result.y) == pytest.approx((2, 0))


def test_negative_duration_is_rejected():
    with pytest.raises(ValueError, match="nonnegative"):
        step(Pose(), speed=2, yaw_rate=1, dt=-1)
