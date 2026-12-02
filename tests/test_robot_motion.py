import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

# Add src/ to Python's import path for this starter project
sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

from robot_motion import Robot
from sensor_simulation import Sensor
from odometry import calculate_error


def test_forward_movement():
    robot = Robot()
    robot.move(5)

    assert math.isclose(robot.x, 5.0)
    assert math.isclose(robot.y, 0.0, abs_tol=1e-9)


def test_turning():
    robot = Robot()
    robot.turn(450)

    assert robot.theta == 90


def test_square_path():
    robot = Robot()

    for _ in range(4):
        robot.move(5)
        robot.turn(90)

    assert math.isclose(robot.x, 0, abs_tol=1e-9)
    assert math.isclose(robot.y, 0, abs_tol=1e-9)
    assert len(robot.history) == 5


def test_plot_path_shows_start_and_end_when_they_overlap(monkeypatch):
    robot = Robot()
    for _ in range(4):
        robot.move(5)
        robot.turn(90)

    monkeypatch.setattr(plt, "show", lambda: None)
    robot.plot_path()
    start_marker, end_marker = plt.gca().collections
    start_position = start_marker.get_offsets()[0]
    end_position = end_marker.get_offsets()[0]

    assert all(
        math.isclose(float(start), float(end), abs_tol=1e-9)
        for start, end in zip(start_position, end_position)
    )
    assert len(start_marker.get_facecolors()) == 0
    assert start_marker.get_edgecolors()[0].tolist() != (
        end_marker.get_edgecolors()[0].tolist()
    )
    assert start_marker.get_paths()[0].vertices.tolist() != (
        end_marker.get_paths()[0].vertices.tolist()
    )
    plt.close()


def test_zero_noise():
    sensor = Sensor(noise_std=0, seed=42)

    assert sensor.measure(5.0) == 5.0


def test_position_error():
    true_robot = Robot(x=3, y=4)
    estimated_robot = Robot(x=0, y=0)

    assert calculate_error(true_robot, estimated_robot) == 5

