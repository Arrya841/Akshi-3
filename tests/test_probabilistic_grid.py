
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from probabilistic_grid import ProbabilisticGrid
from robot_motion import Robot


def test_initial_probability():

    grid = ProbabilisticGrid()

    assert np.allclose(
        grid.get_probability_map(), 0.5
    )


def test_occupied_update():

    grid = ProbabilisticGrid(resolution=1)

    grid.update_cell(2, 3, True)

    assert np.isclose(
        grid.get_probability_map()[3, 2], 0.7
    )


def test_free_update():

    grid = ProbabilisticGrid(resolution=1)

    grid.update_cell(2, 3, False)

    assert np.isclose(
        grid.get_probability_map()[3, 2], 0.3
    )


def test_conflicting_observations():

    grid = ProbabilisticGrid(resolution=1)

    grid.update_cell(2, 3, True)
    grid.update_cell(2, 3, False)

    assert np.isclose(
        grid.get_probability_map()[3, 2], 0.5
    )


def test_clamping():

    grid = ProbabilisticGrid(resolution=1)

    for _ in range(100):
        grid.update_cell(2, 3, True)

    assert grid.log_odds[3, 2] == 5


def test_ray_mapping():

    grid = ProbabilisticGrid(resolution=1)
    robot = Robot(x=1, y=1)

    grid.update_ray(robot, 0, 4, True)

    probabilities = grid.get_probability_map()

    assert np.allclose(probabilities[1, 1:5], 0.3)

    assert np.isclose(probabilities[1, 5], 0.7)

    assert np.isclose(probabilities[1, 6], 0.5)


def test_out_of_bounds():

    grid = ProbabilisticGrid(
        width=10,
        height=5,
        resolution=1
    )

    grid.update_cell(-1, 0, True)
    grid.update_cell(10, 0, True)
    grid.update_cell(0, 5, False)

    assert np.allclose(grid.log_odds, 0)


def test_map_statistics():

    grid = ProbabilisticGrid(
        width=10,
        height=10,
        resolution=1
    )

    grid.update_cell(1, 1, True)
    grid.update_cell(2, 2, False)

    stats = grid.get_map_statistics()

    assert stats["occupied"] == 1
    assert stats["free"] == 1
    assert stats["uncertain"] == 98
    assert stats["total"] == 100
    assert np.isclose(stats["coverage"], 2.0)
