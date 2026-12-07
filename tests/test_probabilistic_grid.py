
import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from environment import Environment
from lidar import LiDAR
from probabilistic_grid import ProbabilisticGrid
from probability import log_odds_to_probability, probability_to_log_odds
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


def test_lidar_wall_hits_occupy_boundary_cells():
    environment = Environment()
    robot = Robot(x=5, y=5)
    lidar = LiDAR()

    for angle, gx, gy in [(0, 39, 20), (90, 20, 39), (180, 0, 20), (270, 20, 0)]:
        grid = ProbabilisticGrid()
        distance, hit = lidar.cast_ray(robot, environment, angle)
        assert (distance, hit) == (5.0, True)
        grid.update_ray(robot, angle, distance, hit)
        assert np.isclose(grid.get_probability_map()[gy, gx], 0.7)


def test_lidar_checks_obstacle_at_exact_maximum_range():
    environment = Environment()
    environment.add_obstacle(2, 0.5, 0.5, 1)
    lidar = LiDAR(max_range=1, resolution=0.3)

    assert lidar.cast_ray(Robot(x=1, y=1), environment, 0) == (1, True)


def test_ray_beyond_partial_edge_cell_does_not_mark_it_occupied():
    grid = ProbabilisticGrid(width=1.1, height=2, resolution=1)
    grid.update_ray(Robot(x=0.5, y=0.5), 0, 0.75, True)

    assert np.isclose(grid.get_probability_map()[0, 1], 0.3)


def test_scalar_probability_conversion_at_limits():
    assert log_odds_to_probability(probability_to_log_odds(0)) == 0
    assert log_odds_to_probability(probability_to_log_odds(1)) == 1
    assert log_odds_to_probability(-1000) == 0
    assert log_odds_to_probability(1000) == 1
