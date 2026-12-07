import sys
import math
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from path_planning import (
    astar,
    octile_distance,
    build_traversable_map
)

def test_straight_path():

    grid = np.ones((5, 5), dtype=bool)

    path, cost = astar(grid, (0, 0), (4, 0))

    assert path[0] == (0, 0)
    assert path[-1] == (4, 0)
    assert np.isclose(cost, 4)

def test_diagonal_path():

    grid = np.ones((5, 5), dtype=bool)

    path, cost = astar(grid, (0, 0), (4, 4))

    assert np.isclose(cost, 4 * math.sqrt(2))

def test_obstacle_avoidance():

    grid = np.ones((7, 7), dtype=bool)

    grid[1:6, 3] = False

    path, cost = astar(grid, (1, 3), (5, 3))

    assert path is not None

    for x, y in path:
        assert grid[y, x]

    assert cost > 4

def test_unreachable_goal():

    grid = np.ones((5, 5), dtype=bool)

    grid[:, 2] = False

    path, cost = astar(grid, (0, 0), (4, 4))

    assert path is None
    assert math.isinf(cost)

def test_corner_cutting():

    grid = np.array([
        [True, False],
        [False, True]
    ])

    path, cost = astar(grid, (0, 0), (1, 1))

    assert path is None

def test_same_start_goal():

    grid = np.ones((5, 5), dtype=bool)

    path, cost = astar(grid, (2, 2), (2, 2))

    assert path == [(2, 2)]
    assert cost == 0

def test_octile_heuristic():

    h = octile_distance((0, 0), (5, 3))

    assert np.isclose(
        h, 2 + 3 * math.sqrt(2)
    )

def test_obstacle_inflation():

    probabilities = np.full((15, 15), 0.05)

    probabilities[7, 7] = 0.95

    traversable = build_traversable_map(
        probabilities,
        resolution=0.25,
        robot_radius=0.25
    )

    assert not traversable[7, 7]
    assert not traversable[7, 8]
    assert not traversable[8, 7]

def test_unknown_space_blocked():

    probabilities = np.full((5, 5), 0.5)

    traversable = build_traversable_map(
        probabilities,
        resolution=0.25
    )

    assert not np.any(traversable)
