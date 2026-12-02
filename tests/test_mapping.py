
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from bresenham import bresenham
from occupancy_grid import OccupancyGrid
from robot_motion import Robot


def test_horizontal_line():
    assert bresenham(0, 0, 4, 0) == [
        (0, 0), (1, 0), (2, 0),
        (3, 0), (4, 0)
    ]


def test_vertical_line():
    assert bresenham(0, 0, 0, 3) == [
        (0, 0), (0, 1), (0, 2), (0, 3)
    ]


def test_steep_line():
    points = bresenham(0, 0, 3, 7)

    assert points[0] == (0, 0)
    assert points[-1] == (3, 7)
    assert len(points) == 8


def test_reverse_line():
    points = bresenham(7, 4, 1, 1)

    assert points[0] == (7, 4)
    assert points[-1] == (1, 1)
    assert len(points) == 7


def test_mapping_hit():

    robot = Robot(x=1, y=1)
    grid = OccupancyGrid(resolution=1)

    grid.update_ray(robot, 0, 4, True)

    assert grid.grid[1].tolist() == [
        -1, 0, 0, 0, 0, 1, -1, -1, -1, -1
    ]


def test_mapping_no_hit():

    robot = Robot(x=1, y=1)
    grid = OccupancyGrid(resolution=1)

    grid.update_ray(robot, 0, 4, False)

    assert grid.grid[1, 5] == 0


def test_zero_distance():

    robot = Robot(x=1, y=1)
    grid = OccupancyGrid(resolution=1)

    grid.update_ray(robot, 0, 0, True)

    assert grid.grid[1, 1] == 1


def test_world_to_grid():

    grid = OccupancyGrid(resolution=0.5)

    assert grid.world_to_grid(3.2, 4.7) == (6, 9)
