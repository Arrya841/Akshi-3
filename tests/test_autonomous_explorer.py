import sys
import math

from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from autonomous_explorer import AutonomousExplorer
from robot_motion import Robot
from probabilistic_grid import ProbabilisticGrid

class FakeEnvironment:

    def is_collision(self, x, y):
        return False

    def is_outside(self, x, y):
        return False

class FakeLiDAR:

    def cast_ray(self, robot, environment, angle):
        return 2.0, True

def make_explorer():

    return AutonomousExplorer(
        robot=Robot(x=1.125, y=1.125, theta=0),
        lidar=FakeLiDAR(),
        grid=ProbabilisticGrid(),
        environment=FakeEnvironment(),
        angular_step=45
    )

def test_scan_count():

    explorer = make_explorer()

    readings = explorer.scan_environment()

    assert len(readings) == 8

def test_map_update():

    explorer = make_explorer()

    before = explorer.grid.get_total_entropy()

    explorer.update_map()

    after = explorer.grid.get_total_entropy()

    assert after < before

def test_robot_movement():

    explorer = make_explorer()

    success = explorer.move_to(
        (2.125, 2.125)
    )

    assert success

    assert np.isclose(
        explorer.robot.x, 2.125
    )

    assert np.isclose(
        explorer.robot.y, 2.125
    )

    assert np.isclose(
        explorer.total_distance,
        math.sqrt(2)
    )

def test_statistics():

    explorer = make_explorer()

    stats, entropy = explorer.record_statistics()

    assert stats["coverage"] == 0

    assert np.isclose(entropy, 1600)

def test_blocked_movement():

    explorer = make_explorer()

    explorer.environment.is_collision = (
        lambda x, y: True
    )

    success = explorer.move_to(
        (2.125, 2.125)
    )

    assert not success
    assert explorer.total_distance == 0

def test_single_step_execution():

    explorer = make_explorer()

    destination = {
        "path": [
            (1.125, 1.125),
            (1.375, 1.125),
            (1.625, 1.125)
        ]
    }

    assert explorer.execute_next_movement(
        destination
    )

    assert np.isclose(
        explorer.robot.x, 1.375
    )

    assert len(explorer.path) == 2
