from robot_motion import Robot
from environment import Environment
from lidar import LiDAR
from occupancy_grid import OccupancyGrid


def main():

    env = Environment(width=10, height=10)

    env.add_obstacle(3, 3, 2, 2)
    env.add_obstacle(7, 1, 1, 4)
    env.add_obstacle(2, 7, 4, 1)

    robot = Robot(x=1, y=1, theta=0)

    lidar = LiDAR(
        max_range=10,
        resolution=0.05
    )

    grid = OccupancyGrid(
        width=10,
        height=10,
        resolution=0.25
    )

    readings = lidar.scan(robot, env)

    grid.update_scan(robot, readings)

    print("LiDAR readings:", len(readings))
    print("Unknown cells:", (grid.grid == -1).sum())
    print("Free cells:", (grid.grid == 0).sum())
    print("Occupied cells:", (grid.grid == 1).sum())

    grid.plot()


if __name__ == "__main__":
    main()


