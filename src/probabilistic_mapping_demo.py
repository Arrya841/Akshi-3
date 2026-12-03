
import matplotlib.pyplot as plt

from robot_motion import Robot
from environment import Environment
from lidar import LiDAR
from probabilistic_grid import ProbabilisticGrid


def main():

    # Create the simulated environment
    env = Environment(width=10, height=10)

    env.add_obstacle(3, 3, 2, 2)
    env.add_obstacle(7, 1, 1, 4)
    env.add_obstacle(2, 7, 4, 1)

    # Initialize robot
    robot = Robot(x=1, y=1, theta=0)

    # Initialize LiDAR sensor
    lidar = LiDAR(
        max_range=10,
        resolution=0.05
    )

    # Initialize probabilistic map
    grid = ProbabilisticGrid(
        width=10,
        height=10,
        resolution=0.25
    )

    # Predefined scanning positions
    positions = [
        (1, 1),
        (3, 1),
        (5, 1),
        (6, 3),
        (6, 6),
        (3, 6),
        (1, 6)
    ]

    path = []
    coverage_history = []

    initial_stats = grid.get_map_statistics()
    coverage_history.append(initial_stats["coverage"])

    for i, (x, y) in enumerate(positions):

        # Update robot position
        robot.x = x
        robot.y = y

        path.append((x, y))

        # Collect LiDAR measurements
        readings = lidar.scan(robot, env)

        # Update probabilistic occupancy map
        grid.update_scan(robot, readings)

        # Calculate mapping statistics
        stats = grid.get_map_statistics()

        coverage_history.append(stats["coverage"])

        print("-" * 45)
        print(f"Scan Number: {i + 1}")
        print(f"Robot Position: ({x}, {y})")
        print(f"LiDAR Readings: {len(readings)}")
        print(f"Free Cells: {stats['free']}")
        print(f"Occupied Cells: {stats['occupied']}")
        print(f"Uncertain Cells: {stats['uncertain']}")
        print(f"Total Cells: {stats['total']}")
        print(f"Map Coverage: {stats['coverage']:.2f}%")

    # Visualize final map
    grid.plot(path)

    # Visualize map coverage progression
    plt.figure(figsize=(9, 5))

    plt.plot(
        range(len(coverage_history)),
        coverage_history,
        marker="o"
    )

    plt.xlabel("Number of Scans")
    plt.ylabel("Map Coverage (%)")
    plt.title("Akshi-3 Mapping Progress")
    plt.ylim(0, 100)
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
