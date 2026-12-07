import matplotlib.pyplot as plt
from robot_motion import Robot
from environment import Environment
from lidar import LiDAR
from probabilistic_grid import ProbabilisticGrid


def main():

    # Initialize environment
    env = Environment(width=10, height=10)

    env.add_obstacle(3, 3, 2, 2)
    env.add_obstacle(7, 1, 1, 4)
    env.add_obstacle(2, 7, 4, 1)

    # Initialize robot
    robot = Robot(x=1, y=1, theta=0)

    # Initialize LiDAR
    lidar = LiDAR(
        max_range=10,
        resolution=0.05
    )

    # Initialize probabilistic grid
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

    # Store historical data
    path = []
    coverage_history = []
    entropy_history = []
    average_entropy_history = []
    entropy_reduction_history = []

    # Store initial conditions
    initial_stats = grid.get_map_statistics()
    initial_entropy = grid.get_total_entropy()

    coverage_history.append(initial_stats["coverage"])
    entropy_history.append(initial_entropy)
    average_entropy_history.append(grid.get_average_entropy())

    # Mapping loop
    for i, (x, y) in enumerate(positions):

        robot.x = x
        robot.y = y

        path.append((x, y))

        # Entropy before observation
        entropy_before = grid.get_total_entropy()

        # Collect LiDAR readings
        readings = lidar.scan(robot, env)

        # Update probabilistic map
        grid.update_scan(robot, readings)

        # Entropy after observation
        entropy_after = grid.get_total_entropy()

        # Observed entropy reduction
        entropy_reduction = entropy_before - entropy_after

        # Calculate statistics
        stats = grid.get_map_statistics()
        avg_entropy = grid.get_average_entropy()

        # Store historical data
        coverage_history.append(stats["coverage"])
        entropy_history.append(entropy_after)
        average_entropy_history.append(avg_entropy)
        entropy_reduction_history.append(entropy_reduction)

        # Display statistics
        print("=" * 50)
        print(f"Scan Number: {i + 1}")
        print(f"Robot Position: ({x}, {y})")
        print(f"LiDAR Readings: {len(readings)}")

        print("\nMapping Statistics:")
        print(f"Free Cells: {stats['free']}")
        print(f"Occupied Cells: {stats['occupied']}")
        print(f"Uncertain Cells: {stats['uncertain']}")
        print(f"Map Coverage: {stats['coverage']:.2f}%")

        print("\nInformation Statistics:")
        print(f"Entropy Before: {entropy_before:.4f} bits")
        print(f"Entropy After: {entropy_after:.4f} bits")
        print(f"Entropy Reduction: {entropy_reduction:.4f} bits")
        print(f"Average Entropy: {avg_entropy:.4f}")

    # Final statistics
    final_entropy = grid.get_total_entropy()

    total_entropy_reduction = initial_entropy - final_entropy

    uncertainty_reduction = (
        total_entropy_reduction / initial_entropy
    ) * 100

    print("\n" + "=" * 50)
    print("FINAL MAPPING REPORT")
    print("=" * 50)

    print(f"Total Scans: {len(positions)}")
    print(f"Initial Entropy: {initial_entropy:.4f} bits")
    print(f"Final Entropy: {final_entropy:.4f} bits")
    print(f"Total Entropy Reduction: {total_entropy_reduction:.4f} bits")
    print(f"Uncertainty Reduction: {uncertainty_reduction:.2f}%")
    print(f"Final Coverage: {coverage_history[-1]:.2f}%")

    # Plot occupancy map
    grid.plot(path)

    # Plot entropy map
    grid.plot_entropy()

    # Plot expected information gain
    grid.plot_information_gain(accuracy=0.7)

    # Plot coverage progression
    plt.figure(figsize=(9, 5))
    plt.plot(
        range(len(coverage_history)),
        coverage_history,
        marker="o"
    )
    plt.xlabel("Number of Scans")
    plt.ylabel("Map Coverage (%)")
    plt.title("Map Coverage Progression")
    plt.ylim(0, 100)
    plt.grid(True)
    plt.tight_layout()

    # Plot total entropy progression
    plt.figure(figsize=(9, 5))
    plt.plot(
        range(len(entropy_history)),
        entropy_history,
        marker="o"
    )
    plt.xlabel("Number of Scans")
    plt.ylabel("Total Entropy (bits)")
    plt.title("Map Uncertainty Progression")
    plt.grid(True)
    plt.tight_layout()

    # Plot average entropy
    plt.figure(figsize=(9, 5))
    plt.plot(
        range(len(average_entropy_history)),
        average_entropy_history,
        marker="o"
    )
    plt.xlabel("Number of Scans")
    plt.ylabel("Average Entropy (bits/cell)")
    plt.title("Normalized Map Uncertainty")
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.tight_layout()

    # Plot entropy reduction per scan
    plt.figure(figsize=(9, 5))
    plt.bar(
        range(1, len(entropy_reduction_history) + 1),
        entropy_reduction_history
    )
    plt.axhline(0, color="black")
    plt.xlabel("Scan Number")
    plt.ylabel("Entropy Reduction (bits)")
    plt.title("Information Collected per Scan")
    plt.grid(True, axis="y")
    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()

