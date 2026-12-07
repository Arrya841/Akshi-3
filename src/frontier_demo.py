import numpy as np
import matplotlib.pyplot as plt

if __package__:
    from .robot_motion import Robot
    from .environment import Environment
    from .lidar import LiDAR
    from .probabilistic_grid import ProbabilisticGrid
    from .exploration import score_frontiers
else:
    from robot_motion import Robot
    from environment import Environment
    from lidar import LiDAR
    from probabilistic_grid import ProbabilisticGrid
    from exploration import score_frontiers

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

    grid = ProbabilisticGrid(
        width=10,
        height=10,
        resolution=0.25
    )

    # Construct a partial map
    positions = [
        (1, 1),
        (3, 1),
        (5, 1)
    ]

    for x, y in positions:

        robot.x = x
        robot.y = y

        readings = lidar.scan(robot, env)

        grid.update_scan(robot, readings)

    # Detect and score exploration destinations
    candidates, frontier_mask = score_frontiers(
        grid,
        robot,
        max_range=5,
        accuracy=0.7,
        angular_step=45,
        travel_penalty=0.3,
        min_cluster_size=3
    )

    print("=" * 50)
    print("AKSHI-3 FRONTIER EXPLORATION")
    print("=" * 50)

    print(
        "Frontier cells:",
        np.sum(frontier_mask)
    )

    print("Candidate clusters:", len(candidates))

    for i, candidate in enumerate(candidates):

        print(
            f"Candidate {i + 1} | "
            f"Position: {candidate['world_position']} | "
            f"Gain: {candidate['gain']:.4f} | "
            f"Distance: {candidate['distance']:.2f} | "
            f"Utility: {candidate['utility']:.4f}"
        )

    # Plot occupancy map
    probabilities = grid.get_probability_map()

    plt.figure(figsize=(9, 9))

    plt.imshow(
        probabilities,
        origin="lower",
        cmap="gray_r",
        vmin=0,
        vmax=1,
        extent=[
            0, grid.cols * grid.resolution,
            0, grid.rows * grid.resolution
        ],
        interpolation="nearest"
    )

    # Plot every frontier cell
    fy, fx = np.where(frontier_mask)

    plt.scatter(
        (fx + 0.5) * grid.resolution,
        (fy + 0.5) * grid.resolution,
        color="orange",
        s=12,
        label="Frontier"
    )

    # Plot candidate positions
    for candidate in candidates:

        x, y = candidate["world_position"]

        plt.scatter(
            x, y,
            color="green",
            s=60
        )

    # Highlight the best candidate
    if candidates:

        best = candidates[0]

        bx, by = best["world_position"]

        plt.scatter(
            bx, by,
            color="red",
            marker="*",
            s=220,
            label="Best Candidate"
        )

        print("\nBest exploration destination:")
        print(best["world_position"])

    # Current robot position
    plt.scatter(
        robot.x,
        robot.y,
        color="blue",
        s=100,
        label="Robot"
    )

    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title("Akshi-3 Frontier Detection")
    plt.legend()
    plt.grid(alpha=0.2)

    plt.show()

if __name__ == "__main__":
    main()
