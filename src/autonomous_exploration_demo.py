import matplotlib.pyplot as plt

if __package__:
    from .robot_motion import Robot
    from .environment import Environment
    from .lidar import LiDAR
    from .probabilistic_grid import ProbabilisticGrid
    from .autonomous_explorer import AutonomousExplorer
else:
    from robot_motion import Robot
    from environment import Environment
    from lidar import LiDAR
    from probabilistic_grid import ProbabilisticGrid
    from autonomous_explorer import AutonomousExplorer

def main():

    env = Environment(
        width=10,
        height=10
    )

    env.add_obstacle(3, 3, 2, 2)
    env.add_obstacle(7, 1, 1, 4)
    env.add_obstacle(2, 7, 4, 1)

    robot = Robot(
        x=1.125,
        y=1.125,
        theta=0
    )

    lidar = LiDAR(
        max_range=5,
        resolution=0.05
    )

    grid = ProbabilisticGrid(
        width=10,
        height=10,
        resolution=0.25
    )

    explorer = AutonomousExplorer(
        robot=robot,
        lidar=lidar,
        grid=grid,
        environment=env,
        max_steps=100,
        max_range=5,
        accuracy=0.7,
        angular_step=5,
        travel_penalty=0.3,
        robot_radius=0.0,
        safety_margin=0.0,
        min_cluster_size=1
    )

    # Start autonomous exploration
    explorer.run(
        target_coverage=90.0
    )

    # Visualize the discovered occupancy map
    grid.plot(explorer.path)

    # Visualize remaining uncertainty
    grid.plot_entropy()

    # Coverage progression
    plt.figure(figsize=(9, 5))

    plt.plot(
        explorer.coverage_history,
        marker="."
    )

    plt.xlabel("Number of Scans")
    plt.ylabel("Coverage (%)")
    plt.title("Autonomous Exploration Coverage")
    plt.ylim(0, 100)
    plt.grid(True)
    plt.tight_layout()

    # Entropy progression
    plt.figure(figsize=(9, 5))

    plt.plot(
        explorer.entropy_history,
        marker="."
    )

    plt.xlabel("Number of Scans")
    plt.ylabel("Total Entropy (bits)")
    plt.title("Map Uncertainty During Exploration")
    plt.grid(True)
    plt.tight_layout()

    # Information collected per scan
    plt.figure(figsize=(9, 5))

    plt.bar(
        range(
            1,
            len(explorer.information_gain_history) + 1
        ),
        explorer.information_gain_history
    )

    plt.axhline(0, color="black")

    plt.xlabel("Scan Number")
    plt.ylabel("Entropy Reduction (bits)")
    plt.title("Observed Information per Scan")
    plt.grid(True, axis="y")
    plt.tight_layout()

    # Selected destination utility
    plt.figure(figsize=(9, 5))

    plt.plot(
        range(
            1,
            len(explorer.utility_history) + 1
        ),
        explorer.utility_history
    )

    plt.xlabel("Movement Decision")
    plt.ylabel("Utility")
    plt.title("Exploration Decision Utility")
    plt.grid(True)
    plt.tight_layout()

    plt.show()

if __name__ == "__main__":
    main()
