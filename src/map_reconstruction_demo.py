import numpy as np
import matplotlib.pyplot as plt

if __package__:
    from .robot_motion import Robot
    from .environment import Environment
    from .lidar import LiDAR
    
    from .pose_graph import (
        relative_pose,
        compose_pose,
        normalize_angle
    )
    
    from .robust_pose_graph import RobustPoseGraph
    from .scan_archive import ScanArchive
    from .map_reconstruction import MapReconstructor
    from .map_evaluation import evaluate_map
else:
    from robot_motion import Robot
    from environment import Environment
    from lidar import LiDAR
    
    from pose_graph import (
        relative_pose,
        compose_pose,
        normalize_angle
    )
    
    from robust_pose_graph import RobustPoseGraph
    from scan_archive import ScanArchive
    from map_reconstruction import MapReconstructor
    from map_evaluation import evaluate_map

def create_environment():

    env = Environment(
        width=10,
        height=10
    )

    obstacles = [
        (3, 3, 2, 2),
        (7, 2, 1, 4),
        (2, 7, 4, 1)
    ]

    for obstacle in obstacles:

        env.add_obstacle(*obstacle)

    return env, obstacles

def create_trajectory():

    poses = []

    for k in range(12):

        poses.append(
            (1 + 0.5 * k, 1, 0)
        )

    for k in range(12):

        poses.append(
            (7, 1 + 0.5 * k, np.pi / 2)
        )

    for k in range(12):

        poses.append(
            (7 - 0.5 * k, 6.5, np.pi)
        )

    for k in range(11):

        poses.append(
            (1, 6.5 - 0.5 * k, -np.pi / 2)
        )

    poses.append((1, 1, 0))

    # Keep the right-hand trajectory clear
    # of the obstacle between x=7 and x=8.
    poses = np.asarray(
        poses,
        dtype=np.float64
    )

    poses[:, 0] = np.minimum(
        poses[:, 0], 6.5
    )

    return poses

def capture_scan(lidar, robot, env):

    readings = []

    # Dense scan using world-relative angles.
    for angle in range(0, 360, 5):

        distance, hit = lidar.cast_ray(
            robot,
            env,
            angle
        )

        readings.append((
            angle,
            distance,
            hit
        ))

    return readings

def create_truth_grid(grid, obstacles):

    truth = np.zeros(
        (grid.rows, grid.cols),
        dtype=bool
    )

    for gy in range(grid.rows):

        for gx in range(grid.cols):

            x = (gx + 0.5) * grid.resolution
            y = (gy + 0.5) * grid.resolution

            for ox, oy, width, height in obstacles:

                if (
                    ox <= x <= ox + width
                    and oy <= y <= oy + height
                ):

                    truth[gy, gx] = True
                    break

    return truth

def main():

    rng = np.random.default_rng(42)

    env, obstacles = create_environment()

    true_poses = create_trajectory()

    lidar = LiDAR(
        max_range=5.0,
        resolution=0.05
    )

    archive = ScanArchive()

    graph = RobustPoseGraph(
        kernel="huber",
        delta=2.8
    )

    graph.add_pose(true_poses[0])

    odom_std = np.array([
        0.07,
        0.07,
        np.radians(2)
    ])

    odom_information = np.diag(
        1 / odom_std ** 2
    )

    # Generate noisy pose graph.
    for i in range(1, len(true_poses)):

        measurement = relative_pose(
            true_poses[i - 1],
            true_poses[i]
        )

        measurement += rng.normal(
            0, odom_std
        )

        measurement[2] = normalize_angle(
            measurement[2]
        )

        pose = compose_pose(
            graph.poses[-1],
            measurement
        )

        graph.add_pose(pose)

        graph.add_constraint(
            i - 1,
            i,
            measurement,
            information=odom_information
        )

    # Generate and archive raw sensor scans.
    for pose_id, pose in enumerate(true_poses):

        robot = Robot(
            x=float(pose[0]),
            y=float(pose[1]),
            theta=float(np.degrees(pose[2]))
        )

        readings = capture_scan(
            lidar,
            robot,
            env
        )

        archive.add_scan(
            pose_id,
            readings,
            heading_deg=robot.theta,
            world_relative=True
        )

    before_poses = graph.get_poses()

    reconstructor = MapReconstructor(
        width=10,
        height=10,
        resolution=0.25
    )

    before = reconstructor.reconstruct(
        archive,
        before_poses
    )["grid"]

    # Add a simulated verified loop closure.
    graph.add_constraint(
        0,
        len(true_poses) - 1,
        relative_pose(
            true_poses[0],
            true_poses[-1]
        ),
        information=np.diag([
            1 / 0.05 ** 2,
            1 / 0.05 ** 2,
            1 / np.radians(2) ** 2
        ]),
        kind="loop_closure"
    )

    optimization = graph.optimize(
        max_iterations=100,
        verbose=False
    )

    after_poses = graph.get_poses()

    result = reconstructor.reconstruct(
        archive,
        after_poses
    )

    after = result["grid"]

    # Reference map made from perfect poses.
    reference = reconstructor.reconstruct(
        archive,
        true_poses
    )["grid"]

    print("=" * 50)
    print("AKSHI-3 MAP RECONSTRUCTION")
    print("=" * 50)

    print("Archived scans:", len(archive))

    print(
        "Reintegrated rays:",
        result["processed_rays"]
    )

    print(
        "Optimizer status:",
        optimization["status"]
    )

    truth = create_truth_grid(
        after,
        obstacles
    )

    # Compare against the true geometry.
    before_metrics = evaluate_map(
        before.get_probability_map(),
        truth
    )

    after_metrics = evaluate_map(
        after.get_probability_map(),
        truth
    )

    print("\nBEFORE OPTIMIZATION")

    for key, value in before_metrics.items():

        print(f"{key}: {value:.4f}")

    print("\nAFTER OPTIMIZATION")

    for key, value in after_metrics.items():

        print(f"{key}: {value:.4f}")

    # Compare against the ideal-pose map.
    reference_probability = (
        reference.get_probability_map()
    )

    for label, grid in [
        ("Before", before),
        ("After", after)
    ]:

        difference = (
            grid.get_probability_map()
            - reference_probability
        )

        probability_mae = np.mean(
            np.abs(difference)
        )

        print(
            f"{label} reference-map MAE: "
            f"{probability_mae:.4f}"
        )

    # Visualize the three maps.
    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 6)
    )

    datasets = [
        (before, before_poses, "Drifting map"),
        (after, after_poses, "Reconstructed map"),
        (reference, true_poses, "Ideal-pose map")
    ]

    for ax, (grid, poses, title) in zip(
        axes,
        datasets
    ):

        ax.imshow(
            grid.get_probability_map(),
            cmap="gray_r",
            origin="lower",
            extent=[0, 10, 0, 10],
            vmin=0,
            vmax=1
        )

        ax.plot(
            poses[:, 0],
            poses[:, 1],
            color="blue",
            linewidth=1.5
        )

        ax.set_title(title)

        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")

    plt.tight_layout()

    # Visualize probability disagreement
    # relative to the ideal-pose map.
    plt.figure(figsize=(8, 7))

    disagreement = np.abs(
        after.get_probability_map()
        - reference_probability
    )

    plt.imshow(
        disagreement,
        origin="lower",
        cmap="inferno",
        extent=[0, 10, 0, 10],
        vmin=0,
        vmax=1
    )

    plt.colorbar(
        label="Absolute probability difference"
    )

    plt.title(
        "Reconstructed Map Disagreement"
    )

    plt.tight_layout()

    plt.show()

if __name__ == "__main__":

    main()
