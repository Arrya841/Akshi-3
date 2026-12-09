import numpy as np
import matplotlib.pyplot as plt

if __package__:
    from .pose_graph import (
        relative_pose,
        compose_pose
    )

    from .point_cloud import rotation_matrix

    from .loop_closure_backend import (
        LoopClosureBackend
    )
else:
    from pose_graph import (
        relative_pose,
        compose_pose
    )

    from point_cloud import rotation_matrix

    from loop_closure_backend import (
        LoopClosureBackend
    )

def create_environment():

    wall_1 = np.column_stack([
        np.linspace(0, 8, 100),
        np.zeros(100)
    ])

    wall_2 = np.column_stack([
        np.full(100, 8),
        np.linspace(0, 8, 100)
    ])

    wall_3 = np.column_stack([
        np.linspace(0, 8, 100),
        np.full(100, 8)
    ])

    wall_4 = np.column_stack([
        np.zeros(100),
        np.linspace(0, 8, 100)
    ])

    obstacle = np.column_stack([
        np.full(30, 3),
        np.linspace(3, 5, 30)
    ])

    feature = np.column_stack([
        np.linspace(5, 6, 25),
        np.full(25, 2)
    ])

    return np.vstack([
        wall_1,
        wall_2,
        wall_3,
        wall_4,
        obstacle,
        feature
    ])

def create_trajectory():

    poses = []

    for k in range(10):
        poses.append((1 + 0.6 * k, 1, 0))

    for k in range(10):
        poses.append(
            (7, 1 + 0.6 * k, np.pi / 2)
        )

    for k in range(10):
        poses.append(
            (7 - 0.6 * k, 7, np.pi)
        )

    for k in range(10):
        poses.append(
            (1, 7 - 0.6 * k, -np.pi / 2)
        )

    poses.append((1, 1, 0))

    return np.array(poses)

def generate_cloud(
    environment,
    pose,
    rng,
    max_range=5.0
):

    # Ground-truth sensor simulation
    relative = environment - pose[:2]

    distances = np.linalg.norm(
        relative,
        axis=1
    )

    visible = distances < max_range

    points = relative[visible]

    # Convert world-relative points
    # into robot-local coordinates.
    R = rotation_matrix(pose[2])

    local_points = points @ R

    local_points += rng.normal(
        0,
        0.008,
        size=local_points.shape
    )

    rng.shuffle(local_points)

    return local_points

def rmse(true, estimated):

    difference = (
        true[:, :2] - estimated[:, :2]
    )

    return np.sqrt(
        np.mean(
            np.sum(difference ** 2, axis=1)
        )
    )

def main():

    rng = np.random.default_rng(42)

    environment = create_environment()

    true_poses = create_trajectory()

    backend = LoopClosureBackend(
        initial_pose=true_poses[0]
    )

    initial_cloud = generate_cloud(
        environment,
        true_poses[0],
        rng
    )

    backend.initialize(initial_cloud)

    odometry = [true_poses[0].copy()]

    odometry_std = np.array([
        0.08,
        0.08,
        np.radians(3)
    ])

    for i in range(1, len(true_poses)):

        measurement = relative_pose(
            true_poses[i - 1],
            true_poses[i]
        )

        measurement += rng.normal(
            0,
            odometry_std
        )

        odometry.append(
            compose_pose(
                odometry[-1],
                measurement
            )
        )

        cloud = generate_cloud(
            environment,
            true_poses[i],
            rng
        )

        result = backend.process_frame(
            measurement,
            cloud
        )

        if result["status"] == "loop_closed":

            closure = result["closure"]

            print(
                f"Loop detected: "
                f"{closure['from_id']} -> "
                f"{closure['to_id']}"
            )

            print(
                f"Similarity: "
                f"{closure['similarity']:.4f}"
            )

            print(
                f"ICP fitness: "
                f"{closure['fitness']:.4f}"
            )

            print(
                f"ICP RMSE: "
                f"{closure['rmse']:.4f} m"
            )

    odometry = np.array(odometry)

    optimized = backend.get_trajectory()

    print("\n" + "=" * 45)

    print("AKSHI-3 LOOP CLOSURE RESULTS")

    print("=" * 45)

    print("Keyframes:", len(backend.database))

    print(
        "Detected loop closures:",
        len(backend.loop_closures)
    )

    print(
        "Odometry RMSE:",
        rmse(true_poses, odometry)
    )

    print(
        "Optimized RMSE:",
        rmse(true_poses, optimized)
    )

    # Visualize environment and trajectories
    plt.figure(figsize=(10, 10))

    plt.scatter(
        environment[:, 0],
        environment[:, 1],
        color="gray",
        s=5,
        label="Environment"
    )

    plt.plot(
        true_poses[:, 0],
        true_poses[:, 1],
        "k--",
        label="Ground truth"
    )

    plt.plot(
        odometry[:, 0],
        odometry[:, 1],
        color="red",
        label="Odometry"
    )

    plt.plot(
        optimized[:, 0],
        optimized[:, 1],
        color="blue",
        marker=".",
        label="Graph SLAM"
    )

    for closure in backend.loop_closures:

        i = closure["from_id"]
        j = closure["to_id"]

        plt.plot(
            [optimized[i, 0], optimized[j, 0]],
            [optimized[i, 1], optimized[j, 1]],
            color="green",
            linestyle=":"
        )

    plt.scatter(
        [], [],
        color="green",
        label="Loop closure constraints"
    )

    plt.axis("equal")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title("Automatic Loop Closure Detection")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.show()

if __name__ == "__main__":

    main()
