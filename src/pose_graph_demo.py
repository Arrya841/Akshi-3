import numpy as np
import matplotlib.pyplot as plt

if __package__:
    from .pose_graph import (
        PoseGraph,
        relative_pose,
        compose_pose,
        normalize_angle
    )
else:
    from pose_graph import (
        PoseGraph,
        relative_pose,
        compose_pose,
        normalize_angle
    )

def create_true_trajectory():

    poses = []

    # Move around a square with 5 m sides.
    for k in range(10):

        poses.append(
            (0.5 * k, 0, 0)
        )

    for k in range(10):

        poses.append(
            (5, 0.5 * k, np.pi / 2)
        )

    for k in range(10):

        poses.append(
            (5 - 0.5 * k, 5, np.pi)
        )

    for k in range(10):

        poses.append(
            (0, 5 - 0.5 * k, -np.pi / 2)
        )

    poses.append((0, 0, 0))

    return np.array(
        poses,
        dtype=np.float64
    )

def trajectory_rmse(true, estimated):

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

    true_poses = create_true_trajectory()

    graph = PoseGraph()

    graph.add_pose(true_poses[0])

    # Odometry measurement uncertainties
    odom_std = np.array([
        0.08,
        0.08,
        np.radians(3)
    ])

    odom_information = np.diag(
        1 / odom_std ** 2
    )

    # Construct noisy odometry trajectory
    for i in range(len(true_poses) - 1):

        true_measurement = relative_pose(
            true_poses[i],
            true_poses[i + 1]
        )

        noise = rng.normal(
            0,
            odom_std
        )

        measurement = (
            true_measurement + noise
        )

        measurement[2] = normalize_angle(
            measurement[2]
        )

        estimated_pose = compose_pose(
            graph.poses[-1],
            measurement
        )

        graph.add_pose(estimated_pose)

        graph.add_constraint(
            i,
            i + 1,
            measurement,
            information=odom_information,
            kind="odometry"
        )

    before = graph.get_poses()

    # Simulated verified loop closure.
    loop_std = np.array([
        0.03,
        0.03,
        np.radians(1)
    ])

    loop_information = np.diag(
        1 / loop_std ** 2
    )

    loop_measurement = relative_pose(
        true_poses[0],
        true_poses[-1]
    )

    loop_measurement += rng.normal(
        0,
        loop_std
    )

    loop_measurement[2] = normalize_angle(
        loop_measurement[2]
    )

    graph.add_constraint(
        0,
        len(true_poses) - 1,
        loop_measurement,
        information=loop_information,
        kind="loop_closure"
    )

    print("=" * 50)
    print("AKSHI-3 POSE GRAPH OPTIMIZATION")
    print("=" * 50)

    print(
        "Number of poses:",
        len(graph.poses)
    )

    print(
        "Number of constraints:",
        len(graph.constraints)
    )

    print(
        "Initial weighted error:",
        graph.total_error()
    )

    result = graph.optimize(
        max_iterations=50
    )

    after = graph.get_poses()

    print(
        "\nFinal weighted error:",
        graph.total_error()
    )

    print(
        "RMSE before:",
        trajectory_rmse(
            true_poses, before
        )
    )

    print(
        "RMSE after:",
        trajectory_rmse(
            true_poses, after
        )
    )

    print(
        "Optimization status:",
        result["status"]
    )

    # Plot trajectory
    plt.figure(figsize=(9, 9))

    plt.plot(
        true_poses[:, 0],
        true_poses[:, 1],
        color="black",
        linestyle="--",
        label="Ground truth"
    )

    plt.plot(
        before[:, 0],
        before[:, 1],
        color="red",
        marker=".",
        label="Before optimization"
    )

    plt.plot(
        after[:, 0],
        after[:, 1],
        color="blue",
        marker=".",
        label="After optimization"
    )

    # Illustrate the loop closure connection
    plt.plot(
        [before[0, 0], before[-1, 0]],
        [before[0, 1], before[-1, 1]],
        color="green",
        linestyle=":",
        linewidth=2,
        label="Loop closure"
    )

    plt.axis("equal")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title("Pose Graph Loop Closure")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Optimization convergence
    plt.figure(figsize=(9, 5))

    plt.plot(
        result["error_history"],
        marker="o"
    )

    plt.xlabel("Accepted iteration")
    plt.ylabel("Weighted graph error")
    plt.title("Gauss-Newton Convergence")
    plt.grid(True)
    plt.tight_layout()

    # Hessian sparsity pattern
    H, _ = graph.build_linear_system()

    plt.figure(figsize=(8, 8))

    plt.spy(
        H,
        markersize=2,
        precision=1e-10
    )

    plt.title("Pose Graph Hessian Sparsity")

    plt.show()

if __name__ == "__main__":

    main()
