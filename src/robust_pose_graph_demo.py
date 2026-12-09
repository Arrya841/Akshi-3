import numpy as np
import matplotlib.pyplot as plt

if __package__:
    from .pose_graph import (
        relative_pose,
        compose_pose,
        normalize_angle
    )

    from .robust_pose_graph import RobustPoseGraph
else:
    from pose_graph import (
        relative_pose,
        compose_pose,
        normalize_angle
    )

    from robust_pose_graph import RobustPoseGraph

def create_trajectory():

    poses = []

    for k in range(10):
        poses.append((0.5 * k, 0, 0))

    for k in range(10):
        poses.append((5, 0.5 * k, np.pi / 2))

    for k in range(10):
        poses.append((5 - 0.5 * k, 5, np.pi))

    for k in range(10):
        poses.append((0, 5 - 0.5 * k, -np.pi / 2))

    poses.append((0, 0, 0))

    return np.asarray(poses, dtype=float)

def create_measurements(true_poses, seed=42):

    rng = np.random.default_rng(seed)

    odom_std = np.array([
        0.04,
        0.04,
        np.radians(1.5)
    ])

    odometry = []

    for i in range(len(true_poses) - 1):

        measurement = relative_pose(
            true_poses[i],
            true_poses[i + 1]
        )

        measurement += rng.normal(
            0, odom_std
        )

        measurement[2] = normalize_angle(
            measurement[2]
        )

        odometry.append(measurement)

    return odometry, odom_std

def create_graph(
    true_poses,
    measurements,
    odom_std,
    kernel
):

    graph = RobustPoseGraph(
        kernel=kernel,
        delta=2.8
    )

    graph.add_pose(true_poses[0])

    odom_information = np.diag(
        1 / odom_std ** 2
    )

    for i, measurement in enumerate(measurements):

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

    loop_information = np.diag([
        1 / 0.08 ** 2,
        1 / 0.08 ** 2,
        1 / np.radians(3) ** 2
    ])

    # Genuine loop closure:
    # robot returns to its initial pose.
    graph.add_constraint(
        0,
        len(true_poses) - 1,
        measurement=(0, 0, 0),
        information=loop_information,
        kind="loop_closure"
    )

    # Deliberately incorrect loop closure:
    # two distinct positions are treated as identical.
    graph.add_constraint(
        5,
        25,
        measurement=(0, 0, 0),
        information=loop_information,
        kind="loop_closure"
    )

    return graph

def calculate_rmse(true, estimated):

    errors = true[:, :2] - estimated[:, :2]

    return np.sqrt(
        np.mean(
            np.sum(errors ** 2, axis=1)
        )
    )

def main():

    true_poses = create_trajectory()

    measurements, odom_std = create_measurements(
        true_poses
    )

    kernels = [
        "none",
        "huber",
        "cauchy"
    ]

    results = {}

    for kernel in kernels:

        print("\n" + "=" * 45)

        print("KERNEL:", kernel.upper())

        graph = create_graph(
            true_poses,
            measurements,
            odom_std,
            kernel
        )

        before = graph.get_poses()

        optimization = graph.optimize(
            max_iterations=100,
            tolerance=1e-8,
            verbose=False
        )

        after = graph.get_poses()

        error = calculate_rmse(
            true_poses,
            after
        )

        results[kernel] = {
            "graph": graph,
            "before": before,
            "after": after,
            "rmse": error,
            "optimization": optimization
        }

        print(
            "Initial RMSE:",
            calculate_rmse(true_poses, before)
        )

        print("Final RMSE:", error)

        print(
            "Optimizer status:",
            optimization["status"]
        )

        for edge in graph.get_constraint_statistics():

            if edge["kind"] == "loop_closure":

                print(
                    f"Loop "
                    f"{edge['from_id']} -> "
                    f"{edge['to_id']} | "
                    f"Residual: "
                    f"{edge['residual']:.4f} | "
                    f"Weight: "
                    f"{edge['weight']:.6f}"
                )

    # Plot all trajectories
    plt.figure(figsize=(10, 10))

    plt.plot(
        true_poses[:, 0],
        true_poses[:, 1],
        "k--",
        linewidth=2,
        label="Ground truth"
    )

    plt.plot(
        results["none"]["before"][:, 0],
        results["none"]["before"][:, 1],
        color="gray",
        linestyle=":",
        label="Initial odometry"
    )

    colors = {
        "none": "red",
        "huber": "blue",
        "cauchy": "green"
    }

    for kernel in kernels:

        poses = results[kernel]["after"]

        plt.plot(
            poses[:, 0],
            poses[:, 1],
            color=colors[kernel],
            marker=".",
            label=kernel
        )

    plt.axis("equal")

    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")

    plt.title("Robust Pose Graph Comparison")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Compare localization RMSE
    plt.figure(figsize=(8, 5))

    plt.bar(
        kernels,
        [
            results[k]["rmse"]
            for k in kernels
        ],
        color=[
            colors[k] for k in kernels
        ]
    )

    plt.ylabel("Trajectory RMSE (m)")

    plt.title("Effect of False Loop Closure")

    plt.grid(True, axis="y")

    plt.tight_layout()

    # Compare loop closure weights
    plt.figure(figsize=(8, 5))

    for i, kernel in enumerate(kernels):

        stats = results[kernel][
            "graph"
        ].get_constraint_statistics()

        loop_weights = [
            s["weight"]
            for s in stats
            if s["kind"] == "loop_closure"
        ]

        plt.bar(
            np.array([0, 1]) + (i - 1) * 0.25,
            loop_weights,
            width=0.25,
            label=kernel
        )

    plt.xticks(
        [0, 1],
        ["Genuine closure", "False closure"]
    )

    plt.ylabel("Robust weight")
    plt.title("Loop Closure Reliability Weights")

    plt.ylim(0, 1.1)
    plt.legend()
    plt.grid(True, axis="y")

    plt.tight_layout()

    plt.show()

if __name__ == "__main__":
    main()
