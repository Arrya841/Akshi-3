import numpy as np
import matplotlib.pyplot as plt

if __package__:
    from .point_cloud import (
        rotation_matrix,
        transform_points,
        transform_to_pose
    )

    from .icp import icp
else:
    from point_cloud import (
        rotation_matrix,
        transform_points,
        transform_to_pose
    )

    from icp import icp

def create_point_cloud():

    # Asymmetric environment to reduce
    # rotational and geometric ambiguity.

    wall_1 = np.column_stack([
        np.linspace(0, 5, 80),
        np.zeros(80)
    ])

    wall_2 = np.column_stack([
        np.full(60, 5),
        np.linspace(0, 4, 60)
    ])

    wall_3 = np.column_stack([
        np.linspace(2, 5, 45),
        np.full(45, 4)
    ])

    obstacle = np.array([
        [1.0, 1.0],
        [1.2, 1.1],
        [1.4, 1.2],
        [1.2, 1.4],
        [1.0, 1.3]
    ])

    return np.vstack([
        wall_1,
        wall_2,
        wall_3,
        obstacle
    ])

def main():

    rng = np.random.default_rng(42)

    source = create_point_cloud()

    true_theta = np.radians(10)

    true_translation = np.array([
        0.4,
        -0.2
    ])

    true_rotation = rotation_matrix(
        true_theta
    )

    # Generate transformed target points
    target = transform_points(
        source,
        true_rotation,
        true_translation
    )

    # Add Gaussian sensor noise
    target += rng.normal(
        0,
        0.01,
        size=target.shape
    )

    # Shuffle target point ordering.
    # ICP does not know the original correspondence.
    rng.shuffle(target)

    result = icp(
        source,
        target,
        max_iterations=150,
        tolerance=1e-8,
        max_correspondence_distance=1.0
    )

    T = result["transformation"]

    x, y, theta = transform_to_pose(T)

    print("=" * 50)
    print("AKSHI-3 ICP EXPERIMENT")
    print("=" * 50)

    print("True translation:", true_translation)

    print(
        "Estimated translation:",
        result["translation"]
    )

    print(
        f"True rotation: "
        f"{np.degrees(true_theta):.4f} degrees"
    )

    print(
        f"Estimated rotation: "
        f"{np.degrees(theta):.4f} degrees"
    )

    print(
        f"Alignment RMSE: "
        f"{result['rmse']:.6f} m"
    )

    print("Iterations:", result["iterations"])

    print("Converged:", result["converged"])

    print("Status:", result["status"])

    print("Fitness:", result["fitness"])

    print("\nEstimated transformation:")

    print(T)

    # Before alignment
    plt.figure(figsize=(8, 8))

    plt.scatter(
        target[:, 0],
        target[:, 1],
        s=10,
        label="Target"
    )

    plt.scatter(
        source[:, 0],
        source[:, 1],
        s=10,
        label="Source"
    )

    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.title("Before ICP Alignment")

    # After alignment
    aligned = result["transformed_source"]

    plt.figure(figsize=(8, 8))

    plt.scatter(
        target[:, 0],
        target[:, 1],
        s=10,
        label="Target"
    )

    plt.scatter(
        aligned[:, 0],
        aligned[:, 1],
        s=10,
        label="Aligned Source"
    )

    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.title("After ICP Alignment")

    # Convergence graph
    plt.figure(figsize=(9, 5))

    plt.plot(
        result["error_history"],
        marker="."
    )

    plt.xlabel("Iteration")
    plt.ylabel("RMSE (m)")
    plt.title("ICP Convergence")
    plt.grid(True)
    plt.tight_layout()

    plt.show()

if __name__ == "__main__":
    main()
