import numpy as np

if __package__:
    from .point_cloud import (
        transform_points,
        homogeneous_transform,
        transform_cloud
    )
else:
    from point_cloud import (
        transform_points,
        homogeneous_transform,
        transform_cloud
    )

def validate_cloud(points):

    points = np.asarray(
        points,
        dtype=np.float64
    )

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(
            "Point cloud must have shape (N, 2)"
        )

    if len(points) < 3:
        raise ValueError(
            "At least three points are required"
        )

    if not np.all(np.isfinite(points)):
        raise ValueError(
            "Point cloud contains invalid values"
        )

    return points

def nearest_neighbor(source, target):

    # Shape: (N, M, 2)
    difference = (
        source[:, None, :]
        - target[None, :, :]
    )

    # Shape: (N, M)
    squared_distances = np.sum(
        difference ** 2,
        axis=2
    )

    # Closest target index for each source point
    indices = np.argmin(
        squared_distances,
        axis=1
    )

    # Extract minimum distances
    distances = np.sqrt(
        squared_distances[
            np.arange(len(source)),
            indices
        ]
    )

    return distances, indices

def best_fit_transform(source, target):

    source = validate_cloud(source)
    target = validate_cloud(target)

    if source.shape != target.shape:
        raise ValueError(
            "Corresponding clouds must have equal shapes"
        )

    # Calculate centroids
    centroid_source = np.mean(
        source,
        axis=0
    )

    centroid_target = np.mean(
        target,
        axis=0
    )

    # Remove translations
    source_centered = (
        source - centroid_source
    )

    target_centered = (
        target - centroid_target
    )

    # Reject clouds with no spatial variation
    if (
        np.linalg.norm(source_centered) < 1e-12
        or np.linalg.norm(target_centered) < 1e-12
    ):
        raise ValueError(
            "Degenerate point correspondences"
        )

    # Cross-covariance matrix
    C = (
        source_centered.T
        @ target_centered
    )

    # Singular Value Decomposition
    U, singular_values, Vt = (
        np.linalg.svd(C)
    )

    if singular_values[0] < 1e-12:
        raise ValueError(
            "Rotation cannot be estimated reliably"
        )

    # Optimal rotation
    R = Vt.T @ U.T

    # Prevent reflection
    if np.linalg.det(R) < 0:

        Vt[-1, :] *= -1

        R = Vt.T @ U.T

    # Optimal translation
    t = (
        centroid_target
        - R @ centroid_source
    )

    return R, t

def icp(
    source,
    target,
    initial_transform=None,
    max_iterations=100,
    tolerance=1e-6,
    max_correspondence_distance=np.inf
):

    source = validate_cloud(source)
    target = validate_cloud(target)

    if max_iterations <= 0:
        raise ValueError(
            "Iterations must be positive"
        )

    if tolerance <= 0:
        raise ValueError(
            "Tolerance must be positive"
        )

    if max_correspondence_distance <= 0:
        raise ValueError(
            "Correspondence distance must be positive"
        )

    # Transformation from original source to target
    if initial_transform is None:

        T_total = np.eye(3)

    else:

        T_total = np.asarray(
            initial_transform,
            dtype=np.float64
        ).reshape(3, 3).copy()

    transformed = transform_cloud(
        source,
        T_total
    )

    error_history = []

    previous_error = np.inf

    converged = False

    status = "maximum_iterations"

    for iteration in range(max_iterations):

        # Step 1: Find nearest neighbours
        distances, indices = nearest_neighbor(
            transformed,
            target
        )

        # Step 2: Reject distant correspondences
        valid = (
            distances
            <= max_correspondence_distance
        )

        if np.sum(valid) < 3:

            status = "insufficient_correspondences"
            break

        matched_source = transformed[valid]

        matched_target = target[
            indices[valid]
        ]

        # Step 3: Estimate incremental transformation
        try:

            R, t = best_fit_transform(
                matched_source,
                matched_target
            )

        except ValueError:

            status = "degenerate_correspondences"
            break

        # Step 4: Transform entire source cloud
        transformed = transform_points(
            transformed,
            R,
            t
        )

        # Step 5: Accumulate transformation
        T_incremental = homogeneous_transform(
            R, t
        )

        T_total = (
            T_incremental @ T_total
        )

        # Step 6: Recalculate alignment error
        distances, _ = nearest_neighbor(
            transformed,
            target
        )

        inliers = (
            distances
            <= max_correspondence_distance
        )

        if np.sum(inliers) < 3:

            status = "insufficient_correspondences"
            break

        rmse = np.sqrt(
            np.mean(
                distances[inliers] ** 2
            )
        )

        error_history.append(float(rmse))

        # Step 7: Check convergence
        error_change = abs(
            previous_error - rmse
        )

        if error_change < tolerance:

            converged = True
            status = "converged"
            break

        previous_error = rmse

    final_distances, _ = nearest_neighbor(
        transformed,
        target
    )

    final_inliers = (
        final_distances
        <= max_correspondence_distance
    )

    if np.any(final_inliers):

        final_rmse = float(
            np.sqrt(
                np.mean(
                    final_distances[final_inliers] ** 2
                )
            )
        )

    else:

        final_rmse = np.inf

    return {
        "transformation": T_total,
        "rotation": T_total[:2, :2].copy(),
        "translation": T_total[:2, 2].copy(),
        "transformed_source": transformed,
        "error_history": error_history,
        "rmse": final_rmse,
        "iterations": iteration + 1,
        "converged": converged,
        "status": status,
        "fitness": float(
            np.mean(final_inliers)
        ),
        "correspondences": int(
            np.sum(final_inliers)
        )
    }
