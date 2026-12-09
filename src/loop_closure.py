import numpy as np

if __package__:
    from .scan_descriptor import compare_descriptors

    from .point_cloud import (
        rotation_matrix,
        homogeneous_transform,
        transform_to_pose
    )

    from .icp import icp
else:
    from scan_descriptor import compare_descriptors

    from point_cloud import (
        rotation_matrix,
        homogeneous_transform,
        transform_to_pose
    )

    from icp import icp

class LoopClosureDetector:

    def __init__(
        self,
        min_similarity=0.70,
        min_pose_separation=15,
        min_fitness=0.75,
        max_rmse=0.15,
        max_correspondence_distance=0.5,
        min_correspondences=20,
        max_candidates=5
    ):

        self.min_similarity = min_similarity

        self.min_pose_separation = (
            min_pose_separation
        )

        self.min_fitness = min_fitness
        self.max_rmse = max_rmse

        self.max_correspondence_distance = (
            max_correspondence_distance
        )

        self.min_correspondences = (
            min_correspondences
        )

        self.max_candidates = max_candidates

    def find_candidates(self, current, database):

        candidates = []

        for historical in database.keyframes:

            separation = (
                current.pose_id
                - historical.pose_id
            )

            # Avoid nearby temporal neighbours
            if separation < self.min_pose_separation:
                continue

            comparison = compare_descriptors(
                historical.descriptor,
                current.descriptor
            )

            similarity = comparison["similarity"]

            if similarity < self.min_similarity:
                continue

            candidates.append({
                "keyframe": historical,
                "similarity": similarity,
                "rotation": comparison["rotation"]
            })

        candidates.sort(
            key=lambda c: c["similarity"],
            reverse=True
        )

        return candidates[:self.max_candidates]

    def verify_candidate(self, current, candidate):

        historical = candidate["keyframe"]

        # Descriptor gives a coarse rotation.
        R = rotation_matrix(
            candidate["rotation"]
        )

        # Approximate translation initialization.
        # Assumes significant scan overlap.
        t = (
            np.mean(historical.cloud, axis=0)
            - R @ np.mean(current.cloud, axis=0)
        )

        initial_transform = homogeneous_transform(
            R, t
        )

        # Map current scan into historical scan frame
        result = icp(
            source=current.cloud,
            target=historical.cloud,
            initial_transform=initial_transform,
            max_iterations=100,
            tolerance=1e-6,
            max_correspondence_distance=(
                self.max_correspondence_distance
            )
        )

        if not result["converged"]:
            return None

        if result["fitness"] < self.min_fitness:
            return None

        if result["rmse"] > self.max_rmse:
            return None

        if (
            result["correspondences"]
            < self.min_correspondences
        ):
            return None

        # Check overlap in the reverse direction too.
        reverse_result = icp(
            source=historical.cloud,
            target=current.cloud,
            initial_transform=np.linalg.inv(
                result["transformation"]
            ),
            max_iterations=30,
            tolerance=1e-6,
            max_correspondence_distance=(
                self.max_correspondence_distance
            )
        )

        if not reverse_result["converged"]:
            return None

        if reverse_result["fitness"] < self.min_fitness:
            return None

        if reverse_result["rmse"] > self.max_rmse:
            return None

        # Compare forward and reverse transforms.
        cycle = (
            result["transformation"]
            @ reverse_result["transformation"]
        )

        cycle_x, cycle_y, cycle_theta = (
            transform_to_pose(cycle)
        )

        if np.hypot(cycle_x, cycle_y) > 0.15:
            return None

        if abs(cycle_theta) > np.radians(5):
            return None

        measurement = transform_to_pose(
            result["transformation"]
        )

        return {
            "from_id": historical.pose_id,
            "to_id": current.pose_id,
            "measurement": np.asarray(measurement),
            "similarity": candidate["similarity"],
            "fitness": result["fitness"],
            "rmse": result["rmse"],
            "transformation": result["transformation"]
        }

    def detect(self, current, database):

        candidates = self.find_candidates(
            current,
            database
        )

        verified = []

        for candidate in candidates:

            result = self.verify_candidate(
                current,
                candidate
            )

            if result is not None:
                verified.append(result)

        if not verified:
            return None

        # Prefer greater overlap and lower residual.
        verified.sort(
            key=lambda r: (
                -r["fitness"],
                r["rmse"]
            )
        )

        return verified[0]
