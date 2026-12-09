import numpy as np

if __package__:
    from .icp import icp

    from .point_cloud import (
        rotation_matrix,
        homogeneous_transform,
        transform_to_pose
    )
else:
    from icp import icp

    from point_cloud import (
        rotation_matrix,
        homogeneous_transform,
        transform_to_pose
    )

class LiDAROdometry:

    def __init__(
        self,
        initial_pose=(0.0, 0.0, 0.0),
        max_correspondence_distance=0.5,
        min_fitness=0.6,
        max_rmse=0.15
    ):

        x, y, theta = initial_pose

        self.pose = homogeneous_transform(
            rotation_matrix(theta),
            [x, y]
        )

        self.previous_cloud = None

        self.max_correspondence_distance = (
            max_correspondence_distance
        )

        self.min_fitness = min_fitness

        self.max_rmse = max_rmse

        self.trajectory = [
            self.get_pose()
        ]

    def update(
        self,
        current_cloud,
        initial_guess=None
    ):

        current_cloud = np.asarray(
            current_cloud,
            dtype=np.float64
        )

        if (
            current_cloud.ndim != 2
            or current_cloud.shape[1] != 2
            or len(current_cloud) < 3
            or not np.all(np.isfinite(current_cloud))
        ):

            return {
                "status": "rejected",
                "reason": "invalid_point_cloud"
            }

        # Store first scan as reference.
        if self.previous_cloud is None:

            self.previous_cloud = (
                current_cloud.copy()
            )

            return {
                "status": "initialized",
                "pose": self.get_pose()
            }

        # Align current frame to previous frame.
        result = icp(
            source=current_cloud,
            target=self.previous_cloud,
            initial_transform=initial_guess,
            max_iterations=100,
            tolerance=1e-6,
            max_correspondence_distance=(
                self.max_correspondence_distance
            )
        )

        # Reject poor registrations.
        if (
            not result["converged"]
            or result["fitness"] < self.min_fitness
            or result["rmse"] > self.max_rmse
        ):

            return {
                "status": "rejected",
                "reason": "poor_scan_alignment",
                "result": result
            }

        relative_transform = (
            result["transformation"]
        )

        # Compose global robot pose.
        self.pose = (
            self.pose @ relative_transform
        )

        # Accepted scan becomes the new reference.
        self.previous_cloud = (
            current_cloud.copy()
        )

        estimated_pose = self.get_pose()

        self.trajectory.append(
            estimated_pose
        )

        return {
            "status": "updated",
            "pose": estimated_pose,
            "relative_transform":
                relative_transform,
            "result": result
        }

    def get_pose(self):

        return transform_to_pose(
            self.pose
        )

    def get_trajectory(self):

        return np.asarray(
            self.trajectory
        )
