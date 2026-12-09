from dataclasses import dataclass

import numpy as np

if __package__:
    from .scan_descriptor import (
        create_scan_descriptor,
        normalize_angle
    )
else:
    from scan_descriptor import (
        create_scan_descriptor,
        normalize_angle
    )

@dataclass
class Keyframe:

    pose_id: int
    pose: np.ndarray
    cloud: np.ndarray
    descriptor: np.ndarray

class KeyframeDatabase:

    def __init__(
        self,
        min_translation=0.5,
        min_rotation=np.radians(15),
        num_rings=10,
        num_sectors=36,
        max_radius=5.0
    ):

        self.keyframes = []

        self.min_translation = min_translation
        self.min_rotation = min_rotation

        self.num_rings = num_rings
        self.num_sectors = num_sectors
        self.max_radius = max_radius

    def should_add(self, pose):

        pose = np.asarray(pose)

        if not self.keyframes:
            return True

        previous = self.keyframes[-1].pose

        translation = np.linalg.norm(
            pose[:2] - previous[:2]
        )

        rotation = abs(
            normalize_angle(
                pose[2] - previous[2]
            )
        )

        return (
            translation >= self.min_translation
            or rotation >= self.min_rotation
        )

    def add(self, pose_id, pose, cloud):

        pose = np.asarray(
            pose,
            dtype=np.float64
        ).reshape(3).copy()

        cloud = np.asarray(
            cloud,
            dtype=np.float64
        ).reshape(-1, 2).copy()

        if len(cloud) < 3:
            raise ValueError("Insufficient scan points")

        if not np.all(np.isfinite(cloud)):
            raise ValueError("Invalid point cloud")

        descriptor = create_scan_descriptor(
            cloud,
            num_rings=self.num_rings,
            num_sectors=self.num_sectors,
            max_radius=self.max_radius
        )

        keyframe = Keyframe(
            pose_id,
            pose,
            cloud,
            descriptor
        )

        self.keyframes.append(keyframe)

        return keyframe

    def update_poses(self, graph):

        # Synchronize historical keyframe poses
        # after pose graph optimization.
        for keyframe in self.keyframes:

            keyframe.pose = (
                graph.poses[keyframe.pose_id].copy()
            )

    def __len__(self):

        return len(self.keyframes)
