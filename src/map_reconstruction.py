from dataclasses import dataclass

import numpy as np

if __package__:
    from .probabilistic_grid import ProbabilisticGrid
else:
    from probabilistic_grid import ProbabilisticGrid

@dataclass
class MappingPose:

    x: float
    y: float
    theta: float

class MapReconstructor:

    def __init__(
        self,
        width=10.0,
        height=10.0,
        resolution=0.25
    ):

        self.width = width

        self.height = height

        self.resolution = resolution

    def create_empty_map(self):

        return ProbabilisticGrid(
            width=self.width,
            height=self.height,
            resolution=self.resolution
        )

    def insert_scan(
        self,
        grid,
        pose,
        archived_scan
    ):

        x, y, theta = pose

        # SLAM uses radians.
        # Existing mapping system uses degrees.
        heading_deg = np.degrees(theta)

        robot = MappingPose(
            x=float(x),
            y=float(y),
            theta=float(heading_deg)
        )

        global_readings = []

        for local_angle, distance, hit in (
            archived_scan.readings
        ):

            global_angle = (
                local_angle + heading_deg
            ) % 360.0

            global_readings.append((
                global_angle,
                distance,
                hit
            ))

        # Reuse existing Bayesian mapping code.
        grid.update_scan(
            robot,
            global_readings
        )

    def reconstruct(self, archive, poses):

        poses = np.asarray(
            poses,
            dtype=np.float64
        )

        if (
            poses.ndim != 2
            or poses.shape[1] != 3
        ):

            raise ValueError(
                "Poses must have shape (N, 3)"
            )

        if not np.all(np.isfinite(poses)):

            raise ValueError("Invalid poses")

        grid = self.create_empty_map()

        processed_scans = 0

        processed_rays = 0

        for archived_scan in archive.get_all_scans():

            pose_id = archived_scan.pose_id

            if not 0 <= pose_id < len(poses):

                raise IndexError(
                    f"Missing graph pose {pose_id}"
                )

            pose = poses[pose_id]

            self.insert_scan(
                grid,
                pose,
                archived_scan
            )

            processed_scans += 1

            processed_rays += len(
                archived_scan.readings
            )

        return {
            "grid": grid,
            "processed_scans": processed_scans,
            "processed_rays": processed_rays
        }
