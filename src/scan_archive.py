from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class ArchivedScan:

    pose_id: int
    readings: tuple

class ScanArchive:

    def __init__(self):

        self.scans = {}

    def add_scan(
        self,
        pose_id,
        readings,
        heading_deg=0.0,
        world_relative=True
    ):

        if pose_id < 0:
            raise ValueError("Invalid pose ID")

        if pose_id in self.scans:
            raise ValueError("Scan already archived")

        local_readings = []

        for angle, distance, hit in readings:

            if not np.isfinite(angle):
                continue

            if (
                not np.isfinite(distance)
                or distance <= 0
            ):
                continue

            # Convert world-relative angles
            # into robot-local angles.
            if world_relative:

                local_angle = (
                    angle - heading_deg
                )

            else:

                local_angle = angle

            local_angle %= 360.0

            local_readings.append((
                float(local_angle),
                float(distance),
                bool(hit)
            ))

        archived = ArchivedScan(
            pose_id=int(pose_id),
            readings=tuple(local_readings)
        )

        self.scans[pose_id] = archived

        return archived

    def get_scan(self, pose_id):

        return self.scans[pose_id]

    def get_all_scans(self):

        return [
            self.scans[pose_id]
            for pose_id in sorted(self.scans)
        ]

    def remove_scan(self, pose_id):

        del self.scans[pose_id]

    def clear(self):

        self.scans.clear()

    def __len__(self):

        return len(self.scans)
