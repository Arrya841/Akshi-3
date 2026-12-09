import numpy as np

if __package__:
    from .pose_graph import compose_pose
    from .robust_pose_graph import RobustPoseGraph

    from .keyframe import KeyframeDatabase

    from .loop_closure import LoopClosureDetector
    from .scan_archive import ScanArchive
    from .map_reconstruction import MapReconstructor
else:
    from pose_graph import compose_pose
    from robust_pose_graph import RobustPoseGraph

    from keyframe import KeyframeDatabase

    from loop_closure import LoopClosureDetector
    from scan_archive import ScanArchive
    from map_reconstruction import MapReconstructor

class LoopClosureBackend:

    def __init__(
        self,
        initial_pose=(0, 0, 0)
    ):

        self.graph = RobustPoseGraph(
            kernel="cauchy",
            delta=2.8,
            robust_odometry=False
        )

        self.graph.add_pose(initial_pose)

        self.database = KeyframeDatabase()

        self.detector = LoopClosureDetector()

        self.loop_closures = []

        self.loop_pairs = set()

        self.scan_archive = ScanArchive()

        self.reconstructor = MapReconstructor(
            width=10,
            height=10,
            resolution=0.25
        )

        self.occupancy_grid = (
            self.reconstructor.create_empty_map()
        )

        self.odom_information = np.diag([
            1 / 0.08 ** 2,
            1 / 0.08 ** 2,
            1 / np.radians(3) ** 2
        ])

        # Conservative, assumed loop uncertainty.
        self.loop_information = np.diag([
            1 / 0.10 ** 2,
            1 / 0.10 ** 2,
            1 / np.radians(5) ** 2
        ])

    def initialize(self, cloud):

        if len(self.database) != 0:
            raise RuntimeError("Already initialized")

        self.database.add(
            pose_id=0,
            pose=self.graph.poses[0],
            cloud=cloud
        )

    def process_frame(
        self,
        relative_measurement,
        cloud
    ):

        if len(self.database) == 0:
            raise RuntimeError("Initialize first")

        previous_id = len(self.graph.poses) - 1

        new_pose = compose_pose(
            self.graph.poses[previous_id],
            relative_measurement
        )

        current_id = self.graph.add_pose(
            new_pose
        )

        # Add sequential odometry constraint
        self.graph.add_constraint(
            previous_id,
            current_id,
            relative_measurement,
            information=self.odom_information,
            kind="odometry"
        )

        if not self.database.should_add(new_pose):

            return {
                "status": "odometry_only",
                "pose_id": current_id
            }

        current = self.database.add(
            current_id,
            new_pose,
            cloud
        )

        closure = self.detector.detect(
            current,
            self.database
        )

        if closure is None:

            return {
                "status": "new_keyframe",
                "pose_id": current_id
            }

        pair = (
            closure["from_id"],
            closure["to_id"]
        )

        if pair in self.loop_pairs:

            return {
                "status": "duplicate_loop",
                "pose_id": current_id
            }

        # Save state before attempting optimization
        old_poses = self.graph.get_poses()

        self.graph.add_constraint(
            closure["from_id"],
            closure["to_id"],
            closure["measurement"],
            information=self.loop_information,
            kind="loop_closure"
        )

        result = self.graph.optimize(
            max_iterations=50,
            verbose=False
        )

        if not result["converged"]:

            # Roll back the attempted graph update
            self.graph.constraints.pop()

            self.graph.poses = [
                p.copy() for p in old_poses
            ]

            return {
                "status": "optimization_failed",
                "pose_id": current_id
            }

        self.loop_pairs.add(pair)

        self.loop_closures.append(closure)

        # Update historical keyframe positions
        self.database.update_poses(self.graph)

        return {
            "status": "loop_closed",
            "pose_id": current_id,
            "closure": closure,
            "optimization": result
        }

    def report_suspicious_loops(self):

        statistics = (
            self.graph.get_constraint_statistics()
        )

        for edge in statistics:

            if edge["kind"] != "loop_closure":
                continue

            if edge["weight"] < 0.1:

                print(
                    f"Suspicious loop closure: "
                    f"{edge['from_id']} -> "
                    f"{edge['to_id']} | "
                    f"Weight: {edge['weight']:.5f}"
                )

    def archive_scan(
        self,
        pose_id,
        readings,
        heading_deg=0.0,
        world_relative=False
    ):

        if not isinstance(pose_id, (int, np.integer)) or not 0 <= pose_id < len(self.graph.poses):
            raise IndexError(f"Missing graph pose {pose_id}")

        archived = self.scan_archive.add_scan(
            pose_id,
            readings,
            heading_deg=heading_deg,
            world_relative=world_relative
        )

        self.reconstructor.insert_scan(
            self.occupancy_grid,
            self.graph.poses[pose_id],
            archived
        )

    def rebuild_occupancy_map(self):

        result = self.reconstructor.reconstruct(
            self.scan_archive,
            self.graph.get_poses()
        )

        self.occupancy_grid = result["grid"]

        return result

    def get_occupancy_grid(self):

        return self.occupancy_grid

    def get_trajectory(self):

        return self.graph.get_poses()

    def get_current_pose(self):

        return self.graph.poses[-1].copy()
