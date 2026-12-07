import math
if __package__:
    from .exploration import score_frontiers
else:
    from exploration import score_frontiers

class AutonomousExplorer:

    def __init__(
        self,
        robot,
        lidar,
        grid,
        environment,
        max_steps=100,
        max_range=5,
        accuracy=0.7,
        angular_step=5,
        travel_penalty=0.3,
        robot_radius=0.0,
        safety_margin=0.0,
        min_cluster_size=1
    ):

        self.robot = robot
        self.lidar = lidar
        self.grid = grid
        self.environment = environment

        self.max_steps = max_steps
        self.max_range = max_range
        self.accuracy = accuracy
        self.angular_step = angular_step
        self.travel_penalty = travel_penalty

        self.robot_radius = robot_radius
        self.safety_margin = safety_margin
        self.min_cluster_size = min_cluster_size

        self.path = [(robot.x, robot.y)]

        self.coverage_history = []
        self.entropy_history = []
        self.information_gain_history = []
        self.utility_history = []

        self.total_distance = 0.0
        self.steps = 0
        self.stop_reason = None

    def scan_environment(self):

        readings = []

        # Dense simulated LiDAR scan
        for angle in range(0, 360, self.angular_step):

            distance, hit = self.lidar.cast_ray(
                self.robot,
                self.environment,
                angle
            )

            readings.append(
                (angle, distance, hit)
            )

        return readings

    def update_map(self):

        entropy_before = self.grid.get_total_entropy()

        readings = self.scan_environment()

        self.grid.update_scan(
            self.robot,
            readings
        )

        entropy_after = self.grid.get_total_entropy()

        reduction = entropy_before - entropy_after

        self.information_gain_history.append(
            reduction
        )

        return reduction

    def choose_destination(self):

        candidates, _ = score_frontiers(
            self.grid,
            self.robot,
            max_range=self.max_range,
            accuracy=self.accuracy,
            angular_step=self.angular_step,
            travel_penalty=self.travel_penalty,
            min_cluster_size=self.min_cluster_size,
            robot_radius=self.robot_radius,
            safety_margin=self.safety_margin
        )

        if not candidates:
            return None

        return candidates[0]

    def move_to(self, target):

        tx, ty = target

        dx = tx - self.robot.x
        dy = ty - self.robot.y

        distance = math.hypot(dx, dy)

        if distance <= 1e-10:
            return True

        # Simulation-only collision check.
        # Ground truth is NOT used for route selection.
        samples = max(
            1,
            math.ceil(
                distance / (self.grid.resolution / 10)
            )
        )

        for i in range(1, samples + 1):

            fraction = i / samples

            x = self.robot.x + fraction * dx
            y = self.robot.y + fraction * dy

            if (
                self.environment.is_collision(x, y)
                or self.environment.is_outside(x, y)
            ):
                return False

        # Calculate the required heading
        heading = math.degrees(
            math.atan2(dy, dx)
        )

        rotation = heading - self.robot.theta

        self.robot.turn(rotation)

        self.robot.move(distance)

        self.total_distance += distance

        self.path.append(
            (self.robot.x, self.robot.y)
        )

        return True

    def execute_next_movement(self, destination):

        planned_path = destination["path"]

        if len(planned_path) < 2:
            return False

        # Execute only one grid transition
        next_position = planned_path[1]

        return self.move_to(next_position)

    def record_statistics(self):

        stats = self.grid.get_map_statistics()

        entropy = self.grid.get_total_entropy()

        self.coverage_history.append(
            stats["coverage"]
        )

        self.entropy_history.append(entropy)

        return stats, entropy

    def run(self, target_coverage=90.0):

        # Store initial map state
        self.record_statistics()

        for step in range(self.max_steps):

            self.steps = step + 1

            print("\n" + "=" * 55)
            print(f"Exploration Step: {self.steps}")

            print(
                f"Robot Position: "
                f"({self.robot.x:.3f}, "
                f"{self.robot.y:.3f})"
            )

            # 1. Sense and update the map
            reduction = self.update_map()

            # 2. Evaluate map quality
            stats, entropy = self.record_statistics()

            print(
                f"Coverage: "
                f"{stats['coverage']:.2f}%"
            )

            print(
                f"Total Entropy: "
                f"{entropy:.4f} bits"
            )

            print(
                f"Observed Entropy Reduction: "
                f"{reduction:.4f} bits"
            )

            # 3. Check stopping conditions
            if stats["coverage"] >= target_coverage:

                self.stop_reason = (
                    "Target coverage reached"
                )

                break

            # 4. Generate and score reachable goals
            destination = self.choose_destination()

            if destination is None:

                self.stop_reason = (
                    "No reachable frontier"
                )

                break

            print(
                "Selected Destination:",
                destination["world_position"]
            )

            print(
                f"Predicted Gain: "
                f"{destination['gain']:.4f} bits"
            )

            print(
                f"Planned Travel Distance: "
                f"{destination['distance']:.4f} m"
            )

            print(
                f"Utility: "
                f"{destination['utility']:.4f}"
            )

            # 5. Reject goals with non-positive utility
            if destination["utility"] <= 0:

                self.stop_reason = (
                    "No positive-utility destination"
                )

                break

            # Avoid a movement after the final scan budget
            if step == self.max_steps - 1:

                self.stop_reason = (
                    "Maximum exploration steps reached"
                )

                break

            self.utility_history.append(
                destination["utility"]
            )

            # 6. Execute one movement
            success = self.execute_next_movement(
                destination
            )

            if not success:

                self.stop_reason = (
                    "Movement blocked or invalid"
                )

                break

        if self.stop_reason is None:

            self.stop_reason = (
                "Maximum exploration steps reached"
            )

        self.print_final_report()

    def print_final_report(self):

        stats = self.grid.get_map_statistics()

        initial_entropy = self.entropy_history[0]

        final_entropy = self.grid.get_total_entropy()

        entropy_reduction = (
            initial_entropy - final_entropy
        )

        print("\n" + "=" * 55)
        print("AKSHI-3 FINAL EXPLORATION REPORT")
        print("=" * 55)

        print(f"Stop Reason: {self.stop_reason}")
        print(f"Total Scans: {self.steps}")
        print(f"Total Movements: {len(self.path) - 1}")

        print(
            f"Total Distance: "
            f"{self.total_distance:.3f} m"
        )

        print(
            f"Final Coverage: "
            f"{stats['coverage']:.2f}%"
        )

        print(
            f"Initial Entropy: "
            f"{initial_entropy:.4f} bits"
        )

        print(
            f"Final Entropy: "
            f"{final_entropy:.4f} bits"
        )

        print(
            f"Total Entropy Reduction: "
            f"{entropy_reduction:.4f} bits"
        )

        if self.total_distance > 0:

            efficiency = (
                entropy_reduction /
                self.total_distance
            )

            print(
                f"Exploration Efficiency: "
                f"{efficiency:.4f} bits/m"
            )
