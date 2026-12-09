import numpy as np

from dataclasses import dataclass

def normalize_angle(angle):

    return (angle + np.pi) % (2 * np.pi) - np.pi

def relative_pose(pose_i, pose_j):

    xi, yi, theta_i = pose_i
    xj, yj, theta_j = pose_j

    dx = xj - xi
    dy = yj - yi

    c = np.cos(theta_i)
    s = np.sin(theta_i)

    return np.array([
        c * dx + s * dy,
        -s * dx + c * dy,
        normalize_angle(theta_j - theta_i)
    ])

def compose_pose(pose, measurement):

    x, y, theta = pose

    dx, dy, dtheta = measurement

    c = np.cos(theta)
    s = np.sin(theta)

    return np.array([
        x + c * dx - s * dy,
        y + s * dx + c * dy,
        normalize_angle(theta + dtheta)
    ])

@dataclass
class PoseConstraint:

    i: int
    j: int

    measurement: np.ndarray
    information: np.ndarray

    kind: str = "odometry"

class PoseGraph:

    def __init__(self):

        self.poses = []

        self.constraints = []

    def add_pose(self, pose):

        pose = np.asarray(
            pose,
            dtype=np.float64
        ).reshape(3).copy()

        if not np.all(np.isfinite(pose)):
            raise ValueError("Invalid pose")

        pose[2] = normalize_angle(pose[2])

        self.poses.append(pose)

        return len(self.poses) - 1

    def add_constraint(
        self,
        i,
        j,
        measurement,
        information=None,
        kind="odometry"
    ):

        if not (
            0 <= i < len(self.poses)
            and 0 <= j < len(self.poses)
        ):
            raise IndexError("Invalid pose index")

        if i == j:
            raise ValueError("Self constraint")

        measurement = np.asarray(
            measurement,
            dtype=np.float64
        ).reshape(3).copy()

        if not np.all(np.isfinite(measurement)):
            raise ValueError("Invalid measurement")

        measurement[2] = normalize_angle(
            measurement[2]
        )

        if information is None:
            information = np.eye(3)

        information = np.asarray(
            information,
            dtype=np.float64
        ).reshape(3, 3).copy()

        if not np.all(np.isfinite(information)):
            raise ValueError("Invalid information matrix")

        if not np.allclose(
            information,
            information.T
        ):
            raise ValueError(
                "Information matrix must be symmetric"
            )

        if np.min(
            np.linalg.eigvalsh(information)
        ) <= 0:
            raise ValueError(
                "Information matrix must be positive definite"
            )

        self.constraints.append(
            PoseConstraint(
                i,
                j,
                measurement,
                information,
                kind
            )
        )

    def error_and_jacobians(self, edge):

        pose_i = self.poses[edge.i]
        pose_j = self.poses[edge.j]

        xi, yi, theta_i = pose_i
        xj, yj, theta_j = pose_j

        dx = xj - xi
        dy = yj - yi

        c = np.cos(theta_i)
        s = np.sin(theta_i)

        prediction = relative_pose(
            pose_i,
            pose_j
        )

        error = prediction - edge.measurement

        error[2] = normalize_angle(
            error[2]
        )

        # Jacobian with respect to pose i
        A = np.array([
            [-c, -s, -s * dx + c * dy],
            [ s, -c, -c * dx - s * dy],
            [ 0,  0, -1]
        ])

        # Jacobian with respect to pose j
        B = np.array([
            [ c, s, 0],
            [-s, c, 0],
            [ 0, 0, 1]
        ])

        return error, A, B

    def total_error(self):

        cost = 0.0

        for edge in self.constraints:

            e, _, _ = (
                self.error_and_jacobians(edge)
            )

            cost += (
                e.T @ edge.information @ e
            )

        return float(cost)

    def build_linear_system(self):

        dimension = 3 * len(self.poses)

        H = np.zeros(
            (dimension, dimension)
        )

        b = np.zeros(dimension)

        for edge in self.constraints:

            e, A, B = (
                self.error_and_jacobians(edge)
            )

            omega = edge.information

            i = 3 * edge.i
            j = 3 * edge.j

            si = slice(i, i + 3)
            sj = slice(j, j + 3)

            # Hessian blocks
            H[si, si] += A.T @ omega @ A
            H[si, sj] += A.T @ omega @ B

            H[sj, si] += B.T @ omega @ A
            H[sj, sj] += B.T @ omega @ B

            # Gradient blocks
            b[si] += A.T @ omega @ e
            b[sj] += B.T @ omega @ e

        return H, b

    def is_connected(self):

        if not self.poses:
            return False

        neighbors = [
            [] for _ in self.poses
        ]

        for edge in self.constraints:

            neighbors[edge.i].append(edge.j)
            neighbors[edge.j].append(edge.i)

        visited = {0}
        stack = [0]

        while stack:

            current = stack.pop()

            for neighbor in neighbors[current]:

                if neighbor not in visited:

                    visited.add(neighbor)
                    stack.append(neighbor)

        return len(visited) == len(self.poses)

    def optimize(
        self,
        max_iterations=50,
        tolerance=1e-6,
        damping=1e-6,
        verbose=True
    ):

        if max_iterations <= 0:
            raise ValueError("Invalid iteration count")

        if tolerance <= 0 or damping < 0:
            raise ValueError("Invalid optimizer parameters")

        if not self.poses:
            raise ValueError("Pose graph is empty")

        if not self.is_connected():
            raise ValueError("Pose graph is disconnected")

        error_history = [
            self.total_error()
        ]

        if len(self.poses) == 1:

            return {
                "converged": True,
                "iterations": 0,
                "status": "single_pose",
                "error_history": error_history
            }

        converged = False
        status = "maximum_iterations"

        for iteration in range(max_iterations):

            H, b = self.build_linear_system()

            # Fix the first pose by removing its
            # three variables from the linear system.
            H_reduced = H[3:, 3:]

            b_reduced = b[3:]

            # Small diagonal damping
            H_reduced = (
                H_reduced
                + damping * np.eye(
                    len(b_reduced)
                )
            )

            try:

                delta = np.linalg.solve(
                    H_reduced,
                    -b_reduced
                )

            except np.linalg.LinAlgError:

                status = "singular_system"
                break

            if np.linalg.norm(delta) < tolerance:

                converged = True
                status = "small_update"
                break

            old_poses = np.array(
                self.poses
            )

            previous_error = error_history[-1]

            accepted = False

            # Backtracking line search:
            # accept only an error-reducing update.
            scale = 1.0

            for _ in range(15):

                candidate = old_poses.copy()

                candidate[1:] += (
                    scale * delta.reshape(-1, 3)
                )

                candidate[:, 2] = normalize_angle(
                    candidate[:, 2]
                )

                self.poses = [
                    p.copy() for p in candidate
                ]

                new_error = self.total_error()

                if new_error < previous_error:

                    accepted = True
                    break

                scale *= 0.5

            if not accepted:

                self.poses = [
                    p.copy() for p in old_poses
                ]

                status = "no_improving_step"
                break

            error_history.append(new_error)

            if verbose:

                print(
                    f"Iteration {iteration + 1}: "
                    f"Error = {new_error:.8f}"
                )

            improvement = (
                previous_error - new_error
            )

            if (
                np.linalg.norm(scale * delta)
                < tolerance
                or improvement
                < tolerance * (1 + previous_error)
            ):

                converged = True
                status = "converged"
                break

        return {
            "converged": converged,
            "iterations": iteration + 1,
            "status": status,
            "error_history": error_history
        }

    def get_poses(self):

        return np.asarray(
            self.poses
        ).reshape(-1, 3).copy()
