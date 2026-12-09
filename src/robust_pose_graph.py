import numpy as np

if __package__:
    from .pose_graph import PoseGraph

    from .robust_loss import (
        robust_cost,
        robust_weight,
        validate_scale
    )
else:
    from pose_graph import PoseGraph

    from robust_loss import (
        robust_cost,
        robust_weight,
        validate_scale
    )

class RobustPoseGraph(PoseGraph):

    def __init__(
        self,
        kernel="cauchy",
        delta=2.8,
        robust_odometry=False
    ):

        super().__init__()

        if kernel not in (
            "none", "huber", "cauchy"
        ):
            raise ValueError("Unknown kernel")

        validate_scale(delta)

        self.kernel = kernel

        self.delta = delta

        self.robust_odometry = robust_odometry

    def get_edge_kernel(self, edge):

        # Apply robust estimation to loop closures.
        if edge.kind == "loop_closure":
            return self.kernel

        # Optionally robustify odometry constraints.
        if self.robust_odometry:
            return self.kernel

        return "none"

    def normalized_residual(self, edge):

        error, _, _ = self.error_and_jacobians(
            edge
        )

        squared_distance = float(
            error.T
            @ edge.information
            @ error
        )

        return np.sqrt(
            max(squared_distance, 0.0)
        )

    def get_edge_weight(self, edge):

        residual = self.normalized_residual(
            edge
        )

        kernel = self.get_edge_kernel(edge)

        return float(
            robust_weight(
                residual,
                kernel,
                self.delta
            )
        )

    def total_error(self):

        total = 0.0

        for edge in self.constraints:

            residual = self.normalized_residual(
                edge
            )

            kernel = self.get_edge_kernel(edge)

            total += float(
                robust_cost(
                    residual,
                    kernel,
                    self.delta
                )
            )

        return total

    def build_linear_system(self):

        dimension = 3 * len(self.poses)

        H = np.zeros(
            (dimension, dimension)
        )

        b = np.zeros(dimension)

        for edge in self.constraints:

            error, A, B = (
                self.error_and_jacobians(edge)
            )

            squared_distance = float(
                error.T
                @ edge.information
                @ error
            )

            residual = np.sqrt(
                max(squared_distance, 0.0)
            )

            kernel = self.get_edge_kernel(
                edge
            )

            weight = float(
                robust_weight(
                    residual,
                    kernel,
                    self.delta
                )
            )

            # Robustly weighted information matrix
            omega = weight * edge.information

            i = 3 * edge.i
            j = 3 * edge.j

            si = slice(i, i + 3)
            sj = slice(j, j + 3)

            # Hessian contributions
            H[si, si] += A.T @ omega @ A

            H[si, sj] += A.T @ omega @ B

            H[sj, si] += B.T @ omega @ A

            H[sj, sj] += B.T @ omega @ B

            # Gradient contributions
            b[si] += A.T @ omega @ error

            b[sj] += B.T @ omega @ error

        return H, b

    def get_constraint_statistics(self):

        statistics = []

        for edge in self.constraints:

            statistics.append({
                "from_id": edge.i,
                "to_id": edge.j,
                "kind": edge.kind,
                "kernel": self.get_edge_kernel(
                    edge
                ),
                "residual": self.normalized_residual(
                    edge
                ),
                "weight": self.get_edge_weight(
                    edge
                )
            })

        return statistics

    def get_suspicious_constraints(
        self,
        min_weight=0.1
    ):

        return [
            item
            for item in self.get_constraint_statistics()
            if item["weight"] < min_weight
        ]
