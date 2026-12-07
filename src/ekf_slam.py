import math
import numpy as np

def normalize_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi

class EKFSLAM:

    def __init__(
        self,
        initial_pose=(0.0, 0.0, 0.0),
        position_std=0.0,
        heading_std=0.0,
        distance_std=0.05,
        rotation_std=math.radians(2),
        range_std=0.15,
        bearing_std=math.radians(3)
    ):

        # Initially, only the robot pose is known.
        self.x = np.asarray(
            initial_pose,
            dtype=np.float64
        ).reshape(3, 1)

        self.x[2, 0] = normalize_angle(self.x[2, 0])

        self.P = np.diag([
            position_std ** 2,
            position_std ** 2,
            heading_std ** 2
        ])

        # Control noise covariance
        self.M = np.diag([
            distance_std ** 2,
            rotation_std ** 2
        ])

        # Measurement noise covariance
        self.R = np.diag([
            range_std ** 2,
            bearing_std ** 2
        ])

        # Maps landmark IDs to state indices.
        self.landmark_indices = {}

    def predict(self, distance, rotation):

        theta = self.x[2, 0]

        phi = normalize_angle(
            theta + rotation
        )

        # Robot motion Jacobian
        Fr = np.array([
            [1, 0, -distance * np.sin(phi)],
            [0, 1,  distance * np.cos(phi)],
            [0, 0, 1]
        ])

        # Control Jacobian
        V = np.array([
            [np.cos(phi), -distance * np.sin(phi)],
            [np.sin(phi),  distance * np.cos(phi)],
            [0, 1]
        ])

        n = len(self.x)

        # Full-state motion Jacobian
        F = np.eye(n)

        F[:3, :3] = Fr

        # Full-state process covariance
        Q = np.zeros((n, n))

        Q[:3, :3] = V @ self.M @ V.T

        # Update robot pose only
        self.x[0, 0] += distance * np.cos(phi)

        self.x[1, 0] += distance * np.sin(phi)

        self.x[2, 0] = phi

        # Propagate joint uncertainty
        self.P = F @ self.P @ F.T + Q

        self.P = (self.P + self.P.T) / 2

        return self.get_pose()

    def add_landmark(self, landmark_id, measurement):

        if landmark_id in self.landmark_indices:
            raise ValueError("Landmark already exists")

        r, bearing = np.asarray(
            measurement,
            dtype=np.float64
        ).reshape(2)

        if r <= 0:
            raise ValueError("Range must be positive")

        x, y, theta = self.x[:3, 0]

        alpha = theta + bearing

        # Inverse observation model
        landmark = np.array([
            [x + r * np.cos(alpha)],
            [y + r * np.sin(alpha)]
        ])

        # Jacobian with respect to robot pose
        Gr = np.array([
            [1, 0, -r * np.sin(alpha)],
            [0, 1,  r * np.cos(alpha)]
        ])

        # Jacobian with respect to measurement
        Gz = np.array([
            [np.cos(alpha), -r * np.sin(alpha)],
            [np.sin(alpha),  r * np.cos(alpha)]
        ])

        old_size = len(self.x)

        # Jacobian with respect to entire state
        Gx = np.zeros((2, old_size))

        Gx[:, :3] = Gr

        # Cross-covariance with existing state
        cross_covariance = self.P @ Gx.T

        # New landmark covariance
        landmark_covariance = (
            Gx @ self.P @ Gx.T
            + Gz @ self.R @ Gz.T
        )

        # Expand covariance matrix
        self.P = np.block([
            [self.P, cross_covariance],
            [
                cross_covariance.T,
                landmark_covariance
            ]
        ])

        # Expand state vector
        self.x = np.vstack([
            self.x,
            landmark
        ])

        self.P = (self.P + self.P.T) / 2

        # Save landmark's starting index
        self.landmark_indices[landmark_id] = old_size

        return self.get_landmark(landmark_id)

    def observation_model(self, landmark_id):

        index = self.landmark_indices[landmark_id]

        x, y, theta = self.x[:3, 0]

        lx, ly = self.x[index:index + 2, 0]

        dx = lx - x

        dy = ly - y

        q = dx ** 2 + dy ** 2

        if q < 1e-12:
            raise ValueError(
                "Landmark is too close to robot"
            )

        r = np.sqrt(q)

        bearing = normalize_angle(
            np.arctan2(dy, dx) - theta
        )

        predicted_measurement = np.array([
            [r],
            [bearing]
        ])

        # Robot observation Jacobian
        Hr = np.array([
            [-dx / r, -dy / r, 0],
            [dy / q, -dx / q, -1]
        ])

        # Landmark observation Jacobian
        Hl = np.array([
            [dx / r, dy / r],
            [-dy / q, dx / q]
        ])

        # Full-state observation Jacobian
        H = np.zeros((2, len(self.x)))

        H[:, :3] = Hr

        H[:, index:index + 2] = Hl

        return predicted_measurement, H

    def update(self, landmark_id, measurement):

        z = np.asarray(
            measurement,
            dtype=np.float64
        ).reshape(2, 1)

        if not np.all(np.isfinite(z)):
            raise ValueError("Invalid measurement")

        if z[0, 0] <= 0:
            raise ValueError("Range must be positive")

        # First observation initializes the landmark.
        if landmark_id not in self.landmark_indices:

            self.add_landmark(
                landmark_id, z
            )

            return "initialized"

        # Existing landmark: perform EKF correction.
        z_predicted, H = self.observation_model(
            landmark_id
        )

        innovation = z - z_predicted

        innovation[1, 0] = normalize_angle(
            innovation[1, 0]
        )

        # Innovation covariance
        S = H @ self.P @ H.T + self.R

        # Kalman gain
        K = np.linalg.solve(
            S.T,
            (self.P @ H.T).T
        ).T

        # Update the entire joint state
        self.x = self.x + K @ innovation

        self.x[2, 0] = normalize_angle(
            self.x[2, 0]
        )

        # Joseph form covariance correction
        I = np.eye(len(self.x))

        A = I - K @ H

        self.P = (
            A @ self.P @ A.T
            + K @ self.R @ K.T
        )

        self.P = (self.P + self.P.T) / 2

        return "updated"

    def get_pose(self):

        return tuple(
            map(float, self.x[:3, 0])
        )

    def get_landmark(self, landmark_id):

        index = self.landmark_indices[landmark_id]

        return tuple(
            map(
                float,
                self.x[index:index + 2, 0]
            )
        )

    def get_landmarks(self):

        return {
            landmark_id: self.get_landmark(landmark_id)
            for landmark_id in self.landmark_indices
        }

    def get_pose_covariance(self):

        return self.P[:3, :3].copy()

    def get_landmark_covariance(self, landmark_id):

        index = self.landmark_indices[landmark_id]

        return self.P[
            index:index + 2,
            index:index + 2
        ].copy()

    def number_of_landmarks(self):

        return len(self.landmark_indices)

if __name__ == "__main__":

    slam = EKFSLAM()

    print("Initial state:\n", slam.x)

    slam.predict(1.0, math.radians(30))

    slam.update(
        landmark_id=1,
        measurement=(3.0, math.radians(20))
    )

    print("\nRobot pose:", slam.get_pose())

    print("Landmarks:", slam.get_landmarks())

    print("\nState vector:\n", slam.x)

    print("\nCovariance matrix:\n", slam.P)

    print("Covariance shape:", slam.P.shape)
