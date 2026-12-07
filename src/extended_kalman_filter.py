import math
import numpy as np

def normalize_angle(angle):

    return (angle + np.pi) % (2 * np.pi) - np.pi

class ExtendedKalmanFilter:

    def __init__(
        self,
        initial_pose=(0.0, 0.0, 0.0),
        position_std=0.5,
        heading_std=math.radians(10),
        distance_std=0.05,
        rotation_std=math.radians(2),
        range_std=0.15,
        bearing_std=math.radians(3)
    ):

        # State: x, y, theta
        self.x = np.asarray(
            initial_pose,
            dtype=np.float64
        ).reshape(3, 1)

        self.x[2, 0] = normalize_angle(
            self.x[2, 0]
        )

        # Initial state covariance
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

        self.I = np.eye(3)

        self.K = np.zeros((3, 2))

        self.innovation = np.zeros((2, 1))

    def motion_model(self, state, control):

        x, y, theta = state.flatten()

        distance, rotation = control

        phi = normalize_angle(theta + rotation)

        new_x = x + distance * np.cos(phi)

        new_y = y + distance * np.sin(phi)

        return np.array([
            [new_x],
            [new_y],
            [phi]
        ])

    def motion_jacobian(self, state, control):

        theta = state[2, 0]

        distance, rotation = control

        phi = theta + rotation

        F = np.array([
            [1, 0, -distance * np.sin(phi)],
            [0, 1,  distance * np.cos(phi)],
            [0, 0, 1]
        ])

        return F

    def control_jacobian(self, state, control):

        theta = state[2, 0]

        distance, rotation = control

        phi = theta + rotation

        V = np.array([
            [np.cos(phi), -distance * np.sin(phi)],
            [np.sin(phi),  distance * np.cos(phi)],
            [0, 1]
        ])

        return V

    def predict(self, distance, rotation):

        control = (distance, rotation)

        # Evaluate Jacobians before changing state
        F = self.motion_jacobian(
            self.x, control
        )

        V = self.control_jacobian(
            self.x, control
        )

        # Nonlinear state prediction
        self.x = self.motion_model(
            self.x, control
        )

        # Covariance prediction
        self.P = (
            F @ self.P @ F.T
            + V @ self.M @ V.T
        )

        self.P = (self.P + self.P.T) / 2

        return self.get_pose()

    def observation_model(self, state, landmark):

        x, y, theta = state.flatten()

        lx, ly = landmark

        dx = lx - x
        dy = ly - y

        distance = np.hypot(dx, dy)

        bearing = normalize_angle(
            np.arctan2(dy, dx) - theta
        )

        return np.array([
            [distance],
            [bearing]
        ])

    def observation_jacobian(self, state, landmark):

        x, y, theta = state.flatten()

        lx, ly = landmark

        dx = lx - x
        dy = ly - y

        q = dx ** 2 + dy ** 2

        if q < 1e-12:
            raise ValueError(
                "Landmark is too close to robot"
            )

        distance = np.sqrt(q)

        H = np.array([
            [-dx / distance, -dy / distance, 0],
            [dy / q, -dx / q, -1]
        ])

        return H

    def update(self, measurement, landmark):

        z = np.asarray(
            measurement,
            dtype=np.float64
        ).reshape(2, 1)

        # Predicted landmark measurement
        z_predicted = self.observation_model(
            self.x, landmark
        )

        H = self.observation_jacobian(
            self.x, landmark
        )

        # Innovation
        self.innovation = z - z_predicted

        self.innovation[1, 0] = normalize_angle(
            self.innovation[1, 0]
        )

        # Innovation covariance
        S = (
            H @ self.P @ H.T
            + self.R
        )

        # Calculate Kalman gain
        self.K = np.linalg.solve(
            S.T,
            (self.P @ H.T).T
        ).T

        # Correct the robot pose
        self.x = (
            self.x
            + self.K @ self.innovation
        )

        self.x[2, 0] = normalize_angle(
            self.x[2, 0]
        )

        # Joseph form covariance update
        A = self.I - self.K @ H

        self.P = (
            A @ self.P @ A.T
            + self.K @ self.R @ self.K.T
        )

        self.P = (self.P + self.P.T) / 2

        return self.get_pose()

    def get_pose(self):

        return tuple(
            map(float, self.x.flatten())
        )

    def get_covariance(self):

        return self.P.copy()

    def get_uncertainty(self):

        return np.sqrt(
            np.maximum(np.diag(self.P), 0)
        )

if __name__ == "__main__":

    ekf = ExtendedKalmanFilter(
        initial_pose=(2, 1, math.radians(30))
    )

    landmark = (5, 5)

    print("Initial pose:", ekf.get_pose())

    ekf.predict(
        distance=1.0,
        rotation=math.radians(10)
    )

    print("\nPredicted pose:", ekf.get_pose())

    print("\nPredicted covariance:")
    print(ekf.P)

    measurement = (
        4.1,
        math.radians(20)
    )

    ekf.update(measurement, landmark)

    print("\nCorrected pose:", ekf.get_pose())

    print("\nKalman gain:")
    print(ekf.K)

    print("\nCorrected covariance:")
    print(ekf.P)
