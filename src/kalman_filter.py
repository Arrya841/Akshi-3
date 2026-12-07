import numpy as np

class KalmanFilter:

    def __init__(
        self,
        initial_position=(0.0, 0.0),
        initial_variance=1.0,
        process_variance=0.04,
        measurement_variance=0.25
    ):

        if initial_variance < 0:
            raise ValueError("Invalid initial variance")

        if process_variance < 0:
            raise ValueError("Invalid process variance")

        if measurement_variance <= 0:
            raise ValueError("Measurement variance must be positive")

        # State vector
        self.x = np.asarray(
            initial_position,
            dtype=np.float64
        ).reshape(2, 1)

        # State covariance
        self.P = np.eye(2) * initial_variance

        # State transition matrix
        self.F = np.eye(2)

        # Control input matrix
        self.B = np.eye(2)

        # Observation matrix
        self.H = np.eye(2)

        # Process noise covariance
        self.Q = np.eye(2) * process_variance

        # Measurement noise covariance
        self.R = np.eye(2) * measurement_variance

        self.I = np.eye(2)

        self.K = np.zeros((2, 2))

        self.innovation = np.zeros((2, 1))

    def predict(self, displacement):

        u = np.asarray(
            displacement,
            dtype=np.float64
        ).reshape(2, 1)

        # Predict new position
        self.x = (
            self.F @ self.x
            + self.B @ u
        )

        # Predict new covariance
        self.P = (
            self.F @ self.P @ self.F.T
            + self.Q
        )

        return self.get_position()

    def update(self, measurement):

        z = np.asarray(
            measurement,
            dtype=np.float64
        ).reshape(2, 1)

        # Difference between measurement and prediction
        self.innovation = z - self.H @ self.x

        # Innovation covariance
        S = (
            self.H @ self.P @ self.H.T
            + self.R
        )

        # Kalman gain
        # Solve a linear system instead of explicitly
        # calculating the matrix inverse.
        self.K = np.linalg.solve(
            S.T,
            (self.P @ self.H.T).T
        ).T

        # Correct the state estimate
        self.x = (
            self.x
            + self.K @ self.innovation
        )

        # Joseph form covariance update
        A = self.I - self.K @ self.H

        self.P = (
            A @ self.P @ A.T
            + self.K @ self.R @ self.K.T
        )

        # Maintain numerical symmetry
        self.P = (self.P + self.P.T) / 2

        return self.get_position()

    def get_position(self):

        return (
            float(self.x[0, 0]),
            float(self.x[1, 0])
        )

    def get_covariance(self):

        return self.P.copy()

    def get_uncertainty(self):

        return np.sqrt(
            np.maximum(np.diag(self.P), 0)
        )

    def get_kalman_gain(self):

        return self.K.copy()

if __name__ == "__main__":

    kf = KalmanFilter(
        initial_position=(0, 0),
        initial_variance=1.0,
        process_variance=0.04,
        measurement_variance=0.25
    )

    print("Initial Position:", kf.get_position())
    print("Initial Covariance:\n", kf.P)

    kf.predict((1, 0.5))

    print("\nPredicted Position:", kf.get_position())
    print("Predicted Covariance:\n", kf.P)

    kf.update((0.9, 0.7))

    print("\nCorrected Position:", kf.get_position())
    print("Kalman Gain:\n", kf.K)
    print("Corrected Covariance:\n", kf.P)
