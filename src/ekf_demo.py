import math
import numpy as np
import matplotlib.pyplot as plt

if __package__:
    from .extended_kalman_filter import (
        ExtendedKalmanFilter,
        normalize_angle
    )
else:
    from extended_kalman_filter import (
        ExtendedKalmanFilter,
        normalize_angle
    )

def move_robot(state, distance, rotation):

    x, y, theta = state

    theta = normalize_angle(theta + rotation)

    x += distance * np.cos(theta)

    y += distance * np.sin(theta)

    return np.array([x, y, theta])

def observe_landmark(
    true_state,
    landmark,
    rng,
    range_std,
    bearing_std
):

    x, y, theta = true_state

    lx, ly = landmark

    dx = lx - x
    dy = ly - y

    distance = np.hypot(dx, dy)

    bearing = normalize_angle(
        np.arctan2(dy, dx) - theta
    )

    measured_range = (
        distance
        + rng.normal(0, range_std)
    )

    measured_bearing = normalize_angle(
        bearing
        + rng.normal(0, bearing_std)
    )

    return np.array([
        measured_range,
        measured_bearing
    ])

def calculate_rmse(true, estimated):

    errors = true[:, :2] - estimated[:, :2]

    return np.sqrt(
        np.mean(
            np.sum(errors ** 2, axis=1)
        )
    )

def main():

    rng = np.random.default_rng(42)

    steps = 150

    distance_std = 0.05
    rotation_std = math.radians(2)

    range_std = 0.15
    bearing_std = math.radians(3)

    sensor_range = 5.0

    landmarks = np.array([
        [0, 0],
        [0, 8],
        [8, 0],
        [8, 8],
        [4, 4],
        [2, 6],
        [6, 2]
    ], dtype=float)

    true_state = np.array([
        2.0, 2.0, 0.0
    ])

    odometry_state = true_state.copy()

    ekf = ExtendedKalmanFilter(
        initial_pose=(2.2, 1.8, math.radians(5)),
        position_std=0.5,
        heading_std=math.radians(10),
        distance_std=distance_std,
        rotation_std=rotation_std,
        range_std=range_std,
        bearing_std=bearing_std
    )

    true_history = [true_state.copy()]

    odometry_history = [odometry_state.copy()]

    ekf_history = [np.array(ekf.get_pose())]

    uncertainty_history = [
        ekf.get_uncertainty()
    ]

    observation_counts = []

    for step in range(steps):

        # Nominal motion commands
        distance = 0.12

        rotation = math.radians(3)

        # True movement with process noise
        actual_distance = (
            distance + rng.normal(0, distance_std)
        )

        actual_rotation = (
            rotation + rng.normal(0, rotation_std)
        )

        true_state = move_robot(
            true_state,
            actual_distance,
            actual_rotation
        )

        # Odometry-only estimation
        odometry_state = move_robot(
            odometry_state,
            distance,
            rotation
        )

        # EKF prediction
        ekf.predict(distance, rotation)

        count = 0

        # Simulated landmark sensor
        for landmark in landmarks:

            true_range = np.linalg.norm(
                landmark - true_state[:2]
            )

            if not 0.2 < true_range <= sensor_range:
                continue

            # Skip observations too close to the estimate
            estimated_range = np.linalg.norm(
                landmark
                - np.array(ekf.get_pose()[:2])
            )

            if estimated_range < 0.05:
                continue

            measurement = observe_landmark(
                true_state,
                landmark,
                rng,
                range_std,
                bearing_std
            )

            if measurement[0] <= 0:
                continue

            # Filter receives only the measurement
            # and the known landmark coordinates.
            ekf.update(
                measurement,
                landmark
            )

            count += 1

        true_history.append(
            true_state.copy()
        )

        odometry_history.append(
            odometry_state.copy()
        )

        ekf_history.append(
            np.array(ekf.get_pose())
        )

        uncertainty_history.append(
            ekf.get_uncertainty()
        )

        observation_counts.append(count)

    true_history = np.array(true_history)

    odometry_history = np.array(odometry_history)

    ekf_history = np.array(ekf_history)

    uncertainty_history = np.array(
        uncertainty_history
    )

    # Localization accuracy
    odometry_rmse = calculate_rmse(
        true_history,
        odometry_history
    )

    ekf_rmse = calculate_rmse(
        true_history,
        ekf_history
    )

    print("=" * 50)
    print("AKSHI-3 EKF LOCALIZATION")
    print("=" * 50)

    print(f"Odometry RMSE: {odometry_rmse:.4f} m")
    print(f"EKF RMSE: {ekf_rmse:.4f} m")

    print(
        "Total landmark observations:",
        sum(observation_counts)
    )

    # Trajectory visualization
    plt.figure(figsize=(9, 9))

    plt.plot(
        true_history[:, 0],
        true_history[:, 1],
        color="black",
        label="Ground truth"
    )

    plt.plot(
        odometry_history[:, 0],
        odometry_history[:, 1],
        color="red",
        linestyle="--",
        label="Odometry"
    )

    plt.plot(
        ekf_history[:, 0],
        ekf_history[:, 1],
        color="blue",
        label="EKF estimate"
    )

    plt.scatter(
        landmarks[:, 0],
        landmarks[:, 1],
        color="orange",
        marker="D",
        s=80,
        label="Known landmarks"
    )

    plt.axis("equal")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title("Landmark-Based EKF Localization")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Position errors
    odometry_error = np.linalg.norm(
        true_history[:, :2]
        - odometry_history[:, :2],
        axis=1
    )

    ekf_error = np.linalg.norm(
        true_history[:, :2]
        - ekf_history[:, :2],
        axis=1
    )

    plt.figure(figsize=(10, 5))

    plt.plot(
        odometry_error,
        label="Odometry error"
    )

    plt.plot(
        ekf_error,
        label="EKF error"
    )

    plt.xlabel("Time step")
    plt.ylabel("Position error (m)")
    plt.title("Localization Error")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Orientation errors
    odometry_heading_error = np.degrees(
        normalize_angle(
            true_history[:, 2]
            - odometry_history[:, 2]
        )
    )

    ekf_heading_error = np.degrees(
        normalize_angle(
            true_history[:, 2]
            - ekf_history[:, 2]
        )
    )

    plt.figure(figsize=(10, 5))

    plt.plot(
        odometry_heading_error,
        label="Odometry heading error"
    )

    plt.plot(
        ekf_heading_error,
        label="EKF heading error"
    )

    plt.xlabel("Time step")
    plt.ylabel("Heading error (degrees)")
    plt.title("Orientation Estimation")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Position uncertainty
    plt.figure(figsize=(10, 5))

    plt.plot(
        uncertainty_history[:, 0],
        label="X uncertainty"
    )

    plt.plot(
        uncertainty_history[:, 1],
        label="Y uncertainty"
    )

    plt.xlabel("Time step")
    plt.ylabel("Standard deviation (m)")
    plt.title("EKF Position Uncertainty")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.show()

if __name__ == "__main__":
    main()
