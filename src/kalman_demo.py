import numpy as np
import matplotlib.pyplot as plt

if __package__:
    from .kalman_filter import KalmanFilter
else:
    from kalman_filter import KalmanFilter

def calculate_rmse(true, estimated):

    errors = true - estimated

    squared_errors = np.sum(
        errors ** 2,
        axis=1
    )

    return np.sqrt(
        np.mean(squared_errors)
    )

def main():

    rng = np.random.default_rng(42)

    steps = 100

    process_std = 0.20

    measurement_std = 0.50

    true_position = np.zeros(2)

    odometry_position = np.zeros(2)

    kf = KalmanFilter(
        initial_position=(0, 0),
        initial_variance=0.0,
        process_variance=process_std ** 2,
        measurement_variance=measurement_std ** 2
    )

    true_history = [true_position.copy()]
    odometry_history = [odometry_position.copy()]
    kalman_history = [np.array(kf.get_position())]

    measurement_history = []
    measurement_steps = []

    uncertainty_history = [
        kf.get_uncertainty()
    ]

    for step in range(1, steps + 1):

        # Change the commanded direction over time
        angle = step * 0.08

        command = np.array([
            0.25 * np.cos(angle),
            0.25 * np.sin(angle)
        ])

        # The actual robot experiences motion noise
        motion_noise = rng.normal(
            0,
            process_std,
            size=2
        )

        true_position += command + motion_noise

        # Open-loop odometry ignores the motion noise
        odometry_position += command

        # Kalman prediction
        kf.predict(command)

        # Receive a position measurement every 5 steps
        if step % 5 == 0:

            measurement_noise = rng.normal(
                0,
                measurement_std,
                size=2
            )

            measurement = (
                true_position + measurement_noise
            )

            # Kalman correction
            kf.update(measurement)

            measurement_history.append(
                measurement.copy()
            )

            measurement_steps.append(step)

        true_history.append(
            true_position.copy()
        )

        odometry_history.append(
            odometry_position.copy()
        )

        kalman_history.append(
            np.array(kf.get_position())
        )

        uncertainty_history.append(
            kf.get_uncertainty()
        )

    true_history = np.array(true_history)
    odometry_history = np.array(odometry_history)
    kalman_history = np.array(kalman_history)

    measurement_history = np.array(
        measurement_history
    )

    uncertainty_history = np.array(
        uncertainty_history
    )

    odometry_rmse = calculate_rmse(
        true_history,
        odometry_history
    )

    kalman_rmse = calculate_rmse(
        true_history,
        kalman_history
    )

    print("=" * 45)
    print("AKSHI-3 LOCALIZATION EXPERIMENT")
    print("=" * 45)

    print(
        f"Odometry RMSE: {odometry_rmse:.4f} m"
    )

    print(
        f"Kalman RMSE: {kalman_rmse:.4f} m"
    )

    # Plot trajectories
    plt.figure(figsize=(9, 9))

    plt.plot(
        true_history[:, 0],
        true_history[:, 1],
        color="black",
        label="True trajectory"
    )

    plt.plot(
        odometry_history[:, 0],
        odometry_history[:, 1],
        linestyle="--",
        color="red",
        label="Odometry"
    )

    plt.plot(
        kalman_history[:, 0],
        kalman_history[:, 1],
        color="blue",
        label="Kalman estimate"
    )

    plt.scatter(
        measurement_history[:, 0],
        measurement_history[:, 1],
        color="green",
        alpha=0.5,
        s=18,
        label="Noisy measurements"
    )

    plt.axis("equal")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title("Robot Localization")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Calculate localization errors
    odometry_errors = np.linalg.norm(
        true_history - odometry_history,
        axis=1
    )

    kalman_errors = np.linalg.norm(
        true_history - kalman_history,
        axis=1
    )

    plt.figure(figsize=(10, 5))

    plt.plot(
        odometry_errors,
        label="Odometry error",
        color="red"
    )

    plt.plot(
        kalman_errors,
        label="Kalman error",
        color="blue"
    )

    plt.xlabel("Time step")
    plt.ylabel("Position error (m)")
    plt.title("Localization Error Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Uncertainty over time
    plt.figure(figsize=(10, 5))

    plt.plot(
        uncertainty_history[:, 0],
        label="X standard deviation"
    )

    plt.plot(
        uncertainty_history[:, 1],
        linestyle="--",
        label="Y standard deviation"
    )

    for step in measurement_steps:

        plt.axvline(
            step,
            color="gray",
            alpha=0.15
        )

    plt.xlabel("Time step")
    plt.ylabel("Uncertainty (m)")
    plt.title("Prediction and Correction Cycle")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.show()

if __name__ == "__main__":
    main()
