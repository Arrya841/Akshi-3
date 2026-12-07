import math
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.patches import Ellipse

if __package__:
    from .ekf_slam import EKFSLAM, normalize_angle
else:
    from ekf_slam import EKFSLAM, normalize_angle

def move_robot(state, distance, rotation):

    x, y, theta = state

    theta = normalize_angle(theta + rotation)

    return np.array([
        x + distance * np.cos(theta),
        y + distance * np.sin(theta),
        theta
    ])

def generate_observation(
    pose,
    landmark,
    rng,
    range_std,
    bearing_std
):

    dx = landmark[0] - pose[0]

    dy = landmark[1] - pose[1]

    r = np.hypot(dx, dy)

    bearing = normalize_angle(
        np.arctan2(dy, dx) - pose[2]
    )

    return (
        r + rng.normal(0, range_std),
        normalize_angle(
            bearing + rng.normal(0, bearing_std)
        )
    )

def plot_covariance(
    ax,
    mean,
    covariance,
    color="blue"
):

    covariance = (
        covariance + covariance.T
    ) / 2

    eigenvalues, eigenvectors = np.linalg.eigh(
        covariance
    )

    eigenvalues = np.maximum(
        eigenvalues, 0
    )

    order = np.argsort(eigenvalues)[::-1]

    eigenvalues = eigenvalues[order]

    eigenvectors = eigenvectors[:, order]

    angle = np.degrees(
        np.arctan2(
            eigenvectors[1, 0],
            eigenvectors[0, 0]
        )
    )

    # 95% Gaussian confidence ellipse
    scale = np.sqrt(5.991)

    width, height = (
        2 * scale * np.sqrt(eigenvalues)
    )

    ellipse = Ellipse(
        xy=mean,
        width=width,
        height=height,
        angle=angle,
        edgecolor=color,
        facecolor="none",
        linewidth=1.5,
        alpha=0.7
    )

    ax.add_patch(ellipse)

def calculate_rmse(true, estimated):

    error = true[:, :2] - estimated[:, :2]

    return np.sqrt(
        np.mean(
            np.sum(error ** 2, axis=1)
        )
    )

def main():

    rng = np.random.default_rng(42)

    steps = 240

    distance_std = 0.03

    rotation_std = math.radians(1.5)

    range_std = 0.12

    bearing_std = math.radians(2)

    sensor_range = 4.0

    # Ground-truth landmarks.
    # These coordinates are NOT provided to EKF-SLAM.
    true_landmarks = {
        0: (0, 0),
        1: (2, 1),
        2: (5, 1),
        3: (7, 3),
        4: (7, 6),
        5: (5, 8),
        6: (2, 7),
        7: (0, 5),
        8: (3, 4),
        9: (5, 5)
    }

    true_pose = np.array([
        1.0, 2.0, 0.0
    ])

    odometry_pose = true_pose.copy()

    slam = EKFSLAM(
        initial_pose=tuple(true_pose),
        position_std=0.0,
        heading_std=0.0,
        distance_std=distance_std,
        rotation_std=rotation_std,
        range_std=range_std,
        bearing_std=bearing_std
    )

    true_history = [true_pose.copy()]

    odometry_history = [
        odometry_pose.copy()
    ]

    slam_history = [
        np.array(slam.get_pose())
    ]

    landmark_count_history = [0]

    pose_uncertainty_history = [0]

    for step in range(steps):

        distance = 0.12

        rotation = math.radians(2.5)

        # True robot experiences motion noise
        actual_distance = (
            distance
            + rng.normal(0, distance_std)
        )

        actual_rotation = (
            rotation
            + rng.normal(0, rotation_std)
        )

        true_pose = move_robot(
            true_pose,
            actual_distance,
            actual_rotation
        )

        # Odometry-only estimate
        odometry_pose = move_robot(
            odometry_pose,
            distance,
            rotation
        )

        # Predict EKF-SLAM state
        slam.predict(
            distance,
            rotation
        )

        # Simulate sensor measurements
        for landmark_id, landmark in true_landmarks.items():

            true_range = np.linalg.norm(
                np.asarray(landmark)
                - true_pose[:2]
            )

            if not 0.2 < true_range <= sensor_range:
                continue

            measurement = generate_observation(
                true_pose,
                landmark,
                rng,
                range_std,
                bearing_std
            )

            if measurement[0] <= 0:
                continue

            if landmark_id in slam.landmark_indices:

                estimated_range = np.linalg.norm(
                    np.asarray(
                        slam.get_landmark(landmark_id)
                    )
                    - np.asarray(slam.get_pose()[:2])
                )

                if estimated_range < 0.05:
                    continue

            # No true landmark coordinates passed here.
            status = slam.update(
                landmark_id,
                measurement
            )

            if status == "initialized":

                print(
                    f"Step {step + 1}: "
                    f"Discovered landmark {landmark_id}"
                )

        true_history.append(true_pose.copy())

        odometry_history.append(
            odometry_pose.copy()
        )

        slam_history.append(
            np.array(slam.get_pose())
        )

        landmark_count_history.append(
            slam.number_of_landmarks()
        )

        pose_uncertainty_history.append(
            np.sqrt(
                max(
                    np.trace(
                        slam.P[:2, :2]
                    ),
                    0
                )
            )
        )

    true_history = np.array(true_history)

    odometry_history = np.array(
        odometry_history
    )

    slam_history = np.array(slam_history)

    estimated_landmarks = slam.get_landmarks()

    # Evaluate localization accuracy
    odometry_rmse = calculate_rmse(
        true_history,
        odometry_history
    )

    slam_rmse = calculate_rmse(
        true_history,
        slam_history
    )

    landmark_errors = []

    for landmark_id, estimate in estimated_landmarks.items():

        error = np.linalg.norm(
            np.asarray(estimate)
            - np.asarray(
                true_landmarks[landmark_id]
            )
        )

        landmark_errors.append(error)

    print("\n" + "=" * 45)
    print("AKSHI-3 EKF-SLAM RESULTS")
    print("=" * 45)

    print(
        "Discovered landmarks:",
        slam.number_of_landmarks()
    )

    print(
        f"Odometry RMSE: "
        f"{odometry_rmse:.4f} m"
    )

    print(
        f"SLAM RMSE: "
        f"{slam_rmse:.4f} m"
    )

    if landmark_errors:

        print(
            f"Landmark RMSE: "
            f"{np.sqrt(np.mean(np.square(landmark_errors))):.4f} m"
        )

    print(
        "Final covariance shape:",
        slam.P.shape
    )

    # Plot trajectories and landmarks
    fig, ax = plt.subplots(figsize=(10, 10))

    ax.plot(
        true_history[:, 0],
        true_history[:, 1],
        color="black",
        label="True trajectory"
    )

    ax.plot(
        odometry_history[:, 0],
        odometry_history[:, 1],
        color="red",
        linestyle="--",
        label="Odometry"
    )

    ax.plot(
        slam_history[:, 0],
        slam_history[:, 1],
        color="blue",
        label="EKF-SLAM"
    )

    truth = np.array(
        list(true_landmarks.values())
    )

    ax.scatter(
        truth[:, 0],
        truth[:, 1],
        marker="*",
        color="black",
        s=100,
        label="True landmarks"
    )

    for landmark_id, estimate in estimated_landmarks.items():

        ax.scatter(
            *estimate,
            color="orange",
            marker="D",
            s=45
        )

        ax.text(
            estimate[0] + 0.1,
            estimate[1] + 0.1,
            f"L{landmark_id}"
        )

        plot_covariance(
            ax,
            estimate,
            slam.get_landmark_covariance(
                landmark_id
            ),
            color="orange"
        )

    ax.scatter(
        [],
        [],
        color="orange",
        marker="D",
        label="Estimated landmarks"
    )

    plot_covariance(
        ax,
        slam.get_pose()[:2],
        slam.P[:2, :2],
        color="blue"
    )

    ax.set_aspect("equal")

    ax.set_xlabel("X (m)")

    ax.set_ylabel("Y (m)")

    ax.set_title("Akshi-3 EKF-SLAM")

    ax.legend()

    ax.grid(True)

    fig.tight_layout()

    # Localization error comparison
    plt.figure(figsize=(10, 5))

    plt.plot(
        np.linalg.norm(
            true_history[:, :2]
            - odometry_history[:, :2],
            axis=1
        ),
        label="Odometry error"
    )

    plt.plot(
        np.linalg.norm(
            true_history[:, :2]
            - slam_history[:, :2],
            axis=1
        ),
        label="SLAM error"
    )

    plt.xlabel("Time step")
    plt.ylabel("Position error (m)")
    plt.title("Localization Performance")
    plt.legend()
    plt.grid(True)

    # Landmark discovery
    plt.figure(figsize=(10, 5))

    plt.step(
        range(len(landmark_count_history)),
        landmark_count_history,
        where="post"
    )

    plt.xlabel("Time step")
    plt.ylabel("Discovered landmarks")
    plt.title("Map Growth")
    plt.grid(True)

    # Pose uncertainty
    plt.figure(figsize=(10, 5))

    plt.plot(pose_uncertainty_history)

    plt.xlabel("Time step")
    plt.ylabel("Position uncertainty (m)")
    plt.title("SLAM Position Uncertainty")
    plt.grid(True)

    # Joint covariance visualization
    plt.figure(figsize=(9, 8))

    plt.imshow(
        slam.P,
        cmap="coolwarm",
        interpolation="nearest"
    )

    plt.colorbar(label="Covariance")

    plt.title("Joint Robot-Landmark Covariance")

    plt.tight_layout()

    plt.show()

if __name__ == "__main__":

    main()
