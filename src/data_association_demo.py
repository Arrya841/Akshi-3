import math
import numpy as np
import matplotlib.pyplot as plt

if __package__:
    from .ekf_slam import EKFSLAM, normalize_angle
    from .data_association import DataAssociation
else:
    from ekf_slam import EKFSLAM, normalize_angle
    from data_association import DataAssociation

def move_robot(pose, distance, rotation):

    x, y, theta = pose

    theta = normalize_angle(
        theta + rotation
    )

    return np.array([
        x + distance * np.cos(theta),
        y + distance * np.sin(theta),
        theta
    ])

def generate_scan(
    pose,
    landmarks,
    rng,
    sensor_range,
    range_std,
    bearing_std
):

    measurements = []

    for landmark in landmarks:

        dx = landmark[0] - pose[0]
        dy = landmark[1] - pose[1]

        distance = np.hypot(dx, dy)

        if not 0.3 < distance <= sensor_range:
            continue

        bearing = normalize_angle(
            np.arctan2(dy, dx) - pose[2]
        )

        measured_range = (
            distance
            + rng.normal(0, range_std)
        )

        measured_bearing = normalize_angle(
            bearing
            + rng.normal(0, bearing_std)
        )

        if measured_range <= 0:
            continue

        # No landmark ID is returned.
        measurements.append((
            measured_range,
            measured_bearing
        ))

    # Prevent observation ordering from
    # revealing landmark identity.
    rng.shuffle(measurements)

    return measurements

def calculate_rmse(true, estimated):

    error = true[:, :2] - estimated[:, :2]

    return np.sqrt(
        np.mean(
            np.sum(error ** 2, axis=1)
        )
    )

def main():

    rng = np.random.default_rng(42)

    true_landmarks = np.array([
        [0, 0],
        [2, 1],
        [5, 1],
        [7, 3],
        [7, 6],
        [5, 8],
        [2, 7],
        [0, 5],
        [3, 4],
        [5, 5]
    ], dtype=float)

    distance_std = 0.03
    rotation_std = math.radians(1.5)

    range_std = 0.12
    bearing_std = math.radians(2)

    true_pose = np.array([
        1.0, 2.0, 0.0
    ])

    odometry_pose = true_pose.copy()

    slam = EKFSLAM(
        initial_pose=tuple(true_pose),
        distance_std=distance_std,
        rotation_std=rotation_std,
        range_std=range_std,
        bearing_std=bearing_std
    )

    association = DataAssociation(
        slam,
        confidence=0.99,
        method="mahalanobis"
    )

    true_history = [true_pose.copy()]

    odometry_history = [
        odometry_pose.copy()
    ]

    slam_history = [
        np.array(slam.get_pose())
    ]

    landmark_history = [0]

    association_distances = []

    for step in range(240):

        distance = 0.12

        rotation = math.radians(2.5)

        true_pose = move_robot(
            true_pose,
            distance + rng.normal(
                0, distance_std
            ),
            rotation + rng.normal(
                0, rotation_std
            )
        )

        odometry_pose = move_robot(
            odometry_pose,
            distance,
            rotation
        )

        slam.predict(
            distance,
            rotation
        )

        measurements = generate_scan(
            true_pose,
            true_landmarks,
            rng,
            sensor_range=4.0,
            range_std=range_std,
            bearing_std=bearing_std
        )

        results = association.process_scan(
            measurements
        )

        for result in results:

            if result["status"] == "initialized":

                print(
                    f"Step {step + 1}: "
                    f"New landmark "
                    f"{result['landmark_id']}"
                )

            elif result["status"] == "matched":

                association_distances.append(
                    result["distance_squared"]
                )

        true_history.append(
            true_pose.copy()
        )

        odometry_history.append(
            odometry_pose.copy()
        )

        slam_history.append(
            np.array(slam.get_pose())
        )

        landmark_history.append(
            slam.number_of_landmarks()
        )

    true_history = np.array(true_history)

    odometry_history = np.array(
        odometry_history
    )

    slam_history = np.array(slam_history)

    estimated_landmarks = slam.get_landmarks()

    print("\n" + "=" * 50)
    print("AKSHI-3 DATA ASSOCIATION RESULTS")
    print("=" * 50)

    for key, value in (
        association.get_statistics().items()
    ):

        print(f"{key}: {value}")

    print(
        "True landmark count:",
        len(true_landmarks)
    )

    print(
        "Estimated landmark count:",
        slam.number_of_landmarks()
    )

    print(
        "Odometry RMSE:",
        calculate_rmse(
            true_history,
            odometry_history
        )
    )

    print(
        "SLAM RMSE:",
        calculate_rmse(
            true_history,
            slam_history
        )
    )

    # Trajectory and landmark map
    plt.figure(figsize=(10, 10))

    plt.plot(
        true_history[:, 0],
        true_history[:, 1],
        color="black",
        label="Ground Truth"
    )

    plt.plot(
        odometry_history[:, 0],
        odometry_history[:, 1],
        color="red",
        linestyle="--",
        label="Odometry"
    )

    plt.plot(
        slam_history[:, 0],
        slam_history[:, 1],
        color="blue",
        label="EKF-SLAM"
    )

    plt.scatter(
        true_landmarks[:, 0],
        true_landmarks[:, 1],
        marker="*",
        color="black",
        s=100,
        label="True Landmarks"
    )

    for landmark_id, position in (
        estimated_landmarks.items()
    ):

        plt.scatter(
            *position,
            color="orange",
            marker="D"
        )

        plt.text(
            position[0] + 0.1,
            position[1] + 0.1,
            str(landmark_id)
        )

    plt.scatter(
        [],
        [],
        color="orange",
        marker="D",
        label="Estimated Landmarks"
    )

    plt.axis("equal")
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title("SLAM with Unknown Landmark IDs")
    plt.legend()
    plt.grid(True)

    # Landmark count
    plt.figure(figsize=(10, 5))

    plt.plot(
        landmark_history,
        label="Estimated count"
    )

    plt.axhline(
        len(true_landmarks),
        color="red",
        linestyle="--",
        label="True count"
    )

    plt.xlabel("Time step")
    plt.ylabel("Landmark count")
    plt.title("Landmark Discovery")
    plt.legend()
    plt.grid(True)

    # Association quality
    plt.figure(figsize=(10, 5))

    plt.hist(
        association_distances,
        bins=30,
        edgecolor="black"
    )

    plt.axvline(
        -2 * np.log(0.01),
        color="red",
        linestyle="--",
        label="99% gate"
    )

    plt.xlabel("Squared Mahalanobis Distance")
    plt.ylabel("Accepted Observations")
    plt.title("Association Innovation Distribution")
    plt.legend()
    plt.grid(True)

    plt.show()

if __name__ == "__main__":
    main()
