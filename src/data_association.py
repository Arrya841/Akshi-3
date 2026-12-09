import math
import numpy as np

if __package__:
    from .ekf_slam import normalize_angle
else:
    from ekf_slam import normalize_angle

def chi_square_threshold(confidence=0.95):

    if not 0 < confidence < 1:
        raise ValueError(
            "Confidence must be between 0 and 1"
        )

    # Chi-square quantile for 2 degrees of freedom
    return -2 * math.log(1 - confidence)

def mahalanobis_distance_squared(
    innovation,
    covariance
):

    innovation = np.asarray(
        innovation,
        dtype=np.float64
    ).reshape(-1, 1)

    covariance = np.asarray(
        covariance,
        dtype=np.float64
    )

    solved = np.linalg.solve(
        covariance,
        innovation
    )

    distance = (
        innovation.T @ solved
    ).item()

    return float(max(distance, 0.0))

def calculate_association(
    slam,
    measurement,
    landmark_id
):

    z = np.asarray(
        measurement,
        dtype=np.float64
    ).reshape(2, 1)

    # Predicted observation and Jacobian
    predicted, H = slam.observation_model(
        landmark_id
    )

    # Measurement residual
    innovation = z - predicted

    innovation[1, 0] = normalize_angle(
        innovation[1, 0]
    )

    # Innovation covariance
    S = H @ slam.P @ H.T + slam.R

    # Squared Mahalanobis distance
    distance_squared = (
        mahalanobis_distance_squared(
            innovation,
            S
        )
    )

    # Log determinant of covariance
    sign, log_determinant = (
        np.linalg.slogdet(S)
    )

    if sign <= 0:
        raise ValueError(
            "Innovation covariance is invalid"
        )

    # Negative log likelihood, excluding
    # constants shared by all candidates
    likelihood_cost = 0.5 * (
        distance_squared
        + log_determinant
    )

    return {
        "landmark_id": landmark_id,
        "innovation": innovation,
        "covariance": S,
        "distance_squared": distance_squared,
        "likelihood_cost": float(
            likelihood_cost
        )
    }

def associate_measurement(
    slam,
    measurement,
    confidence=0.95,
    method="mahalanobis",
    excluded_ids=None
):

    if method not in (
        "mahalanobis",
        "likelihood"
    ):
        raise ValueError(
            "Unknown association method"
        )

    if excluded_ids is None:
        excluded_ids = set()

    threshold = chi_square_threshold(
        confidence
    )

    accepted = []

    for landmark_id in slam.landmark_indices:

        if landmark_id in excluded_ids:
            continue

        # Avoid singular observation geometry
        landmark = np.asarray(
            slam.get_landmark(landmark_id)
        )

        robot_position = np.asarray(
            slam.get_pose()[:2]
        )

        if np.linalg.norm(
            landmark - robot_position
        ) < 1e-6:
            continue

        candidate = calculate_association(
            slam,
            measurement,
            landmark_id
        )

        # Statistical innovation gate
        if (
            candidate["distance_squared"]
            <= threshold
        ):
            accepted.append(candidate)

    if not accepted:
        return None

    if method == "mahalanobis":

        return min(
            accepted,
            key=lambda item:
                item["distance_squared"]
        )

    return min(
        accepted,
        key=lambda item:
            item["likelihood_cost"]
    )

class DataAssociation:

    def __init__(
        self,
        slam,
        confidence=0.95,
        method="mahalanobis"
    ):

        self.slam = slam
        self.confidence = confidence
        self.method = method

        self.next_landmark_id = 0

        self.total_observations = 0
        self.total_matches = 0
        self.total_new_landmarks = 0
        self.total_rejected = 0

    def allocate_landmark_id(self):

        while (
            self.next_landmark_id
            in self.slam.landmark_indices
        ):
            self.next_landmark_id += 1

        landmark_id = self.next_landmark_id

        self.next_landmark_id += 1

        return landmark_id

    def process_measurement(
        self,
        measurement,
        excluded_ids=None
    ):

        self.total_observations += 1

        z = np.asarray(
            measurement,
            dtype=np.float64
        ).reshape(2)

        if (
            not np.all(np.isfinite(z))
            or z[0] <= 0
        ):

            self.total_rejected += 1

            return {
                "status": "rejected",
                "landmark_id": None
            }

        association = associate_measurement(
            self.slam,
            z,
            confidence=self.confidence,
            method=self.method,
            excluded_ids=excluded_ids
        )

        # No compatible existing landmark
        if association is None:

            landmark_id = (
                self.allocate_landmark_id()
            )

            self.slam.update(
                landmark_id,
                z
            )

            self.total_new_landmarks += 1

            return {
                "status": "initialized",
                "landmark_id": landmark_id,
                "distance_squared": None
            }

        # Compatible existing landmark
        landmark_id = association["landmark_id"]

        self.slam.update(
            landmark_id,
            z
        )

        self.total_matches += 1

        return {
            "status": "matched",
            "landmark_id": landmark_id,
            "distance_squared":
                association["distance_squared"]
        }

    def process_scan(self, measurements):

        results = []

        used_ids = set()

        for measurement in measurements:

            result = self.process_measurement(
                measurement,
                excluded_ids=used_ids
            )

            landmark_id = result["landmark_id"]

            if landmark_id is not None:
                used_ids.add(landmark_id)

            results.append(result)

        return results

    def get_statistics(self):

        return {
            "observations":
                self.total_observations,
            "matches":
                self.total_matches,
            "new_landmarks":
                self.total_new_landmarks,
            "rejected":
                self.total_rejected
        }
