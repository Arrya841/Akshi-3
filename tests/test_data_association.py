import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from ekf_slam import EKFSLAM

from data_association import (
    chi_square_threshold,
    mahalanobis_distance_squared,
    associate_measurement,
    DataAssociation
)

def test_chi_square_threshold():

    threshold = chi_square_threshold(0.95)

    assert np.isclose(
        threshold,
        5.991464547
    )

def test_mahalanobis_distance():

    innovation = np.array([0.3, 0.1])

    covariance = np.diag([
        0.09, 0.01
    ])

    result = mahalanobis_distance_squared(
        innovation,
        covariance
    )

    assert np.isclose(result, 2.0)

def test_zero_innovation():

    result = mahalanobis_distance_squared(
        np.zeros(2),
        np.eye(2)
    )

    assert np.isclose(result, 0)

def test_empty_map():

    slam = EKFSLAM()

    result = associate_measurement(
        slam,
        (3.0, 0.2)
    )

    assert result is None

def test_correct_landmark_match():

    slam = EKFSLAM()

    slam.update(1, (3.0, 0.2))

    slam.update(2, (5.0, 1.5))

    result = associate_measurement(
        slam,
        (3.02, 0.21)
    )

    assert result is not None

    assert result["landmark_id"] == 1

def test_reject_distant_observation():

    slam = EKFSLAM()

    slam.update(1, (3.0, 0.2))

    result = associate_measurement(
        slam,
        (20.0, 2.5)
    )

    assert result is None

def test_new_landmark():

    slam = EKFSLAM()

    association = DataAssociation(slam)

    result = association.process_measurement(
        (3.0, 0.2)
    )

    assert result["status"] == "initialized"

    assert slam.number_of_landmarks() == 1

def test_existing_landmark():

    slam = EKFSLAM()

    association = DataAssociation(slam)

    association.process_measurement(
        (3.0, 0.2)
    )

    result = association.process_measurement(
        (3.02, 0.21)
    )

    assert result["status"] == "matched"

    assert slam.number_of_landmarks() == 1

def test_invalid_measurement():

    slam = EKFSLAM()

    association = DataAssociation(slam)

    result = association.process_measurement(
        (-1.0, 0.2)
    )

    assert result["status"] == "rejected"

    assert slam.number_of_landmarks() == 0

def test_angle_wraparound():

    slam = EKFSLAM()

    slam.update(
        1,
        (3.0, np.radians(179))
    )

    result = associate_measurement(
        slam,
        (3.0, np.radians(-179))
    )

    assert result is not None

    assert result["landmark_id"] == 1

def test_likelihood_association():

    slam = EKFSLAM()

    slam.update(1, (3, 0.2))

    slam.update(2, (5, 1.5))

    result = associate_measurement(
        slam,
        (3.01, 0.21),
        method="likelihood"
    )

    assert result["landmark_id"] == 1
