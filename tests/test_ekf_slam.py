import sys
import math

from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from ekf_slam import EKFSLAM, normalize_angle

def test_initial_state():

    slam = EKFSLAM()

    assert slam.x.shape == (3, 1)

    assert slam.P.shape == (3, 3)

    assert slam.number_of_landmarks() == 0

def test_landmark_initialization():

    slam = EKFSLAM(
        initial_pose=(2, 3, np.pi / 6)
    )

    slam.update(
        1,
        (4, np.pi / 6)
    )

    assert np.allclose(
        slam.get_landmark(1),
        (4, 3 + 2 * np.sqrt(3))
    )

def test_state_augmentation():

    slam = EKFSLAM()

    slam.update(1, (3, 0.2))

    assert slam.x.shape == (5, 1)

    assert slam.P.shape == (5, 5)

    slam.update(2, (4, -0.3))

    assert slam.x.shape == (7, 1)

    assert slam.P.shape == (7, 7)

def test_existing_landmark_not_duplicated():

    slam = EKFSLAM()

    slam.update(1, (3, 0.2))

    slam.update(1, (3.1, 0.22))

    assert slam.number_of_landmarks() == 1

    assert slam.P.shape == (5, 5)

def test_cross_covariance():

    slam = EKFSLAM(
        position_std=0.5,
        heading_std=0.1
    )

    slam.update(1, (3, 0.2))

    cross = slam.P[:3, 3:5]

    assert not np.allclose(cross, 0)

def test_landmark_stationary_during_prediction():

    slam = EKFSLAM()

    slam.update(1, (3, 0.2))

    before = slam.get_landmark(1)

    slam.predict(1, 0.3)

    after = slam.get_landmark(1)

    assert np.allclose(before, after)

def test_reobservation_reduces_uncertainty():

    slam = EKFSLAM()

    slam.update(1, (3, 0.2))

    slam.predict(0.5, 0.1)

    before = np.trace(slam.P)

    predicted, H = slam.observation_model(1)

    slam.update(1, predicted.flatten())

    after = np.trace(slam.P)

    assert after < before

def test_observation_jacobian():

    slam = EKFSLAM()

    slam.update(1, (3, 0.4))

    slam.predict(0.5, 0.1)

    _, analytical = slam.observation_model(1)

    numerical = np.zeros_like(analytical)

    epsilon = 1e-6

    original = slam.x.copy()

    for i in range(len(original)):

        slam.x = original.copy()

        slam.x[i, 0] += epsilon

        plus, _ = slam.observation_model(1)

        slam.x = original.copy()

        slam.x[i, 0] -= epsilon

        minus, _ = slam.observation_model(1)

        difference = plus - minus

        difference[1, 0] = normalize_angle(
            difference[1, 0]
        )

        numerical[:, i] = (
            difference.flatten()
            / (2 * epsilon)
        )

    slam.x = original

    assert np.allclose(
        analytical,
        numerical,
        atol=1e-6
    )

def test_covariance_positive_semidefinite():

    slam = EKFSLAM()

    slam.update(1, (3, 0.2))

    slam.update(2, (4, 1.0))

    for _ in range(50):

        slam.predict(0.05, 0.02)

        for landmark_id in [1, 2]:

            z, _ = slam.observation_model(
                landmark_id
            )

            slam.update(
                landmark_id,
                z.flatten()
            )

    assert np.allclose(
        slam.P,
        slam.P.T
    )

    eigenvalues = np.linalg.eigvalsh(
        slam.P
    )

    assert np.all(
        eigenvalues >= -1e-10
    )
