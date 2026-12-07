import sys
import math

from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from extended_kalman_filter import (
    ExtendedKalmanFilter,
    normalize_angle
)

def test_angle_normalization():

    angle = normalize_angle(
        math.radians(370)
    )

    assert np.isclose(
        angle,
        math.radians(10)
    )

def test_angle_innovation():

    difference = normalize_angle(
        math.radians(-179)
        - math.radians(179)
    )

    assert np.isclose(
        difference,
        math.radians(2)
    )

def test_straight_motion():

    ekf = ExtendedKalmanFilter(
        initial_pose=(0, 0, 0)
    )

    ekf.predict(2, 0)

    assert np.allclose(
        ekf.get_pose(),
        (2, 0, 0)
    )

def test_rotation_and_motion():

    ekf = ExtendedKalmanFilter(
        initial_pose=(0, 0, 0)
    )

    ekf.predict(
        2,
        np.pi / 2
    )

    assert np.allclose(
        ekf.get_pose(),
        (0, 2, np.pi / 2)
    )

def test_observation_model():

    ekf = ExtendedKalmanFilter(
        initial_pose=(
            2, 1, math.radians(30)
        )
    )

    z = ekf.observation_model(
        ekf.x,
        (5, 5)
    )

    expected = np.array([
        [5],
        [np.arctan2(4, 3) - np.pi / 6]
    ])

    assert np.allclose(z, expected)

def test_motion_jacobian():

    ekf = ExtendedKalmanFilter(
        initial_pose=(2, 1, 0.4)
    )

    control = (1.0, 0.2)

    analytical = ekf.motion_jacobian(
        ekf.x, control
    )

    numerical = np.zeros((3, 3))

    epsilon = 1e-6

    for i in range(3):

        plus = ekf.x.copy()
        minus = ekf.x.copy()

        plus[i, 0] += epsilon
        minus[i, 0] -= epsilon

        difference = (
            ekf.motion_model(plus, control)
            - ekf.motion_model(minus, control)
        )

        numerical[:, i] = (
            difference.flatten()
            / (2 * epsilon)
        )

    assert np.allclose(
        analytical,
        numerical,
        atol=1e-6
    )

def test_control_jacobian():

    ekf = ExtendedKalmanFilter(
        initial_pose=(2, 1, 0.4)
    )

    control = np.array([1.0, 0.2])

    analytical = ekf.control_jacobian(
        ekf.x, control
    )

    numerical = np.zeros((3, 2))

    epsilon = 1e-6

    for i in range(2):

        plus = control.copy()
        minus = control.copy()

        plus[i] += epsilon
        minus[i] -= epsilon

        difference = (
            ekf.motion_model(ekf.x, plus)
            - ekf.motion_model(ekf.x, minus)
        )

        numerical[:, i] = (
            difference.flatten()
            / (2 * epsilon)
        )

    assert np.allclose(
        analytical,
        numerical,
        atol=1e-6
    )

def test_observation_jacobian():

    ekf = ExtendedKalmanFilter(
        initial_pose=(2, 1, 0.4)
    )

    landmark = (5, 5)

    analytical = ekf.observation_jacobian(
        ekf.x, landmark
    )

    numerical = np.zeros((2, 3))

    epsilon = 1e-6

    for i in range(3):

        plus = ekf.x.copy()
        minus = ekf.x.copy()

        plus[i, 0] += epsilon
        minus[i, 0] -= epsilon

        difference = (
            ekf.observation_model(plus, landmark)
            - ekf.observation_model(minus, landmark)
        )

        numerical[:, i] = (
            difference.flatten()
            / (2 * epsilon)
        )

    assert np.allclose(
        analytical,
        numerical,
        atol=1e-6
    )

def test_zero_innovation():

    ekf = ExtendedKalmanFilter(
        initial_pose=(2, 1, 0.4)
    )

    landmark = (5, 5)

    before = ekf.x.copy()

    measurement = ekf.observation_model(
        ekf.x, landmark
    )

    ekf.update(measurement, landmark)

    assert np.allclose(ekf.x, before)

def test_covariance_reduction():

    ekf = ExtendedKalmanFilter(
        initial_pose=(2, 1, 0.4)
    )

    before = np.trace(ekf.P)

    measurement = ekf.observation_model(
        ekf.x, (5, 5)
    )

    ekf.update(measurement, (5, 5))

    assert np.trace(ekf.P) < before

def test_covariance_positive_semidefinite():

    ekf = ExtendedKalmanFilter()

    for _ in range(50):

        ekf.predict(
            0.1,
            math.radians(2)
        )

        landmark = (5, 5)

        measurement = ekf.observation_model(
            ekf.x, landmark
        )

        ekf.update(
            measurement,
            landmark
        )

    eigenvalues = np.linalg.eigvalsh(
        ekf.P
    )

    assert np.all(eigenvalues >= -1e-10)

    assert np.allclose(
        ekf.P, ekf.P.T
    )
