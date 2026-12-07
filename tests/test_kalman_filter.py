import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from kalman_filter import KalmanFilter

def test_initial_position():

    kf = KalmanFilter(
        initial_position=(2, 3)
    )

    assert np.allclose(
        kf.get_position(), (2, 3)
    )

def test_prediction():

    kf = KalmanFilter(
        initial_position=(2, 3)
    )

    kf.predict((1, 0.5))

    assert np.allclose(
        kf.get_position(), (3, 3.5)
    )

def test_prediction_increases_uncertainty():

    kf = KalmanFilter()

    before = np.trace(kf.P)

    kf.predict((1, 1))

    after = np.trace(kf.P)

    assert after > before

def test_measurement_reduces_uncertainty():

    kf = KalmanFilter()

    kf.predict((1, 1))

    before = np.trace(kf.P)

    kf.update((1.1, 0.9))

    after = np.trace(kf.P)

    assert after < before

def test_kalman_gain():

    kf = KalmanFilter(
        initial_variance=4.0,
        process_variance=0.0,
        measurement_variance=1.0
    )

    kf.update((0, 0))

    assert np.allclose(
        kf.K, np.eye(2) * 0.8
    )

def test_corrected_position():

    kf = KalmanFilter(
        initial_position=(10, 10),
        initial_variance=4.0,
        process_variance=0.0,
        measurement_variance=1.0
    )

    kf.update((12, 12))

    assert np.allclose(
        kf.get_position(),
        (11.6, 11.6)
    )

def test_covariance_symmetry():

    kf = KalmanFilter()

    for _ in range(100):

        kf.predict((0.1, 0.2))

        kf.update((0.5, 0.5))

    assert np.allclose(
        kf.P, kf.P.T
    )

def test_covariance_positive_semidefinite():

    kf = KalmanFilter()

    for _ in range(100):

        kf.predict((0.1, 0.2))

        kf.update((0.5, 0.5))

    eigenvalues = np.linalg.eigvalsh(
        kf.P
    )

    assert np.all(
        eigenvalues >= -1e-10
    )
