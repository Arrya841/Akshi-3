import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from icp import (
    nearest_neighbor,
    best_fit_transform,
    icp
)

from point_cloud import (
    rotation_matrix,
    transform_points,
    homogeneous_transform,
    invert_transform,
    scan_to_point_cloud
)

from lidar_odometry import LiDAROdometry

def sample_cloud():

    return np.array([
        [0.0, 0.0],
        [1.0, 0.0],
        [2.0, 0.5],
        [1.5, 2.0],
        [0.2, 1.4],
        [-0.5, 0.8]
    ])

def test_rotation_matrix():

    R = rotation_matrix(np.pi / 2)

    result = R @ np.array([1, 0])

    assert np.allclose(result, [0, 1])

def test_nearest_neighbor():

    source = np.array([
        [0.1, 0.1],
        [2.1, 2.1]
    ])

    target = np.array([
        [0, 0],
        [2, 2],
        [5, 5]
    ])

    distances, indices = nearest_neighbor(
        source,
        target
    )

    assert np.array_equal(indices, [0, 1])

def test_best_fit_translation():

    source = sample_cloud()

    translation = np.array([2, 3])

    target = source + translation

    R, t = best_fit_transform(
        source,
        target
    )

    assert np.allclose(R, np.eye(2))

    assert np.allclose(t, translation)

def test_best_fit_rotation():

    source = sample_cloud()

    true_R = rotation_matrix(0.3)

    target = transform_points(
        source,
        true_R,
        [0, 0]
    )

    R, t = best_fit_transform(
        source,
        target
    )

    assert np.allclose(R, true_R)

    assert np.allclose(t, [0, 0])

def test_no_reflection():

    source = sample_cloud()

    target = source.copy()

    target[:, 0] *= -1

    R, t = best_fit_transform(
        source,
        target
    )

    assert np.isclose(
        np.linalg.det(R),
        1.0
    )

def test_icp_identical_clouds():

    source = sample_cloud()

    result = icp(source, source)

    assert result["converged"]

    assert result["rmse"] < 1e-8

    assert np.allclose(
        result["transformation"],
        np.eye(3),
        atol=1e-8
    )

def test_icp_small_transformation():

    source = sample_cloud()

    R = rotation_matrix(0.05)

    t = np.array([0.05, -0.03])

    target = transform_points(
        source, R, t
    )

    # Remove any reliance on matching row order.
    target = target[::-1].copy()

    result = icp(source, target)

    expected = homogeneous_transform(R, t)

    assert np.allclose(
        result["transformation"],
        expected,
        atol=1e-6
    )

def test_transform_inverse():

    T = homogeneous_transform(
        rotation_matrix(0.4),
        [2, 3]
    )

    assert np.allclose(
        T @ invert_transform(T),
        np.eye(3)
    )

def test_scan_to_point_cloud():

    readings = [
        (0, 2, True),
        (90, 3, True),
        (180, 5, False)
    ]

    cloud = scan_to_point_cloud(readings)

    assert cloud.shape == (2, 2)

    assert np.allclose(
        cloud,
        [[2, 0], [0, 3]]
    )

def test_lidar_odometry():

    first_cloud = sample_cloud()

    # Robot moves forward by 0.1 metres.
    # Fixed landmarks appear 0.1 metres closer.
    second_cloud = (
        first_cloud - np.array([0.1, 0])
    )

    odometry = LiDAROdometry()

    odometry.update(first_cloud)

    result = odometry.update(second_cloud)

    assert result["status"] == "updated"

    assert np.allclose(
        odometry.get_pose(),
        [0.1, 0, 0],
        atol=1e-6
    )
