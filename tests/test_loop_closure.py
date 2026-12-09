import sys

from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from scan_descriptor import (
    create_scan_descriptor,
    cosine_similarity,
    compare_descriptors
)

from keyframe import KeyframeDatabase

from loop_closure import LoopClosureDetector

from point_cloud import (
    rotation_matrix,
    transform_points
)

def sample_cloud():

    return np.vstack([
        np.column_stack([
            np.linspace(0.1, 3, 40),
            np.full(40, 0.4)
        ]),
        np.column_stack([
            np.full(35, 3),
            np.linspace(0.4, 2, 35)
        ]),
        np.column_stack([
            np.linspace(0.7, 1.5, 15),
            np.full(15, 2.3)
        ])
    ])

def test_descriptor_shape():

    descriptor = create_scan_descriptor(
        sample_cloud()
    )

    assert descriptor.shape == (10, 36)

def test_point_count():

    cloud = sample_cloud()

    descriptor = create_scan_descriptor(cloud)

    assert descriptor.sum() == len(cloud)

def test_identical_similarity():

    a = np.array([1, 2, 3])

    assert np.isclose(
        cosine_similarity(a, a),
        1
    )

def test_scaled_similarity():

    a = np.array([1, 2, 3])

    b = 5 * a

    assert np.isclose(
        cosine_similarity(a, b),
        1
    )

def test_zero_descriptor():

    assert cosine_similarity(
        np.zeros(5),
        np.ones(5)
    ) == 0

def test_circular_shift():

    a = np.array([
        [1, 3, 5, 2, 0, 0, 2, 1]
    ])

    b = np.roll(a, 2, axis=1)

    result = compare_descriptors(a, b)

    assert np.isclose(
        result["similarity"],
        1
    )

    assert result["shift"] == 6

    assert np.isclose(
        result["rotation"],
        -np.pi / 2
    )

def test_keyframe_translation():

    database = KeyframeDatabase(
        min_translation=0.5
    )

    database.add(
        0,
        (0, 0, 0),
        sample_cloud()
    )

    assert not database.should_add(
        (0.1, 0, 0)
    )

    assert database.should_add(
        (0.6, 0, 0)
    )

def test_temporal_exclusion():

    database = KeyframeDatabase()

    detector = LoopClosureDetector(
        min_pose_separation=15
    )

    database.add(
        0,
        (0, 0, 0),
        sample_cloud()
    )

    current = database.add(
        2,
        (0, 0, 0),
        sample_cloud()
    )

    assert detector.detect(
        current, database
    ) is None

def test_identical_scan_loop():

    database = KeyframeDatabase()

    detector = LoopClosureDetector()

    cloud = sample_cloud()

    database.add(
        0,
        (0, 0, 0),
        cloud
    )

    current = database.add(
        20,
        (0.5, 0.5, 0.2),
        cloud.copy()
    )

    closure = detector.detect(
        current,
        database
    )

    assert closure is not None

    assert closure["from_id"] == 0

    assert closure["to_id"] == 20

    assert np.allclose(
        closure["measurement"],
        [0, 0, 0],
        atol=1e-6
    )

def test_rotated_scan_loop():

    database = KeyframeDatabase()

    detector = LoopClosureDetector()

    cloud = sample_cloud()

    theta = np.pi / 2

    rotated = transform_points(
        cloud,
        rotation_matrix(-theta),
        [0, 0]
    )

    database.add(
        0,
        (0, 0, 0),
        cloud
    )

    current = database.add(
        20,
        (0, 0, theta),
        rotated
    )

    closure = detector.detect(
        current,
        database
    )

    assert closure is not None

    assert np.isclose(
        closure["measurement"][2],
        theta,
        atol=1e-5
    )
