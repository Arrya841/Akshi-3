import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from frontier import (
    detect_frontiers,
    cluster_frontiers,
    cluster_centroid,
    representative_cell
)

def test_frontier_detection():

    p = np.array([
        [0.5, 0.5, 0.5],
        [0.5, 0.1, 0.5],
        [0.5, 0.5, 0.5]
    ])

    frontiers = detect_frontiers(p)

    assert frontiers[1, 1]
    assert np.sum(frontiers) == 1

def test_unknown_map():

    p = np.full((10, 10), 0.5)

    assert not np.any(
        detect_frontiers(p)
    )

def test_free_map():

    p = np.full((10, 10), 0.1)

    assert not np.any(
        detect_frontiers(p)
    )

def test_occupied_not_frontier():

    p = np.full((3, 3), 0.5)

    p[1, 1] = 0.9

    assert not detect_frontiers(p)[1, 1]

def test_connected_clusters():

    mask = np.array([
        [True, True, False, False],
        [False, True, False, True],
        [False, False, False, True]
    ])

    clusters = cluster_frontiers(mask)

    assert len(clusters) == 2

    assert sorted(map(len, clusters)) == [2, 3]

def test_centroid():

    cluster = [(2, 2), (4, 4)]

    centroid = cluster_centroid(cluster)

    assert np.allclose(
        centroid, [3, 3]
    )

def test_representative_cell():

    cluster = [
        (2, 2),
        (3, 2),
        (4, 2),
        (4, 3),
        (4, 4)
    ]

    # Both cells are equally close to the centroid (3.4, 2.6).
    assert representative_cell(cluster) in {(3, 2), (4, 3)}
