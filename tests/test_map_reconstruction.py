import sys

from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from scan_archive import ScanArchive
from map_reconstruction import MapReconstructor
from map_evaluation import evaluate_map

def test_scan_storage():

    archive = ScanArchive()

    archive.add_scan(
        0,
        [(0, 2, True)],
        world_relative=False
    )

    assert len(archive) == 1

    assert archive.get_scan(0).pose_id == 0

def test_local_angle_conversion():

    archive = ScanArchive()

    archive.add_scan(
        0,
        [(90, 3, True)],
        heading_deg=30
    )

    angle = archive.get_scan(0).readings[0][0]

    assert np.isclose(angle, 60)

def test_no_hit_ray_preserved():

    archive = ScanArchive()

    archive.add_scan(
        0,
        [(0, 5, False)]
    )

    reading = archive.get_scan(0).readings[0]

    assert reading[2] is False

def test_empty_reconstruction():

    archive = ScanArchive()

    reconstructor = MapReconstructor()

    result = reconstructor.reconstruct(
        archive,
        np.array([[1, 1, 0]])
    )

    probabilities = (
        result["grid"].get_probability_map()
    )

    assert np.allclose(
        probabilities,
        0.5
    )

def test_occupied_endpoint():

    archive = ScanArchive()

    archive.add_scan(
        0,
        [(0, 2, True)],
        world_relative=False
    )

    reconstructor = MapReconstructor(
        resolution=0.25
    )

    result = reconstructor.reconstruct(
        archive,
        np.array([[1.125, 1.125, 0]])
    )

    grid = result["grid"]

    gx, gy = grid.world_to_grid(
        3.125, 1.125
    )

    probability = (
        grid.get_probability_map()[gy, gx]
    )

    assert probability > 0.65

def test_pose_translation_changes_map():

    archive = ScanArchive()

    archive.add_scan(
        0,
        [(0, 2, True)],
        world_relative=False
    )

    reconstructor = MapReconstructor()

    before = reconstructor.reconstruct(
        archive,
        np.array([[1.125, 1.125, 0]])
    )["grid"]

    after = reconstructor.reconstruct(
        archive,
        np.array([[2.125, 1.125, 0]])
    )["grid"]

    assert not np.allclose(
        before.get_probability_map(),
        after.get_probability_map()
    )

def test_rotated_pose():

    archive = ScanArchive()

    archive.add_scan(
        0,
        [(0, 2, True)],
        world_relative=False
    )

    reconstructor = MapReconstructor()

    result = reconstructor.reconstruct(
        archive,
        np.array([
            [1.125, 1.125, np.pi / 2]
        ])
    )

    grid = result["grid"]

    gx, gy = grid.world_to_grid(
        1.125, 3.125
    )

    assert (
        grid.get_probability_map()[gy, gx]
        > 0.65
    )

def test_repeatable_reconstruction():

    archive = ScanArchive()

    archive.add_scan(
        0,
        [
            (0, 2, True),
            (90, 3, False)
        ],
        world_relative=False
    )

    poses = np.array([
        [1.125, 1.125, 0]
    ])

    reconstructor = MapReconstructor()

    first = reconstructor.reconstruct(
        archive, poses
    )["grid"]

    second = reconstructor.reconstruct(
        archive, poses
    )["grid"]

    assert np.allclose(
        first.get_probability_map(),
        second.get_probability_map()
    )

def test_perfect_map_evaluation():

    truth = np.array([
        [0, 1],
        [1, 0]
    ])

    metrics = evaluate_map(
        truth.astype(float),
        truth
    )

    assert metrics["occupied_iou"] == 1

    assert metrics["brier_score"] == 0

def test_unknown_map_brier_score():

    truth = np.array([
        [0, 1],
        [1, 0]
    ])

    probabilities = np.full(
        (2, 2), 0.5
    )

    metrics = evaluate_map(
        probabilities,
        truth
    )

    assert np.isclose(
        metrics["brier_score"],
        0.25
    )

    assert metrics["coverage"] == 0

def test_backend_rebuild_uses_corrected_pose():
    from src.loop_closure_backend import LoopClosureBackend

    backend = LoopClosureBackend(initial_pose=(1.125, 1.125, 0))
    pose_id = backend.graph.add_pose((2.125, 1.125, 0))
    backend.archive_scan(pose_id, [(0, 2, True)])

    original = backend.get_occupancy_grid()
    old_x, old_y = original.world_to_grid(4.125, 1.125)
    assert original.get_probability_map()[old_y, old_x] > 0.65

    backend.graph.poses[pose_id] = np.array([2.125, 2.125, 0])
    result = backend.rebuild_occupancy_map()
    rebuilt = backend.get_occupancy_grid()
    new_x, new_y = rebuilt.world_to_grid(4.125, 2.125)
    assert result["processed_scans"] == 1
    assert rebuilt.get_probability_map()[new_y, new_x] > 0.65
    assert np.isclose(rebuilt.get_probability_map()[old_y, old_x], 0.5)
