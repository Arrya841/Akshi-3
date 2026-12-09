import sys

from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from pose_graph import (
    PoseGraph,
    relative_pose,
    compose_pose,
    normalize_angle
)

def test_relative_translation():

    result = relative_pose(
        (0, 0, 0),
        (2, 3, 0)
    )

    assert np.allclose(
        result,
        [2, 3, 0]
    )

def test_rotated_coordinate_frame():

    result = relative_pose(
        (0, 0, np.pi / 2),
        (0, 2, np.pi / 2)
    )

    assert np.allclose(
        result,
        [2, 0, 0]
    )

def test_pose_composition():

    pose_i = np.array([
        2, 3, 0.4
    ])

    pose_j = np.array([
        5, 4, 0.7
    ])

    measurement = relative_pose(
        pose_i, pose_j
    )

    reconstructed = compose_pose(
        pose_i, measurement
    )

    assert np.allclose(
        reconstructed,
        pose_j
    )

def test_zero_constraint_error():

    graph = PoseGraph()

    graph.add_pose((0, 0, 0))

    graph.add_pose((1, 2, 0.1))

    graph.add_constraint(
        0, 1, (1, 2, 0.1)
    )

    assert np.isclose(
        graph.total_error(),
        0
    )

def test_jacobians():

    graph = PoseGraph()

    graph.add_pose((1, 2, 0.3))

    graph.add_pose((4, 5, 0.8))

    graph.add_constraint(
        0, 1, (2, 3, 0.4)
    )

    edge = graph.constraints[0]

    _, A, B = (
        graph.error_and_jacobians(edge)
    )

    epsilon = 1e-6

    for index, analytical in [
        (0, A),
        (1, B)
    ]:

        numerical = np.zeros((3, 3))

        original = graph.poses[index].copy()

        for k in range(3):

            graph.poses[index] = original.copy()
            graph.poses[index][k] += epsilon

            plus, _, _ = (
                graph.error_and_jacobians(edge)
            )

            graph.poses[index] = original.copy()
            graph.poses[index][k] -= epsilon

            minus, _, _ = (
                graph.error_and_jacobians(edge)
            )

            difference = plus - minus

            difference[2] = normalize_angle(
                difference[2]
            )

            numerical[:, k] = (
                difference / (2 * epsilon)
            )

        graph.poses[index] = original

        assert np.allclose(
            analytical,
            numerical,
            atol=1e-6
        )

def make_simple_graph():

    graph = PoseGraph()

    graph.add_pose((0, 0, 0))

    graph.add_pose((1.1, 0, 0))

    graph.add_pose((2.3, 0, 0))

    graph.add_constraint(
        0, 1, (1.1, 0, 0)
    )

    graph.add_constraint(
        1, 2, (1.2, 0, 0)
    )

    graph.add_constraint(
        0, 2, (2.0, 0, 0),
        kind="loop_closure"
    )

    return graph

def test_optimization_reduces_error():

    graph = make_simple_graph()

    before = graph.total_error()

    graph.optimize(verbose=False)

    after = graph.total_error()

    assert after < before

def test_first_pose_fixed():

    graph = make_simple_graph()

    first_pose = graph.poses[0].copy()

    graph.optimize(verbose=False)

    assert np.allclose(
        graph.poses[0],
        first_pose
    )

def test_known_analytical_solution():

    graph = make_simple_graph()

    graph.optimize(verbose=False)

    assert np.isclose(
        graph.poses[1][0],
        1.0,
        atol=1e-5
    )

    assert np.isclose(
        graph.poses[2][0],
        2.1,
        atol=1e-5
    )

def test_hessian_symmetry():

    graph = make_simple_graph()

    H, b = graph.build_linear_system()

    assert H.shape == (9, 9)

    assert b.shape == (9,)

    assert np.allclose(
        H,
        H.T
    )

def test_hessian_positive_semidefinite():

    graph = make_simple_graph()

    H, _ = graph.build_linear_system()

    eigenvalues = np.linalg.eigvalsh(H)

    assert np.all(
        eigenvalues >= -1e-10
    )
