import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from robust_loss import (
    squared_loss,
    huber_loss,
    cauchy_loss,
    robust_cost,
    robust_weight,
    influence
)

from robust_pose_graph import RobustPoseGraph

def test_squared_loss():

    assert np.isclose(
        squared_loss(4),
        8
    )

def test_huber_small_residual():

    assert np.isclose(
        huber_loss(0.5, 1),
        0.125
    )

def test_huber_large_residual():

    assert np.isclose(
        huber_loss(10, 1),
        9.5
    )

def test_cauchy_loss():

    assert np.isclose(
        cauchy_loss(10, 1),
        0.5 * np.log(101)
    )

def test_zero_residual_weight():

    for kernel in ["none", "huber", "cauchy"]:

        assert np.isclose(
            robust_weight(0, kernel),
            1
        )

def test_huber_weight():

    assert np.isclose(
        robust_weight(10, "huber", 1),
        0.1
    )

def test_cauchy_weight():

    assert np.isclose(
        robust_weight(10, "cauchy", 1),
        1 / 101
    )

def test_influence_numerical_derivative():

    epsilon = 1e-6

    for kernel in ["none", "huber", "cauchy"]:

        for r in [-3, -0.5, 0, 0.5, 3]:

            numerical = (
                robust_cost(
                    r + epsilon, kernel
                )
                - robust_cost(
                    r - epsilon, kernel
                )
            ) / (2 * epsilon)

            analytical = influence(r, kernel)

            assert np.isclose(
                analytical,
                numerical,
                atol=1e-6
            )

def make_graph(kernel):

    graph = RobustPoseGraph(
        kernel=kernel,
        delta=1.0
    )

    graph.add_pose((0, 0, 0))
    graph.add_pose((1, 0, 0))
    graph.add_pose((2, 0, 0))

    information = np.eye(3) * 10

    graph.add_constraint(
        0, 1, (1, 0, 0),
        information=information
    )

    graph.add_constraint(
        1, 2, (1, 0, 0),
        information=information
    )

    # Deliberate outlier
    graph.add_constraint(
        0, 2, (10, 0, 0),
        information=information,
        kind="loop_closure"
    )

    return graph

def test_outlier_downweighted():

    graph = make_graph("cauchy")

    outlier = graph.constraints[-1]

    assert graph.get_edge_weight(
        outlier
    ) < 0.01

def test_odometry_not_downweighted():

    graph = make_graph("cauchy")

    for edge in graph.constraints[:2]:

        assert graph.get_edge_weight(
            edge
        ) == 1

def test_robust_optimization_reduces_cost():

    graph = make_graph("cauchy")

    before = graph.total_error()

    graph.optimize(verbose=False)

    assert graph.total_error() < before

def test_robust_solution_resists_outlier():

    ordinary = make_graph("none")

    robust = make_graph("cauchy")

    ordinary.optimize(verbose=False)

    robust.optimize(verbose=False)

    ordinary_error = abs(
        ordinary.get_poses()[-1, 0] - 2
    )

    robust_error = abs(
        robust.get_poses()[-1, 0] - 2
    )

    assert robust_error < ordinary_error

def test_hessian_symmetry():

    graph = make_graph("cauchy")

    H, b = graph.build_linear_system()

    assert np.allclose(
        H,
        H.T
    )

    assert np.all(
        np.linalg.eigvalsh(H) >= -1e-10
    )
