import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from beam_information import (
    visibility_probabilities,
    first_hit_probabilities,
    beam_information_gain
)

def test_visibility():

    p = [0.1, 0.4, 0.8, 0.5]

    assert np.allclose(
        visibility_probabilities(p),
        [1.0, 0.9, 0.54, 0.108]
    )

def test_first_hit():

    hits, no_hit = first_hit_probabilities(
        [0.1, 0.4, 0.8, 0.5]
    )

    assert np.allclose(
        hits,
        [0.1, 0.36, 0.432, 0.054]
    )

    assert np.isclose(no_hit, 0.054)

def test_total_probability():

    hits, no_hit = first_hit_probabilities(
        [0.2, 0.4, 0.7, 0.9]
    )

    assert np.isclose(
        np.sum(hits) + no_hit, 1.0
    )

def test_complete_occlusion():

    visibility = visibility_probabilities(
        [1.0, 0.5, 0.5]
    )

    assert np.allclose(
        visibility, [1, 0, 0]
    )

def test_random_sensor():

    gain = beam_information_gain(
        [0.5, 0.5, 0.5],
        accuracy=0.5
    )

    assert np.isclose(gain, 0)

def test_blocked_beam():

    gain = beam_information_gain(
        [1.0, 0.5, 0.5]
    )

    assert np.isclose(gain, 0)

def test_empty_beam():

    assert np.isclose(
        beam_information_gain([]), 0
    )


def test_predict_beam_uses_matching_grid_axis_at_cardinal_angle():
    from beam_prediction import predict_beam_cells
    from probabilistic_grid import ProbabilisticGrid

    grid = ProbabilisticGrid(width=4, height=4, resolution=1)
    assert predict_beam_cells(grid, 1, 1, 270, 1) == [(1, 0)]
    assert predict_beam_cells(grid, 1, 1, 0, 8) == [(2, 1), (3, 1)]
