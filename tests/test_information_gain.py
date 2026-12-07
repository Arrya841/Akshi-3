import sys
from pathlib import Path
import numpy as np

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from entropy import binary_entropy
from information_gain import expected_information_gain

def test_random_sensor():
    gain = expected_information_gain(0.5, 0.5)
    assert np.isclose(gain, 0)

def test_perfect_sensor():
    gain = expected_information_gain(0.5, 1.0)
    assert np.isclose(gain, 1.0)

def test_known_cell():
    assert np.isclose(expected_information_gain(0), 0)
    assert np.isclose(expected_information_gain(1), 0)

def test_symmetry():
    assert np.isclose(
        expected_information_gain(0.2),
        expected_information_gain(0.8)
    )

def test_maximum_gain():
    probabilities = np.linspace(0, 1, 101)
    gains = expected_information_gain(probabilities)

    assert np.argmax(gains) == 50

def test_non_negative_gain():
    probabilities = np.linspace(0, 1, 101)
    gains = expected_information_gain(probabilities)

    assert np.all(gains >= 0)

def test_perfect_sensor_equals_entropy():
    p = np.array([0.1, 0.3, 0.5, 0.7, 0.9])

    assert np.allclose(
        expected_information_gain(p, 1),
        binary_entropy(p)
    )


def test_grid_gain_map_matches_its_probabilities():
    from probabilistic_grid import ProbabilisticGrid

    grid = ProbabilisticGrid(width=3, height=2, resolution=1)
    initial_gain = grid.get_information_gain_map(0.7)
    assert initial_gain.shape == (2, 3)
    assert np.allclose(initial_gain, expected_information_gain(0.5))

    grid.update_cell(1, 0, True)
    updated_gain = grid.get_information_gain_map(0.7)
    assert updated_gain[0, 1] < initial_gain[0, 1]
    assert np.isclose(updated_gain[1, 1], initial_gain[1, 1])
