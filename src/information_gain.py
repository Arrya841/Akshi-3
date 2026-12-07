import numpy as np

if __package__:
    from .entropy import binary_entropy
else:
    from entropy import binary_entropy

def expected_information_gain(p, accuracy=0.7):

    p = np.asarray(p, dtype=np.float64)

    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probability must be between 0 and 1")

    if not 0.5 <= accuracy <= 1:
        raise ValueError("Accuracy must be between 0.5 and 1")

    # Probability of receiving an occupied observation
    z_occupied = (
        accuracy * p +
        (1 - accuracy) * (1 - p)
    )

    # Entropy of the predicted sensor observation
    observation_entropy = binary_entropy(z_occupied)

    # Uncertainty introduced by the sensor itself
    sensor_entropy = binary_entropy(accuracy)

    # Expected information gain (mutual information)
    gain = observation_entropy - sensor_entropy

    # Prevent tiny negative floating-point errors
    return np.maximum(gain, 0.0)

def information_gain_map(probabilities, accuracy=0.7):

    return expected_information_gain(
        probabilities,
        accuracy
    )

if __name__ == "__main__":

    probabilities = np.array([
        0.01, 0.1, 0.3, 0.5,
        0.7, 0.9, 0.99
    ])

    gains = expected_information_gain(probabilities)

    for p, gain in zip(probabilities, gains):

        print(
            f"Probability: {p:.2f} | "
            f"Expected Gain: {gain:.6f} bits"
        )
