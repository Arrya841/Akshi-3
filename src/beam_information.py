import numpy as np

if __package__:
    from .information_gain import expected_information_gain
else:
    from information_gain import expected_information_gain

def validate_probabilities(probabilities):

    p = np.asarray(probabilities, dtype=np.float64)

    if p.ndim != 1:
        raise ValueError("Expected a one-dimensional beam")

    if np.any(~np.isfinite(p)):
        raise ValueError("Probabilities must be finite")

    if np.any((p < 0) | (p > 1)):
        raise ValueError("Probabilities must be between 0 and 1")

    return p

def visibility_probabilities(probabilities):

    p = validate_probabilities(probabilities)

    visibility = np.ones_like(p)

    if p.size > 1:
        visibility[1:] = np.cumprod(1 - p[:-1])

    return visibility

def first_hit_probabilities(probabilities):

    p = validate_probabilities(probabilities)

    visibility = visibility_probabilities(p)

    hits = visibility * p

    no_hit = np.prod(1 - p)

    return hits, float(no_hit)

def beam_information_gain(probabilities, accuracy=0.7):

    p = validate_probabilities(probabilities)

    visibility = visibility_probabilities(p)

    individual_gains = expected_information_gain(
        p, accuracy
    )

    weighted_gains = visibility * individual_gains

    total_gain = np.sum(weighted_gains)

    return float(total_gain)

def beam_statistics(probabilities, accuracy=0.7):

    p = validate_probabilities(probabilities)

    visibility = visibility_probabilities(p)

    hits, no_hit = first_hit_probabilities(p)

    gains = expected_information_gain(p, accuracy)

    weighted_gains = visibility * gains

    return {
        "probabilities": p,
        "visibility": visibility,
        "first_hit": hits,
        "no_hit": no_hit,
        "individual_gains": gains,
        "weighted_gains": weighted_gains,
        "total_gain": float(np.sum(weighted_gains))
    }

if __name__ == "__main__":

    probabilities = np.array([
        0.1, 0.4, 0.8, 0.5
    ])

    stats = beam_statistics(probabilities)

    for key, value in stats.items():
        print(f"{key}: {value}")

    print(
        "Total outcome probability:",
        np.sum(stats["first_hit"]) + stats["no_hit"]
    )
