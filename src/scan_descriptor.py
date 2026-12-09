import numpy as np

def create_scan_descriptor(
    points,
    num_rings=10,
    num_sectors=36,
    max_radius=5.0
):

    points = np.asarray(
        points,
        dtype=np.float64
    ).reshape(-1, 2)

    if num_rings <= 0 or num_sectors <= 0:
        raise ValueError("Invalid descriptor dimensions")

    if max_radius <= 0:
        raise ValueError("Radius must be positive")

    descriptor = np.zeros(
        (num_rings, num_sectors),
        dtype=np.float64
    )

    # Remove invalid points
    points = points[
        np.all(np.isfinite(points), axis=1)
    ]

    if len(points) == 0:
        return descriptor

    # Convert Cartesian to polar coordinates
    radii = np.linalg.norm(
        points,
        axis=1
    )

    angles = np.mod(
        np.arctan2(
            points[:, 1],
            points[:, 0]
        ),
        2 * np.pi
    )

    # Keep points inside descriptor radius
    valid = (
        (radii > 0)
        & (radii < max_radius)
    )

    radii = radii[valid]
    angles = angles[valid]

    # Calculate radial indices
    ring_indices = np.floor(
        radii / max_radius * num_rings
    ).astype(int)

    # Calculate angular indices
    sector_indices = np.floor(
        angles / (2 * np.pi) * num_sectors
    ).astype(int)

    ring_indices = np.clip(
        ring_indices, 0, num_rings - 1
    )

    sector_indices = np.clip(
        sector_indices, 0, num_sectors - 1
    )

    # Accumulate points into histogram bins
    np.add.at(
        descriptor,
        (ring_indices, sector_indices),
        1
    )

    return descriptor

def cosine_similarity(a, b):

    a = np.asarray(a).flatten()
    b = np.asarray(b).flatten()

    if a.shape != b.shape:
        raise ValueError("Descriptor shapes differ")

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator < 1e-12:
        return 0.0

    return float(
        np.clip(
            np.dot(a, b) / denominator,
            -1.0,
            1.0
        )
    )

def normalize_angle(angle):

    return (
        (angle + np.pi)
        % (2 * np.pi)
        - np.pi
    )

def compare_descriptors(reference, query):

    reference = np.asarray(reference)
    query = np.asarray(query)

    if reference.shape != query.shape:
        raise ValueError("Descriptor shapes differ")

    if reference.ndim != 2:
        raise ValueError("Expected 2D descriptors")

    num_sectors = reference.shape[1]

    best_similarity = -np.inf
    best_shift = 0

    similarities = []

    # Test every possible circular rotation
    for shift in range(num_sectors):

        shifted_query = np.roll(
            query,
            shift,
            axis=1
        )

        similarity = cosine_similarity(
            reference,
            shifted_query
        )

        similarities.append(similarity)

        if similarity > best_similarity:

            best_similarity = similarity
            best_shift = shift

    # Rotation mapping query into reference frame
    rotation = normalize_angle(
        best_shift * 2 * np.pi / num_sectors
    )

    return {
        "similarity": best_similarity,
        "shift": best_shift,
        "rotation": float(rotation),
        "similarities": np.array(similarities)
    }

if __name__ == "__main__":

    a = np.array([
        [1, 3, 5, 2, 0, 0, 2, 1]
    ])

    b = np.roll(a, 2, axis=1)

    result = compare_descriptors(a, b)

    print(result)
