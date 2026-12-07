import numpy as np

from collections import deque

DIRECTIONS_4 = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1)
]

def get_neighbors(gx, gy, cols, rows):

    for dx, dy in DIRECTIONS_4:

        nx = gx + dx
        ny = gy + dy

        if 0 <= nx < cols and 0 <= ny < rows:

            yield nx, ny

def detect_frontiers(
    probabilities,
    free_threshold=0.35,
    occupied_threshold=0.65
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    if probabilities.ndim != 2:
        raise ValueError("Expected a 2D probability map")

    if not 0 < free_threshold < occupied_threshold < 1:
        raise ValueError("Invalid occupancy thresholds")

    rows, cols = probabilities.shape

    free_mask = probabilities < free_threshold

    uncertain_mask = (
        (probabilities >= free_threshold) &
        (probabilities <= occupied_threshold)
    )

    frontier_mask = np.zeros(
        (rows, cols),
        dtype=bool
    )

    for gy in range(rows):

        for gx in range(cols):

            if not free_mask[gy, gx]:
                continue

            for nx, ny in get_neighbors(
                gx, gy, cols, rows
            ):

                if uncertain_mask[ny, nx]:

                    frontier_mask[gy, gx] = True

                    break

    return frontier_mask

def cluster_frontiers(frontier_mask, min_size=1):

    rows, cols = frontier_mask.shape

    visited = np.zeros(
        (rows, cols),
        dtype=bool
    )

    clusters = []

    for gy in range(rows):

        for gx in range(cols):

            if not frontier_mask[gy, gx]:
                continue

            if visited[gy, gx]:
                continue

            queue = deque([(gx, gy)])

            visited[gy, gx] = True

            cluster = []

            while queue:

                cx, cy = queue.popleft()

                cluster.append((cx, cy))

                for nx, ny in get_neighbors(
                    cx, cy, cols, rows
                ):

                    if (
                        frontier_mask[ny, nx]
                        and not visited[ny, nx]
                    ):

                        visited[ny, nx] = True

                        queue.append((nx, ny))

            if len(cluster) >= min_size:

                clusters.append(cluster)

    return clusters

def cluster_centroid(cluster):

    points = np.asarray(
        cluster,
        dtype=np.float64
    )

    return np.mean(points, axis=0)

def representative_cell(cluster):

    centroid = cluster_centroid(cluster)

    points = np.asarray(cluster)

    distances = np.sum(
        (points - centroid) ** 2,
        axis=1
    )

    index = np.argmin(distances)

    return tuple(map(int, points[index]))

def generate_candidates(grid, min_cluster_size=3):

    probabilities = grid.get_probability_map()

    frontier_mask = detect_frontiers(
        probabilities
    )

    clusters = cluster_frontiers(
        frontier_mask,
        min_size=min_cluster_size
    )

    candidates = []

    for cluster in clusters:

        gx, gy = representative_cell(cluster)

        # Convert grid indices to cell-center coordinates
        x = (gx + 0.5) * grid.resolution
        y = (gy + 0.5) * grid.resolution

        candidates.append({
            "grid_position": (gx, gy),
            "world_position": (x, y),
            "cluster_size": len(cluster),
            "cluster": cluster
        })

    return candidates, frontier_mask
