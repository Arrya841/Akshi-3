import math
import heapq
import numpy as np

DIRECTIONS = [
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1)
]

def build_traversable_map(
    probabilities,
    resolution,
    robot_radius=0.0,
    safety_margin=0.0,
    free_threshold=0.35
):

    probabilities = np.asarray(probabilities)

    if probabilities.ndim != 2:
        raise ValueError("Expected a 2D map")

    if resolution <= 0:
        raise ValueError("Resolution must be positive")

    if robot_radius < 0 or safety_margin < 0:
        raise ValueError("Clearance cannot be negative")

    # Unknown and occupied cells are not traversable
    blocked = ~(probabilities < free_threshold)

    clearance = robot_radius + safety_margin

    if clearance == 0:
        return ~blocked

    rows, cols = blocked.shape

    inflated = blocked.copy()

    radius_cells = math.ceil(
        clearance / resolution
    ) + 1

    obstacle_y, obstacle_x = np.where(blocked)

    # Inflate all blocked cells
    for dy in range(-radius_cells, radius_cells + 1):

        for dx in range(-radius_cells, radius_cells + 1):

            # Minimum separation between two grid squares
            distance = resolution * math.hypot(
                max(abs(dx) - 1, 0),
                max(abs(dy) - 1, 0)
            )

            if distance > clearance:
                continue

            nx = obstacle_x + dx
            ny = obstacle_y + dy

            valid = (
                (nx >= 0) &
                (nx < cols) &
                (ny >= 0) &
                (ny < rows)
            )

            inflated[ny[valid], nx[valid]] = True

    # Keep clearance from the map boundary
    border = math.ceil(clearance / resolution)

    if border > 0:

        inflated[:border, :] = True
        inflated[-border:, :] = True
        inflated[:, :border] = True
        inflated[:, -border:] = True

    return ~inflated

def octile_distance(a, b):

    dx = abs(a[0] - b[0])
    dy = abs(a[1] - b[1])

    return (
        max(dx, dy)
        + (math.sqrt(2) - 1) * min(dx, dy)
    )

def is_valid(cell, traversable):

    x, y = cell

    rows, cols = traversable.shape

    return (
        0 <= x < cols
        and 0 <= y < rows
        and bool(traversable[y, x])
    )

def get_neighbors(cell, traversable):

    x, y = cell

    for dx, dy in DIRECTIONS:

        neighbor = (x + dx, y + dy)

        if not is_valid(neighbor, traversable):
            continue

        # Prevent diagonal corner cutting
        if dx != 0 and dy != 0:

            if not is_valid(
                (x + dx, y), traversable
            ):
                continue

            if not is_valid(
                (x, y + dy), traversable
            ):
                continue

        movement_cost = math.hypot(dx, dy)

        yield neighbor, movement_cost

def reconstruct_path(came_from, current):

    path = [current]

    while current in came_from:

        current = came_from[current]

        path.append(current)

    path.reverse()

    return path

def astar(traversable, start, goal):

    if not is_valid(start, traversable):
        return None, math.inf

    if not is_valid(goal, traversable):
        return None, math.inf

    open_heap = []

    # (f-score, g-score, cell)
    heapq.heappush(
        open_heap,
        (octile_distance(start, goal), 0.0, start)
    )

    came_from = {}

    g_score = {start: 0.0}

    while open_heap:

        f_current, current_g, current = (
            heapq.heappop(open_heap)
        )

        # Ignore outdated queue entries
        if current_g > g_score[current]:
            continue

        if current == goal:

            path = reconstruct_path(
                came_from, current
            )

            return path, current_g

        for neighbor, move_cost in get_neighbors(
            current, traversable
        ):

            tentative_g = current_g + move_cost

            if tentative_g >= g_score.get(
                neighbor, math.inf
            ):
                continue

            came_from[neighbor] = current

            g_score[neighbor] = tentative_g

            h = octile_distance(neighbor, goal)

            f = tentative_g + h

            heapq.heappush(
                open_heap,
                (f, tentative_g, neighbor)
            )

    # No traversable route found
    return None, math.inf

def path_to_world(path, resolution):

    if path is None:
        return None

    return [
        (
            (gx + 0.5) * resolution,
            (gy + 0.5) * resolution
        )
        for gx, gy in path
    ]

def plan_path(
    grid,
    start_world,
    goal_world,
    robot_radius=0.0,
    safety_margin=0.0
):

    probabilities = grid.get_probability_map()

    traversable = build_traversable_map(
        probabilities,
        grid.resolution,
        robot_radius,
        safety_margin
    )

    start = grid.world_to_grid(*start_world)

    goal = grid.world_to_grid(*goal_world)

    path, cost = astar(
        traversable,
        start,
        goal
    )

    if path is None:
        return None, math.inf

    world_path = path_to_world(
        path, grid.resolution
    )

    # Convert grid units to metres
    cost_metres = cost * grid.resolution

    return world_path, cost_metres
