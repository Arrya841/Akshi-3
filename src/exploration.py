if __package__:
    from .frontier import generate_candidates
    from .beam_prediction import predict_scan_gain
    from .path_planning import (
        astar,
        build_traversable_map,
        path_to_world
    )
else:
    from frontier import generate_candidates
    from beam_prediction import predict_scan_gain
    from path_planning import (
        astar,
        build_traversable_map,
        path_to_world
    )

def score_frontiers(
    grid,
    robot,
    max_range=5,
    accuracy=0.7,
    angular_step=45,
    travel_penalty=0.3,
    min_cluster_size=3,
    robot_radius=0.0,
    safety_margin=0.0
):

    candidates, frontier_mask = generate_candidates(
        grid,
        min_cluster_size=min_cluster_size
    )

    traversable = build_traversable_map(
        grid.get_probability_map(),
        grid.resolution,
        robot_radius,
        safety_margin
    )

    start = grid.world_to_grid(
        robot.x,
        robot.y
    )

    scored_candidates = []

    for candidate in candidates:

        goal = candidate["grid_position"]

        if goal == start:
            continue

        # Find a traversable path
        grid_path, cost = astar(
            traversable,
            start,
            goal
        )

        # Discard unreachable destinations
        if grid_path is None:
            continue

        x, y = candidate["world_position"]

        # Predict sensor information at destination
        gain, _ = predict_scan_gain(
            grid,
            x,
            y,
            max_range=max_range,
            accuracy=accuracy,
            angular_step=angular_step
        )

        # Convert path cost to metres
        distance = cost * grid.resolution

        utility = gain - travel_penalty * distance

        world_path = path_to_world(
            grid_path,
            grid.resolution
        )

        scored_candidates.append({
            **candidate,
            "gain": gain,
            "distance": distance,
            "utility": utility,
            "grid_path": grid_path,
            "path": world_path
        })

    scored_candidates.sort(
        key=lambda c: c["utility"],
        reverse=True
    )

    return scored_candidates, frontier_mask

def select_best_frontier(grid, robot, **kwargs):

    candidates, _ = score_frontiers(
        grid,
        robot,
        **kwargs
    )

    if not candidates:
        return None

    return candidates[0]
