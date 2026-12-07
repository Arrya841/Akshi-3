if __package__:
    from .robot_motion import Robot
    from .environment import Environment
    from .lidar import LiDAR
    from .probabilistic_grid import ProbabilisticGrid
    from .beam_prediction import predict_scan_gain
else:
    from robot_motion import Robot
    from environment import Environment
    from lidar import LiDAR
    from probabilistic_grid import ProbabilisticGrid
    from beam_prediction import predict_scan_gain

def main():

    env = Environment(width=10, height=10)

    env.add_obstacle(3, 3, 2, 2)
    env.add_obstacle(7, 1, 1, 4)
    env.add_obstacle(2, 7, 4, 1)

    robot = Robot(x=1, y=1, theta=0)

    lidar = LiDAR(
        max_range=10,
        resolution=0.05
    )

    grid = ProbabilisticGrid(
        width=10,
        height=10,
        resolution=0.25
    )

    # Build an initial partial map
    positions = [
        (1, 1),
        (3, 1),
        (5, 1)
    ]

    for x, y in positions:

        robot.x = x
        robot.y = y

        readings = lidar.scan(robot, env)

        grid.update_scan(robot, readings)

    # Hypothetical exploration destinations
    candidates = [
        (2, 1),
        (4, 1),
        (6, 3),
        (6, 6),
        (1, 6)
    ]

    scores = []

    for x, y in candidates:

        gx, gy = grid.world_to_grid(x, y)

        probability = grid.get_probability_map()[gy, gx]

        # Require the candidate cell to be believed free
        if probability >= 0.35:

            print(f"Skipping ({x}, {y}): not known free")
            continue

        gain, beam_gains = predict_scan_gain(
            grid,
            x,
            y,
            max_range=5,
            accuracy=0.7,
            angular_step=45
        )

        scores.append((gain, x, y))

        print(
            f"Candidate: ({x}, {y}) | "
            f"Predicted Gain: {gain:.4f} bits"
        )

    scores.sort(reverse=True)

    if scores:

        best_gain, best_x, best_y = scores[0]

        print("\nBest candidate:")
        print(f"Position: ({best_x}, {best_y})")
        print(f"Predicted Gain: {best_gain:.4f} bits")

    else:
        print("No known-free candidates available")

    grid.plot(positions)

if __name__ == "__main__":
    main()
