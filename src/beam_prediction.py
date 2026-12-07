import numpy as np

if __package__:
    from .bresenham import bresenham
    from .beam_information import beam_information_gain
    from .ray_geometry import ray_direction
else:
    from bresenham import bresenham
    from beam_information import beam_information_gain
    from ray_geometry import ray_direction

def predict_beam_cells(grid, x, y, angle, max_range):

    dx, dy = ray_direction(angle)
    end_x = x + max_range * dx
    end_y = y + max_range * dy

    gx0, gy0 = grid.world_to_grid(x, y)
    gx1, gy1 = grid.world_to_grid(end_x, end_y)

    cells = bresenham(gx0, gy0, gx1, gy1)

    valid_cells = []

    # Skip the robot's own cell
    for gx, gy in cells[1:]:

        if not (
            0 <= gx < grid.cols
            and 0 <= gy < grid.rows
        ):
            break

        valid_cells.append((gx, gy))

    return valid_cells

def predict_beam_gain(
    grid,
    x,
    y,
    angle,
    max_range=5,
    accuracy=0.7
):

    cells = predict_beam_cells(
        grid, x, y, angle, max_range
    )

    probability_map = grid.get_probability_map()

    probabilities = np.array([
        probability_map[gy, gx]
        for gx, gy in cells
    ])

    return beam_information_gain(
        probabilities,
        accuracy
    )

def predict_scan_gain(
    grid,
    x,
    y,
    max_range=5,
    accuracy=0.7,
    angular_step=45
):

    total_gain = 0.0
    beam_gains = []

    for angle in range(0, 360, angular_step):

        gain = predict_beam_gain(
            grid,
            x,
            y,
            angle,
            max_range,
            accuracy
        )

        beam_gains.append((angle, gain))

        total_gain += gain

    return total_gain, beam_gains
