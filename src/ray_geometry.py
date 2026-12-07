import math


def ray_direction(angle):
    """Return the direction of a world-frame angle in degrees."""
    angle %= 360
    cardinal_directions = {0: (1.0, 0.0), 90: (0.0, 1.0),
                           180: (-1.0, 0.0), 270: (0.0, -1.0)}
    if angle in cardinal_directions:
        return cardinal_directions[angle]
    radians = math.radians(angle)
    return math.cos(radians), math.sin(radians)
