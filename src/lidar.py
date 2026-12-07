import math

if __package__:
    from .ray_geometry import ray_direction
else:
    from ray_geometry import ray_direction


class LiDAR:
    def __init__(self, max_range=10, resolution=0.05):
        if not math.isfinite(max_range) or max_range < 0:
            raise ValueError("max_range must be finite and nonnegative")
        if not math.isfinite(resolution) or resolution <= 0:
            raise ValueError("resolution must be finite and positive")
        self.max_range = max_range
        self.resolution = resolution

    def cast_ray(self, robot, environment, angle):
        if environment.is_outside(robot.x, robot.y):
            return 0.0, True

        dx, dy = ray_direction(angle)
        wall_distance = min(
            self._axis_wall_distance(robot.x, dx, environment.width),
            self._axis_wall_distance(robot.y, dy, environment.height),
        )
        limit = min(self.max_range, wall_distance)

        for step in range(math.ceil(limit / self.resolution)):
            distance = step * self.resolution
            if environment.is_collision(robot.x + distance * dx, robot.y + distance * dy):
                return distance, True

        return limit, wall_distance <= self.max_range or environment.is_collision(
            robot.x + limit * dx, robot.y + limit * dy
        )

    @staticmethod
    def _axis_wall_distance(position, direction, extent):
        if direction > 0:
            return (extent - position) / direction
        if direction < 0:
            return -position / direction
        return math.inf

    def scan(self, robot, environment):
        """Return (world angle in degrees, distance, hit) readings."""
        readings = []
        for angle in range(0, 360, 45):
            distance, hit = self.cast_ray(
                robot, environment, angle
            )
            readings.append((angle, distance, hit))
        return readings
