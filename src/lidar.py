import math


class LiDAR:
    def __init__(self, max_range=10, resolution=0.05):
        self.max_range = max_range
        self.resolution = resolution

    def cast_ray(self, robot, environment, angle):
        theta = math.radians(angle)
        distance = 0.0
        while distance <= self.max_range:
            x = robot.x + distance * math.cos(theta)
            y = robot.y + distance * math.sin(theta)
            if (
                environment.is_collision(x, y)
                or environment.is_outside(x, y)
            ):
                return distance, True
            distance += self.resolution
        return self.max_range, False
    def scan(self, robot, environment):
        readings = []
        for angle in range(0, 360, 45):
            distance, hit = self.cast_ray(
                robot, environment, angle
            )
            readings.append((angle, distance, hit))
        return readings

from environment import Environment
from robot_motion import Robot
env = Environment(width=10, height=10)
env.add_obstacle(2, 5, 6, 1)
robot = Robot(x=4, y=1)
lidar = LiDAR()
print(lidar.scan(robot, env))