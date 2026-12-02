from environment import Environment
from robot_motion import Robot
from lidar import LiDAR

env = Environment(width=10, height=10)
robot = Robot(x=4, y=1)

lidar = LiDAR(max_range=10, resolution=0.05)

for angle in [0, 90, 180, 270]:
    distance, hit = lidar.cast_ray(robot, env, angle)

    print(
        f"Angle: {angle:3d}° | "
        f"Distance: {distance:.2f} m | "
        f"Hit: {hit}"
    )