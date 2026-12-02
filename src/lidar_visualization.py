import math
import matplotlib.pyplot as plt

from environment import Environment
from robot_motion import Robot
from lidar import LiDAR


def visualize_scan(robot, environment, lidar):
    readings = lidar.scan(robot, environment)

    fig, ax = plt.subplots(figsize=(8, 8))

    for ox, oy, w, h in environment.obstacles:
        rect = plt.Rectangle(
            (ox, oy), w, h,
            color="gray", alpha=0.6
        )
        ax.add_patch(rect)

    for angle, distance, hit in readings:
        theta = math.radians(angle)

        end_x = robot.x + distance * math.cos(theta)
        end_y = robot.y + distance * math.sin(theta)

        ax.plot(
            [robot.x, end_x],
            [robot.y, end_y],
            "r--", alpha=0.7
        )

        if hit:
            ax.scatter(end_x, end_y, color="orange", s=25)

    ax.scatter(
        robot.x, robot.y,
        color="blue", s=150, label="Robot"
    )

    ax.set_xlim(0, environment.width)
    ax.set_ylim(0, environment.height)
    ax.set_aspect("equal")
    ax.set_title("Akshi-3: Simulated LiDAR Scan")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True)
    ax.legend()

    plt.show()


if __name__ == "__main__":
    env = Environment(width=10, height=10)

    env.add_obstacle(2, 5, 6, 1)
    env.add_obstacle(7, 1, 1, 3)

    robot = Robot(x=4, y=1)

    lidar = LiDAR(max_range=10, resolution=0.05)

    visualize_scan(robot, env, lidar)