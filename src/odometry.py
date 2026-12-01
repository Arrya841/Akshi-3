
import math
import matplotlib.pyplot as plt

from robot_motion import Robot
from sensor_simulation import Sensor


def calculate_error(true_robot, estimated_robot):
    dx = true_robot.x - estimated_robot.x
    dy = true_robot.y - estimated_robot.y

    return math.hypot(dx, dy)


def plot_comparison(true_robot, estimated_robot):
    true_x, true_y = zip(*true_robot.history)
    est_x, est_y = zip(*estimated_robot.history)

    plt.figure(figsize=(8, 6))

    plt.plot(true_x, true_y, "b-o", label="True Path")
    plt.plot(est_x, est_y, "r--x", label="Estimated Path")

    plt.xlabel("X Position (m)")
    plt.ylabel("Y Position (m)")
    plt.title("Akshi-3: GPS-Denied Odometry")
    plt.legend()
    plt.grid(True)
    plt.axis("equal")
    plt.show()


def run_simulation():
    true_robot = Robot()
    estimated_robot = Robot()

    distance_sensor = Sensor(noise_std=0.1, seed=42)
    angle_sensor = Sensor(noise_std=2.0, seed=24)

    # Four straight segments with 90-degree turns
    for side in range(4):

        for step in range(10):
            true_robot.move(1.0)

            measured_distance = distance_sensor.measure(1.0)
            estimated_robot.move(measured_distance)

        true_robot.turn(90)

        measured_angle = angle_sensor.measure(90)
        estimated_robot.turn(measured_angle)

    print("True position:", true_robot.position())
    print("Estimated position:", estimated_robot.position())

    error = calculate_error(true_robot, estimated_robot)
    print(f"Final position error: {error:.4f} m")

    plot_comparison(true_robot, estimated_robot)


if __name__ == "__main__":
    run_simulation()


