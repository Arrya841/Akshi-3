import math
import matplotlib.pyplot as plt


class Robot:
    def __init__(self, x=0, y=0, theta=0):
        self.x = x
        self.y = y
        self.theta = theta % 360
        self.history = [(x, y)]

    def move(self, distance):
        angle = math.radians(self.theta)
        self.x += distance * math.cos(angle)
        self.y += distance * math.sin(angle)

        self.history.append((self.x, self.y))

    def turn(self, angle):
        self.theta = (self.theta + angle) % 360

    def position(self):
        return self.x, self.y, self.theta

    def plot_path(self):
        x_values, y_values = zip(*self.history)

        plt.plot(x_values, y_values, "b-o")
        plt.scatter(
            x_values[0],
            y_values[0],
            marker="o",
            facecolors="none",
            edgecolors="green",
            s=100,
            linewidths=2,
            label="Start",
            zorder=3,
        )
        plt.scatter(
            x_values[-1],
            y_values[-1],
            marker="x",
            color="red",
            s=100,
            linewidths=2,
            label="End",
            zorder=3,
        )

        plt.xlabel("X Position (m)")
        plt.ylabel("Y Position (m)")
        plt.title("Akshi-3 Robot Trajectory")
        plt.legend()
        plt.grid(True)
        plt.axis("equal")
        plt.show()


if __name__ == "__main__":
    robot = Robot()
    robot.move(4)
    robot.turn(90)
    robot.move(4)
    robot.turn(90)
    robot.move(4)
    robot.turn(90)
    robot.move(3)

    robot.plot_path()