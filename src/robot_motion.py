import math
import matplotlib.pyplot as plt

class Robot:
    def __init__(self, x=0, y=0, theta=0):
        self.x = x
        self.y = y
        self.theta = theta
        self.history = [(x, y)]

    def move(self, distance):
        self.x += distance * math.cos(math.radians(self.theta))
        self.y += distance * math.sin(math.radians(self.theta))
        self.history.append((self.x, self.y))

    def turn(self, angle):
        self.theta = (self.theta + angle) % 360

    def position(self):
        return self.x, self.y, self.theta

    def plot_path(self):
        x_values = []
        y_values = []

        for x, y in self.history:
            x_values.append(x)
            y_values.append(y)
        
        plt.plot(x_values, y_values, marker='o')
        plt.xlabel("X Position (m)")
        plt.ylabel("Y Position (m)")
        plt.title("Akshi-3 Robot Trajectory")
        plt.grid(True)
        plt.axis("equal")
        plt.show()


robot = Robot()
robot.move(4)
robot.turn(90)
robot.move(4)
robot.turn(90)
robot.move(4)
robot.turn(90)
robot.move(4)

robot.plot_path()