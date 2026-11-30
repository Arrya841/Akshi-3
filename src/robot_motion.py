import math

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


robot = Robot()

robot.move(5)
robot.turn(90)
robot.move(3)

print(robot.history)
