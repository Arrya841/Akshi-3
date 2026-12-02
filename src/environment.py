import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


class Environment:
    def __init__(self, width=10, height=10):
        self.width = width
        self.height = height
        self.obstacles = []

    def add_obstacle(self, x, y, width, height):
        self.obstacles.append((x, y, width, height))

    def plot(self, robot=None):
        fig, ax = plt.subplots(figsize=(7, 7))

        for x, y, w, h in self.obstacles:
            rectangle = Rectangle(
                (x, y), w, h,
                facecolor="gray",
                edgecolor="black"
            )
            ax.add_patch(rectangle)

        if robot is not None:
            ax.scatter(
                robot.x, robot.y,
                color="blue",
                s=120,
                label="Robot"
            )
            ax.legend()

        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect("equal")
        ax.set_xlabel("X Position (m)")
        ax.set_ylabel("Y Position (m)")
        ax.set_title("Akshi-3 Simulation Environment")
        ax.grid(True, alpha=0.3)

        plt.show()

    def is_collision(self, x, y):
        for ox, oy, width, height in self.obstacles:
            if ox <= x <= ox + width and oy <= y <= oy + height:
                return True
        return False

    def is_outside(self, x, y):
        return (
            x <= 0 or
            x >= self.width or
            y <= 0 or
            y >= self.height
        )

if __name__ == "__main__":
    env = Environment()

    env.add_obstacle(3, 3, 2, 2)
    env.add_obstacle(7, 1, 1, 4)
    env.add_obstacle(2, 7, 4, 1)

    from robot_motion import Robot

    robot = Robot(x=1, y=1, theta=0)
    # env.plot(robot)
    print(env.is_collision(4, 4))  # True
    print(env.is_collision(1, 1))  # False
    print(env.is_collision(7.5, 2))  # True