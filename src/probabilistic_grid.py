import math
import numpy as np
import matplotlib.pyplot as plt
from bresenham import bresenham
from probability import probability_to_log_odds


class ProbabilisticGrid:

    def __init__(self, width=10, height=10, resolution=0.25):
        self.width = width
        self.height = height
        self.resolution = resolution
        self.cols = math.ceil(width / resolution)
        self.rows = math.ceil(height / resolution)
        self.log_odds = np.zeros(
            (self.rows, self.cols),
            dtype=np.float64
        )
        self.l_occupied = probability_to_log_odds(0.7)
        self.l_free = probability_to_log_odds(0.3)
        self.l_min = -5
        self.l_max = 5

    def world_to_grid(self, x, y):
        gx = math.floor(x / self.resolution)
        gy = math.floor(y / self.resolution)
        return gx, gy

    def update_cell(self, gx, gy, hit):
        if 0 <= gx < self.cols and 0 <= gy < self.rows:
            if hit:
                self.log_odds[gy, gx] += self.l_occupied
            else:
                self.log_odds[gy, gx] += self.l_free
            self.log_odds[gy, gx] = np.clip(self.log_odds[gy, gx], self.l_min, self.l_max)
        return self.log_odds

    def get_probability_map(self):
        return (1 / (1 + np.exp(-self.log_odds)))

    def update_ray(self, robot, angle, distance, hit):
        theta = math.radians(angle)
        end_x = robot.x + distance * math.cos(theta)
        end_y = robot.y + distance * math.sin(theta)
        gx0, gy0 = self.world_to_grid(
            robot.x, robot.y
        )
        gx1, gy1 = self.world_to_grid(
            end_x, end_y
        )
        cells = bresenham(gx0, gy0, gx1, gy1)
        for gx, gy in cells[:-1]:
            self.update_cell(gx, gy, False)
        gx, gy = cells[-1]
        self.update_cell(gx, gy, hit)

    def update_scan(self, robot, readings):
        for angle, distance, hit in readings:
            self.update_ray(robot, angle, distance, hit)

    def get_map_statistics(self):
        probabilities = self.get_probability_map()
        free = np.sum(probabilities < 0.35)
        occupied = np.sum(probabilities > 0.65)
        uncertain = np.sum(
            (probabilities >= 0.35) &
            (probabilities <= 0.65)
        )
        total = probabilities.size
        coverage = ((free + occupied) / total) * 100
        return {
            "free": int(free),
            "occupied": int(occupied),
            "uncertain": int(uncertain),
            "total": int(total),
            "coverage": float(coverage)
        }

    def plot(self, path=None):
        probabilities = self.get_probability_map()
        plt.figure(figsize=(8, 8))
        plt.imshow(
            probabilities,
            origin="lower",
            cmap="gray_r",
            vmin=0,
            vmax=1,
            extent=[
                0, self.cols * self.resolution,
                0, self.rows * self.resolution
            ],
            interpolation="nearest"
        )
        if path:
            xs = [point[0] for point in path]
            ys = [point[1] for point in path]
            plt.plot(
                xs, ys,
                color="blue",
                marker="o",
                linestyle="--",
                label="Robot Path"
            )
            plt.scatter(
                xs[-1], ys[-1],
                color="red",
                s=80,
                label="Current Position"
            )
            plt.legend()
        plt.colorbar(label="Occupancy Probability")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title("Akshi-3 Probabilistic Occupancy Map")
        plt.show()


if __name__ == "__main__":

    from robot_motion import Robot

    robot = Robot(x=1, y=1)

    grid = ProbabilisticGrid(resolution=1)

    for _ in range(3):
        grid.update_ray(robot, 0, 4, True)

    print("Log odds:")
    print(grid.log_odds[1])

    print("Probability:")
    print(grid.get_probability_map()[1])

    grid.plot()