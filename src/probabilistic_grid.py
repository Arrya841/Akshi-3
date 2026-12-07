import math
import numpy as np
import matplotlib.pyplot as plt
if __package__:
    from .bresenham import bresenham
    from .probability import probability_to_log_odds
    from .ray_geometry import ray_direction
    from .entropy import average_entropy, binary_entropy, entropy_map, total_entropy
    from .information_gain import information_gain_map
else:
    from bresenham import bresenham
    from probability import probability_to_log_odds
    from ray_geometry import ray_direction
    from entropy import average_entropy, binary_entropy, entropy_map, total_entropy
    from information_gain import information_gain_map


class ProbabilisticGrid:

    def __init__(self, width=10, height=10, resolution=0.25):
        if any(not math.isfinite(value) or value <= 0
               for value in (width, height, resolution)):
            raise ValueError("width, height, and resolution must be finite and positive")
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

    def get_entropy_map(self):
        probabilities = self.get_probability_map()
        return entropy_map(probabilities)

    def get_total_entropy(self):
        probabilities = self.get_probability_map()
        return total_entropy(probabilities)

    def get_average_entropy(self):
        probabilities = self.get_probability_map()
        return average_entropy(probabilities)

    def update_ray(self, robot, angle, distance, hit):
        dx, dy = ray_direction(angle)
        end_x = self._snap_to_wall(robot.x + distance * dx, self.width)
        end_y = self._snap_to_wall(robot.y + distance * dy, self.height)
        endpoint_in_world = 0 <= end_x <= self.width and 0 <= end_y <= self.height
        gx0, gy0 = self.world_to_grid(
            robot.x, robot.y
        )
        gx1, gy1 = self.world_to_grid(
            end_x, end_y
        )
        # Boundary hits occupy the innermost cell. A hit beyond the world
        # contributes free evidence along the ray without an occupied endpoint.
        if endpoint_in_world:
            gx1 = min(gx1, self.cols - 1)
            gy1 = min(gy1, self.rows - 1)

        cells = bresenham(gx0, gy0, gx1, gy1)
        for gx, gy in cells[:-1]:
            self.update_cell(gx, gy, False)
        self.update_cell(gx1, gy1, hit and endpoint_in_world)

    @staticmethod
    def _snap_to_wall(coordinate, extent):
        tolerance = 4 * math.ulp(extent)
        if abs(coordinate) <= tolerance:
            return 0.0
        if abs(coordinate - extent) <= tolerance:
            return extent
        return coordinate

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

    def plot_entropy(self):
        entropies = self.get_entropy_map()
        plt.figure(figsize=(8, 8))
        plt.imshow(
            entropies,
            origin="lower",
            cmap="inferno",
            vmin=0,
            vmax=1,
            extent=[
                0, self.cols * self.resolution,
                0, self.rows * self.resolution
            ],
            interpolation="nearest"
        )
        plt.colorbar(label="Entropy (bits)")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title("Akshi-3 Map Uncertainty")
        plt.show()


    def get_information_gain_map(self, accuracy=0.7):

        probabilities = self.get_probability_map()

        return information_gain_map(
            probabilities,
            accuracy
        )

    def plot_information_gain(self, accuracy=0.7):

        gains = self.get_information_gain_map(accuracy)

        plt.figure(figsize=(8, 8))

        plt.imshow(
            gains,
            origin="lower",
            cmap="viridis",
            vmin=0,
            vmax=1 - float(binary_entropy(accuracy)),
            extent=[
                0, self.cols * self.resolution,
                0, self.rows * self.resolution
            ],
            interpolation="nearest"
        )

        plt.colorbar(label="Expected Information Gain (bits)")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title("Akshi-3 Information Gain Map")
        plt.show()


if __name__ == "__main__":

    if __package__:
        from .robot_motion import Robot
    else:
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