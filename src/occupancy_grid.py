
import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from bresenham import bresenham

class OccupancyGrid:
    def __init__(self, width=10, height=10, resolution=0.5):
        self.width = width
        self.height = height
        self.resolution = resolution

        self.cols = int(np.ceil(width / resolution))
        self.rows = int(np.ceil(height / resolution))

        self.grid = np.full(
            (self.rows, self.cols),
            -1,
            dtype=np.int8
        )

    def world_to_grid(self, x, y):
        gx = math.floor(x / self.resolution)
        gy = math.floor(y / self.resolution)
        return gx, gy

    def grid_to_world(self, gx, gy):
        x = (gx + 0.5) * self.resolution
        y = (gy + 0.5) * self.resolution
        return x, y

    def set_grid_cell(self, gx, gy, value):
        if 0 <= gx < self.cols and 0 <= gy < self.rows:
            self.grid[gy, gx] = value

    def set_cell(self, x, y, value):
        gx, gy = self.world_to_grid(x, y)
        self.set_grid_cell(gx, gy, value)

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
            self.set_grid_cell(gx, gy, 0)
        gx, gy = cells[-1]
        if hit:
            self.set_grid_cell(gx, gy, 1)
        else:
            self.set_grid_cell(gx, gy, 0)

    def update_scan(self, robot, readings):
        for angle, distance, hit in readings:
            self.update_ray(
                robot, angle, distance, hit
            )

    def plot(self):
        cmap = ListedColormap([
            "#ADB5BD",
            "#E9F7F0",
            "#333B46"
        ])
        norm = BoundaryNorm(
            [-1.5, -0.5, 0.5, 1.5],
            cmap.N
        )
        plt.figure(figsize=(8, 8))
        plt.imshow(
            self.grid,
            origin="lower",
            extent=[
                0, self.cols * self.resolution,
                0, self.rows * self.resolution
            ],
            cmap=cmap,
            norm=norm,
            interpolation="nearest"
        )
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title("Akshi-3 Occupancy Grid Map")
        colorbar = plt.colorbar(ticks=[-1, 0, 1])
        colorbar.ax.set_yticklabels([
            "Unknown",
            "Free",
            "Occupied"
        ])
        plt.show()

if __name__ == "__main__":
    from robot_motion import Robot

    robot = Robot(x=1, y=1)

    grid = OccupancyGrid(
        width=10,
        height=10,
        resolution=1
    )

    grid.update_ray(robot, angle=0, distance=4, hit=True)

    print(grid.grid[1])
    grid.plot()