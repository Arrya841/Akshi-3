import numpy as np
import matplotlib.pyplot as plt

if __package__:
    from .path_planning import (
        astar,
        build_traversable_map
    )
else:
    from path_planning import (
        astar,
        build_traversable_map
    )

def main():

    # Simulated probability map
    probabilities = np.full(
        (40, 40),
        0.05
    )

    # Insert obstacles
    probabilities[5:30, 18:20] = 0.95
    probabilities[25:28, 25:35] = 0.95

    resolution = 0.25

    start = (5, 5)
    goal = (34, 34)

    traversable = build_traversable_map(
        probabilities,
        resolution,
        robot_radius=0.25,
        safety_margin=0.1
    )

    path, cost = astar(
        traversable,
        start,
        goal
    )

    print("=" * 40)
    print("AKSHI-3 A* PATH PLANNING")
    print("=" * 40)

    plt.figure(figsize=(9, 9))

    plt.imshow(
        traversable,
        origin="lower",
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    # Plot original obstacles
    oy, ox = np.where(probabilities > 0.65)

    plt.scatter(
        ox, oy,
        color="black",
        marker="s",
        s=10,
        label="Original Obstacles"
    )

    if path is not None:

        xs = [p[0] for p in path]
        ys = [p[1] for p in path]

        plt.plot(
            xs, ys,
            color="green",
            linewidth=2.5,
            label="A* Path"
        )

        print(f"Path cells: {len(path)}")

        print(
            f"Path length: "
            f"{cost * resolution:.3f} metres"
        )

    else:

        print("No traversable path found")

    plt.scatter(
        *start,
        color="blue",
        s=100,
        label="Start"
    )

    plt.scatter(
        *goal,
        color="red",
        marker="*",
        s=220,
        label="Goal"
    )

    plt.xlabel("Grid X")
    plt.ylabel("Grid Y")
    plt.title("Akshi-3 A* Path Planning")
    plt.legend()
    plt.grid(alpha=0.15)
    plt.show()

if __name__ == "__main__":
    main()
