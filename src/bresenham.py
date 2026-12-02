


def bresenham(x0, y0, x1, y1):
    points = []
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x = x0
    y = y0
    while True:
        points.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            x += sx
            err -= dy
        if e2 < dx:
            y += sy
            err += dx
    return points


if __name__ == "__main__":
    print(bresenham(0, 0, 5, 0))
    print(bresenham(0, 0, 0, 5))
    print(bresenham(0, 0, 3, 7))
    print(bresenham(7, 4, 1, 1))
    print(bresenham(0, 0, -4, -4))
    print(bresenham(0, 0, 0, 0))
