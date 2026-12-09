import math
import numpy as np

def scan_to_point_cloud(readings, heading_deg=0.0):

    points = []

    for angle, distance, hit in readings:

        # Only use detected obstacle points
        if not hit:
            continue

        if not np.isfinite(distance) or distance <= 0:
            continue

        # Existing Akshi-3 scans use world-relative angles.
        # Convert them to robot-relative angles.
        local_angle = math.radians(
            angle - heading_deg
        )

        x = distance * math.cos(local_angle)
        y = distance * math.sin(local_angle)

        points.append((x, y))

    return np.asarray(
        points,
        dtype=np.float64
    ).reshape(-1, 2)

def rotation_matrix(theta):

    c = np.cos(theta)
    s = np.sin(theta)

    return np.array([
        [c, -s],
        [s,  c]
    ])

def transform_points(points, R, t):

    points = np.asarray(
        points,
        dtype=np.float64
    ).reshape(-1, 2)

    R = np.asarray(R).reshape(2, 2)

    t = np.asarray(t).reshape(2)

    return points @ R.T + t

def homogeneous_transform(R, t):

    T = np.eye(3)

    T[:2, :2] = R
    T[:2, 2] = np.asarray(t).reshape(2)

    return T

def transform_to_pose(T):

    x = T[0, 2]
    y = T[1, 2]

    theta = np.arctan2(
        T[1, 0],
        T[0, 0]
    )

    return float(x), float(y), float(theta)

def invert_transform(T):

    R = T[:2, :2]
    t = T[:2, 2]

    return homogeneous_transform(
        R.T,
        -R.T @ t
    )

def transform_cloud(points, T):

    return transform_points(
        points,
        T[:2, :2],
        T[:2, 2]
    )
