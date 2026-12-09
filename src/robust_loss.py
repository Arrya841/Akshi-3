import numpy as np

def validate_scale(delta):

    if not np.isfinite(delta) or delta <= 0:
        raise ValueError(
            "Robust scale must be positive and finite"
        )

def squared_loss(r):

    r = np.asarray(r, dtype=np.float64)

    return 0.5 * r ** 2

def huber_loss(r, delta=1.0):

    validate_scale(delta)

    r = np.asarray(r, dtype=np.float64)

    absolute = np.abs(r)

    return np.where(
        absolute <= delta,
        0.5 * r ** 2,
        delta * (absolute - 0.5 * delta)
    )

def cauchy_loss(r, delta=1.0):

    validate_scale(delta)

    r = np.asarray(r, dtype=np.float64)

    return (
        0.5 * delta ** 2
        * np.log1p((r / delta) ** 2)
    )

def robust_cost(r, kernel="huber", delta=1.0):

    if kernel == "none":
        return squared_loss(r)

    if kernel == "huber":
        return huber_loss(r, delta)

    if kernel == "cauchy":
        return cauchy_loss(r, delta)

    raise ValueError("Unknown robust kernel")

def influence(r, kernel="huber", delta=1.0):

    validate_scale(delta)

    r = np.asarray(r, dtype=np.float64)

    if kernel == "none":
        return r

    if kernel == "huber":

        return np.clip(
            r, -delta, delta
        )

    if kernel == "cauchy":

        return r / (
            1 + (r / delta) ** 2
        )

    raise ValueError("Unknown robust kernel")

def robust_weight(r, kernel="huber", delta=1.0):

    validate_scale(delta)

    r = np.asarray(r, dtype=np.float64)

    absolute = np.abs(r)

    if kernel == "none":
        return np.ones_like(r)

    if kernel == "huber":

        return delta / np.maximum(
            absolute,
            delta
        )

    if kernel == "cauchy":

        return 1 / (
            1 + (r / delta) ** 2
        )

    raise ValueError("Unknown robust kernel")

if __name__ == "__main__":

    residuals = [0, 0.5, 1, 2, 5, 10, 20]

    for r in residuals:

        print(
            f"Residual: {r:5.1f} | "
            f"Huber: {robust_weight(r):.4f} | "
            f"Cauchy: "
            f"{robust_weight(r, 'cauchy'):.4f}"
        )
