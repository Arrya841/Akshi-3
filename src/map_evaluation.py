import numpy as np

if __package__:
    from .entropy import total_entropy
else:
    from entropy import total_entropy

def evaluate_map(
    probabilities,
    ground_truth,
    occupied_threshold=0.65,
    free_threshold=0.35,
    evaluation_mask=None
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64
    )

    truth = np.asarray(
        ground_truth,
        dtype=bool
    )

    if probabilities.shape != truth.shape:

        raise ValueError(
            "Map shapes must match"
        )

    if not np.all(np.isfinite(probabilities)):

        raise ValueError("Invalid probabilities")

    if np.any(
        (probabilities < 0)
        | (probabilities > 1)
    ):

        raise ValueError(
            "Probabilities must be between 0 and 1"
        )

    if evaluation_mask is None:

        mask = np.ones_like(
            truth,
            dtype=bool
        )

    else:

        mask = np.asarray(
            evaluation_mask,
            dtype=bool
        )

    if mask.shape != truth.shape:

        raise ValueError("Invalid mask shape")

    if not np.any(mask):

        raise ValueError("Empty evaluation region")

    p = probabilities[mask]
    y = truth[mask]

    predicted_occupied = (
        p > occupied_threshold
    )

    predicted_free = (
        p < free_threshold
    )

    known = (
        predicted_free
        | predicted_occupied
    )

    tp = np.sum(
        predicted_occupied & y
    )

    fp = np.sum(
        predicted_occupied & ~y
    )

    fn = np.sum(
        ~predicted_occupied & y
    )

    union = tp + fp + fn

    iou = (
        tp / union
        if union > 0
        else np.nan
    )

    precision = (
        tp / (tp + fp)
        if tp + fp > 0
        else np.nan
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0
        else np.nan
    )

    brier_score = np.mean(
        (p - y.astype(float)) ** 2
    )

    correct_known = (
        (predicted_occupied & y)
        | (predicted_free & ~y)
    )

    known_accuracy = (
        np.sum(correct_known) / np.sum(known)
        if np.any(known)
        else np.nan
    )

    return {
        "occupied_iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "brier_score": float(brier_score),
        "known_accuracy": float(known_accuracy),
        "coverage": float(np.mean(known) * 100),
        "total_entropy": float(total_entropy(p)),
        "mean_entropy": float(
            total_entropy(p) / len(p)
        )
    }
