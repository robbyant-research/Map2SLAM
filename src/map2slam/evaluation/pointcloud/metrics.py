"""Directed mean distances and strict-threshold point-cloud scores."""

import numpy as np

from .storage import _block_size


DEFAULT_THRESHOLDS_M = (1.0, 2.0, 4.0)


def validate_thresholds(thresholds_m):
    """Return distinct positive finite thresholds in ascending order."""
    thresholds = tuple(sorted(float(value) for value in thresholds_m))
    if not thresholds or any(not np.isfinite(value) or value <= 0 for value in thresholds):
        raise ValueError("Expected at least one positive finite distance threshold")
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("Distance thresholds must be distinct")
    return thresholds


def distance_statistics(distances, block_points, thresholds_m):
    """Return the mean distance in meters and a hit fraction per threshold."""
    thresholds = validate_thresholds(thresholds_m)
    size = _block_size(block_points)
    distances = np.asanyarray(distances)
    if distances.ndim != 1 or not len(distances):
        raise ValueError("Expected a nonempty distance vector")

    hits = dict.fromkeys(thresholds, 0)
    total = 0.0
    for start in range(0, len(distances), size):
        chunk = np.asarray(distances[start:start + size], dtype=np.float64)
        if not np.isfinite(chunk).all() or np.any(chunk < 0):
            raise ValueError("Distances must be finite and nonnegative")
        total += float(chunk.sum())
        for threshold in thresholds:
            hits[threshold] += np.count_nonzero(chunk < threshold)

    fractions = {threshold: count / len(distances) for threshold, count in hits.items()}
    return total / len(distances), fractions


def format_threshold_key(threshold_m):
    """Format a threshold in meters without rounding distinct floats together."""
    (value,) = validate_thresholds((threshold_m,))
    return f"{str(value).removesuffix('.0')}m"


def threshold_scores(precision_fractions, recall_fractions):
    """Convert paired hit fractions keyed by threshold to percentage scores."""
    thresholds = validate_thresholds(precision_fractions)
    if precision_fractions.keys() != recall_fractions.keys():
        raise ValueError("Precision and recall thresholds must match")

    scores = {}
    for threshold in thresholds:
        precision = float(precision_fractions[threshold])
        recall = float(recall_fractions[threshold])
        if not (0 <= precision <= 1 and 0 <= recall <= 1):
            raise ValueError("Precision and recall fractions must be in [0, 1]")
        f1 = 0.0
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        scores[format_threshold_key(threshold)] = {
            "precision_percent": 100 * precision,
            "recall_percent": 100 * recall,
            "f1_percent": 100 * f1,
        }
    return scores


def summarize_metrics(accuracy_m, completeness_m, precision_fractions, recall_fractions):
    """Summarize both directed means, their average and per-threshold percentages."""
    accuracy = float(accuracy_m)
    completeness = float(completeness_m)
    if not all(np.isfinite(value) and value >= 0 for value in (accuracy, completeness)):
        raise ValueError("Accuracy and completeness must be finite nonnegative distances")

    means = {
        "accuracy_m": accuracy,
        "completeness_m": completeness,
        "cd_m": 0.5 * accuracy + 0.5 * completeness,
    }
    scores = threshold_scores(precision_fractions, recall_fractions)
    flat = means.copy()
    for threshold, row in scores.items():
        for metric in ("precision", "recall", "f1"):
            flat[f"{metric}_{threshold}_percent"] = row[f"{metric}_percent"]

    return {**means, "scores": scores, "flat": flat}
