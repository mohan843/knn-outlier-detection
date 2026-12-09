"""Detect local outliers with average distance to k nearest neighbors."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Sequence


def euclidean(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("points must have equal dimensions")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def knn_scores(points: Sequence[Sequence[float]], k: int = 3) -> list[float]:
    if len(points) < 2 or not 1 <= k < len(points):
        raise ValueError("k must be at least 1 and smaller than the number of points")
    if not points or any(len(point) != len(points[0]) or not point for point in points):
        raise ValueError("points must be non-empty and have equal dimensions")
    scores = []
    for index, point in enumerate(points):
        distances = sorted(euclidean(point, other) for other_index, other in enumerate(points) if other_index != index)
        scores.append(sum(distances[:k]) / k)
    return scores


def outlier_labels(scores: Sequence[float], contamination: float = 0.1) -> list[bool]:
    if not scores or not 0 < contamination < 1:
        raise ValueError("scores must be non-empty and contamination must be between 0 and 1")
    count = max(1, math.ceil(len(scores) * contamination))
    threshold = sorted(scores, reverse=True)[count - 1]
    return [score >= threshold for score in scores]


def load_csv(path: str | Path) -> tuple[list[str], list[list[float]]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"id", "x", "y"}.issubset(rows[0]):
        raise ValueError("CSV must contain id, x, and y columns")
    return [row["id"] for row in rows], [[float(row["x"]), float(row["y"])] for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path); parser.add_argument("--k", type=int, default=3); parser.add_argument("--contamination", type=float, default=0.2)
    args = parser.parse_args()
    identifiers, points = load_csv(args.input)
    scores = knn_scores(points, args.k)
    labels = outlier_labels(scores, args.contamination)
    print(f"k={args.k} | contamination={args.contamination:.0%}")
    for identifier, score, is_outlier in zip(identifiers, scores, labels): print(f"  {identifier}: score={score:.4f}, outlier={'yes' if is_outlier else 'no'}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
