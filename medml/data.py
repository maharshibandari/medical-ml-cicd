"""Load the bundled dataset and split it deterministically."""

import csv
import os
import random

FEATURES = [
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean",
    "compactness_mean", "concavity_mean", "concave_points_mean", "symmetry_mean",
    "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se", "smoothness_se",
    "compactness_se", "concavity_se", "concave_points_se", "symmetry_se",
    "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst", "smoothness_worst",
    "compactness_worst", "concavity_worst", "concave_points_worst", "symmetry_worst",
    "fractal_dimension_worst",
]

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "data", "wdbc.data")


def load(path=None):
    """Return a list of dicts: {"id", "features": [30 floats], "label": 0|1}."""
    path = path or DEFAULT_PATH
    rows = []
    with open(path, newline="") as fh:
        for rec in csv.reader(fh):
            if not rec:
                continue
            values = [float(v) for v in rec[2:]]
            if len(values) != len(FEATURES):
                raise ValueError(f"row {rec[0]} has {len(values)} features, expected {len(FEATURES)}")
            rows.append({"id": rec[0], "features": values, "label": 1 if rec[1] == "M" else 0})
    return rows


def stratified_split(rows, test_fraction=0.2, seed=42):
    """Split by class so both sides keep the same malignant/benign ratio, deterministically."""
    rng = random.Random(seed)
    by_class = {0: [], 1: []}
    for row in rows:
        by_class[row["label"]].append(row)
    train, test = [], []
    for label, group in by_class.items():
        group = sorted(group, key=lambda r: r["id"])
        rng.shuffle(group)
        cut = int(round(len(group) * test_fraction))
        test.extend(group[:cut])
        train.extend(group[cut:])
    train.sort(key=lambda r: r["id"])
    test.sort(key=lambda r: r["id"])
    return train, test
