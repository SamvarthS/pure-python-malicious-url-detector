# dataset helpers
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Sequence

from .features import FEATURE_NAMES, extract_features


csv.field_size_limit(10_000_000)


DEFAULT_TRAIN_DATASET = Path("malicious_url_model/data/train_dataset.csv")
DEFAULT_TEST_DATASET = Path("malicious_url_model/data/test_dataset.csv")


def _resolve_columns(fieldnames: list[str] | None) -> tuple[str, str]:
    if not fieldnames:
        raise ValueError("CSV appears to be missing a header row.")

    lowered = {name.lower(): name for name in fieldnames}

    if "url" not in lowered:
        raise ValueError("CSV must contain a 'url' column.")

    for label_name in ("label", "target", "class"):
        if label_name in lowered:
            return lowered["url"], lowered[label_name]

    raise ValueError("CSV must contain a label column named 'label', 'target', or 'class'.")


def load_url_dataset(
    csv_path: str | Path,
    feature_names: Sequence[str] | None = None,
) -> tuple[list[list[float]], list[int], list[str]]:
    # Load URL rows with columns for url and label.
    return load_url_dataset_sampled(csv_path, feature_names=feature_names)


def load_url_dataset_sampled(
    csv_path: str | Path,
    max_rows: int | None = None,
    sample_rate: float = 1.0,
    seed: int = 42,
    feature_names: Sequence[str] | None = None,
) -> tuple[list[list[float]], list[int], list[str]]:

    rng = random.Random(seed)
    selected_feature_names = list(feature_names or FEATURE_NAMES)
    sampled_rows: list[tuple[str, int]] = []
    accepted_count = 0

    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        url_column, label_column = _resolve_columns(reader.fieldnames)

        for row in reader:
            if sample_rate < 1.0 and rng.random() > sample_rate:
                continue

            url = row[url_column].strip()
            label = int(row[label_column])
            accepted_count += 1

            if max_rows is None:
                sampled_rows.append((url, label))
                continue

            if len(sampled_rows) < max_rows:
                sampled_rows.append((url, label))
                continue

            replacement_index = rng.randrange(accepted_count)
            if replacement_index < max_rows:
                sampled_rows[replacement_index] = (url, label)

    if max_rows is not None:
        sampled_rows.sort(key=lambda _: rng.random())

    urls = [url for url, _ in sampled_rows]
    labels = [label for _, label in sampled_rows]
    features = [
        extract_features(url, feature_names=selected_feature_names)
        for url in urls
    ]

    if not features:
        raise ValueError("Dataset is empty.")

    return features, labels, urls


def train_test_split(
    rows: list[list[float]],
    labels: list[int],
    test_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[list[list[float]], list[int], list[list[float]], list[int]]:
    # Shuffe and split dataset
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)

    test_size = max(1, int(len(rows) * test_ratio))
    test_indices = set(indices[:test_size])

    train_rows: list[list[float]] = []
    train_labels: list[int] = []
    test_rows: list[list[float]] = []
    test_labels: list[int] = []

    for index, row in enumerate(rows):
        if index in test_indices:
            test_rows.append(row)
            test_labels.append(labels[index])
        else:
            train_rows.append(row)
            train_labels.append(labels[index])

    return train_rows, train_labels, test_rows, test_labels


def resolve_default_datasets() -> tuple[Path | None, Path | None]:
    train_path = DEFAULT_TRAIN_DATASET if DEFAULT_TRAIN_DATASET.exists() else None
    test_path = DEFAULT_TEST_DATASET if DEFAULT_TEST_DATASET.exists() else None
    return train_path, test_path
