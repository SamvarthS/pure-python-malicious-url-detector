# Gradient Boosted Tree inspired by XGBoost implemented in pure python

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random

from .features import FEATURE_NAMES, FEATURE_SCHEMA_NAME, FEATURE_SCHEMA_VERSION
from .metrics import find_best_threshold


def _sigmoid(value: float) -> float:
    if value >= 0:
        exponent = math.exp(-value)
        return 1.0 / (1.0 + exponent)
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


@dataclass
class TreeNode:
    is_leaf: bool
    weight: float | None = None
    feature_index: int | None = None
    threshold: float | None = None
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None

    def predict_row(self, row: list[float]) -> float:
        if self.is_leaf:
            return float(self.weight or 0.0)
        if row[self.feature_index] <= self.threshold:
            return self.left.predict_row(row)
        return self.right.predict_row(row)

    def to_dict(self) -> dict:
        payload = {"is_leaf": self.is_leaf}
        if self.is_leaf:
            payload["weight"] = self.weight
        else:
            payload["feature_index"] = self.feature_index
            payload["threshold"] = self.threshold
            payload["left"] = self.left.to_dict()
            payload["right"] = self.right.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> "TreeNode":
        if payload["is_leaf"]:
            return cls(is_leaf=True, weight=float(payload["weight"]))
        return cls(
            is_leaf=False,
            feature_index=int(payload["feature_index"]),
            threshold=float(payload["threshold"]),
            left=cls.from_dict(payload["left"]),
            right=cls.from_dict(payload["right"]),
        )


@dataclass
class SplitCandidate:
    feature_index: int
    threshold: float
    gain: float
    left_indices: list[int]
    right_indices: list[int]


class PurePythonXGBoostClassifier:
    # Binary classifier using second order boosting

    def __init__(
        self,
        n_estimators: int = 25,
        learning_rate: float = 0.2,
        max_depth: int = 3,
        min_samples_split: int = 4,
        reg_lambda: float = 1.0,
        gamma: float = 0.0,
        max_bins: int = 16,
        min_leaf_samples: int = 4,
        min_child_weight: float = 1.0,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        positive_class_weight: float | None = None,
        decision_threshold: float = 0.5,
        feature_names: tuple[str, ...] | list[str] | None = None,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.max_bins = max_bins
        self.min_leaf_samples = min_leaf_samples
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.positive_class_weight = positive_class_weight
        self.decision_threshold = decision_threshold
        self.feature_names = tuple(feature_names or FEATURE_NAMES)
        self.feature_schema_name = FEATURE_SCHEMA_NAME
        self.feature_schema_version = FEATURE_SCHEMA_VERSION
        self.random_state = random_state
        self.base_score = 0.0
        self.trees: list[TreeNode] = []

    def get_params(self) -> dict[str, object]:
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "reg_lambda": self.reg_lambda,
            "gamma": self.gamma,
            "max_bins": self.max_bins,
            "min_leaf_samples": self.min_leaf_samples,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "positive_class_weight": self.positive_class_weight,
            "decision_threshold": self.decision_threshold,
            "feature_names": list(self.feature_names),
            "random_state": self.random_state,
        }

    def fit(self, rows: list[list[float]], labels: list[int]) -> None:
        if not rows:
            raise ValueError("Training rows are empty.")
        if len(rows) != len(labels):
            raise ValueError("Rows and labels must have the same length.")
        self._validate_rows(rows)

        positive_rate = min(max(sum(labels) / len(labels), 1e-6), 1.0 - 1e-6)
        self.base_score = math.log(positive_rate / (1.0 - positive_rate))
        if self.positive_class_weight is None:
            positive_count = sum(labels)
            negative_count = len(labels) - positive_count
            if positive_count == 0:
                self.positive_class_weight = 1.0
            else:
                imbalance_weight = negative_count / positive_count
                self.positive_class_weight = max(1.0, imbalance_weight)

        predictions = [self.base_score for _ in rows]
        self.trees = []

        rng = random.Random(self.random_state)
        feature_count = len(rows[0])

        for _ in range(self.n_estimators):
            gradients = []
            hessians = []
            for prediction, label in zip(predictions, labels):
                probability = _sigmoid(prediction)
                sample_weight = self.positive_class_weight if label == 1 else 1.0
                gradients.append((probability - label) * sample_weight)
                hessians.append(max(probability * (1.0 - probability) * sample_weight, 1e-6))

            indices = self._sample_row_indices(len(rows), rng)
            feature_indices = self._sample_feature_indices(feature_count, rng)
            tree = self._build_tree(
                rows,
                gradients,
                hessians,
                indices,
                feature_indices,
                depth=0,
            )
            self.trees.append(tree)

            for index, row in enumerate(rows):
                predictions[index] += self.learning_rate * tree.predict_row(row)

    def predict_proba(self, rows: list[list[float]]) -> list[float]:
        self._validate_rows(rows)
        raw_scores = [self.base_score for _ in rows]
        for tree in self.trees:
            for index, row in enumerate(rows):
                raw_scores[index] += self.learning_rate * tree.predict_row(row)
        return [_sigmoid(score) for score in raw_scores]

    def predict(self, rows: list[list[float]], threshold: float | None = None) -> list[int]:
        threshold = self.decision_threshold if threshold is None else threshold
        return [1 if probability >= threshold else 0 for probability in self.predict_proba(rows)]

    def tune_decision_threshold(
        self,
        rows: list[list[float]],
        labels: list[int],
        beta: float = 2.0,
    ) -> float:
        probabilities = self.predict_proba(rows)
        best_threshold, _ = find_best_threshold(labels, probabilities, beta=beta)
        self.decision_threshold = best_threshold
        return best_threshold

    def save_model(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_payload(), indent=2), encoding="utf-8")

    @classmethod
    def load_model(cls, path: str | Path) -> "PurePythonXGBoostClassifier":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_payload(payload)

    def to_payload(self) -> dict:
        return {
            "model_type": "pure_python_xgboost",
            "params": self.get_params(),
            "feature_schema_name": self.feature_schema_name,
            "feature_schema_version": self.feature_schema_version,
            "base_score": self.base_score,
            "trees": [tree.to_dict() for tree in self.trees],
        }

    @classmethod
    def from_payload(cls, payload: dict) -> "PurePythonXGBoostClassifier":
        params = payload["params"]
        model = cls(**params)
        model.feature_schema_name = payload.get("feature_schema_name", FEATURE_SCHEMA_NAME)
        model.feature_schema_version = payload.get("feature_schema_version", FEATURE_SCHEMA_VERSION)
        model.base_score = float(payload["base_score"])
        model.trees = [TreeNode.from_dict(tree_payload) for tree_payload in payload["trees"]]
        return model

    def _build_tree(
        self,
        rows: list[list[float]],
        gradients: list[float],
        hessians: list[float],
        indices: list[int],
        feature_indices: list[int],
        depth: int,
    ) -> TreeNode:
        gradient_sum = sum(gradients[index] for index in indices)
        hessian_sum = sum(hessians[index] for index in indices)

        if (
            depth >= self.max_depth
            or len(indices) < self.min_samples_split
            or len(indices) < self.min_leaf_samples * 2
            or len(indices) <= 1
        ):
            return TreeNode(is_leaf=True, weight=self._leaf_weight(gradient_sum, hessian_sum))

        best = self._best_split(
            rows,
            gradients,
            hessians,
            indices,
            feature_indices,
            gradient_sum,
            hessian_sum,
        )
        if best is None or best.gain <= 0.0:
            return TreeNode(is_leaf=True, weight=self._leaf_weight(gradient_sum, hessian_sum))

        return TreeNode(
            is_leaf=False,
            feature_index=best.feature_index,
            threshold=best.threshold,
            left=self._build_tree(rows, gradients, hessians, best.left_indices, feature_indices, depth + 1),
            right=self._build_tree(rows, gradients, hessians, best.right_indices, feature_indices, depth + 1),
        )

    def _best_split(
        self,
        rows: list[list[float]],
        gradients: list[float],
        hessians: list[float],
        indices: list[int],
        feature_indices: list[int],
        total_gradient: float,
        total_hessian: float,
    ) -> SplitCandidate | None:
        best_split: SplitCandidate | None = None

        for feature_index in feature_indices:
            candidate = self._best_split_for_feature(
                rows,
                gradients,
                hessians,
                indices,
                feature_index,
                total_gradient,
                total_hessian,
            )
            if candidate is None:
                continue
            if best_split is None or candidate.gain > best_split.gain:
                best_split = candidate

        return best_split

    def _best_split_for_feature(
        self,
        rows: list[list[float]],
        gradients: list[float],
        hessians: list[float],
        indices: list[int],
        feature_index: int,
        total_gradient: float,
        total_hessian: float,
    ) -> SplitCandidate | None:
        ordered = sorted((rows[index][feature_index], index) for index in indices)
        if len(ordered) < self.min_leaf_samples * 2:
            return None

        candidate_positions: set[int] | None = None
        if self.max_bins and len(ordered) > self.max_bins:
            stride = max(1, len(ordered) // self.max_bins)
            candidate_positions = set(range(stride - 1, len(ordered) - 1, stride))
            candidate_positions.add(len(ordered) - 2)

        left_gradient = 0.0
        left_hessian = 0.0
        best_threshold = None
        best_gain = 0.0
        best_position = None

        for position in range(len(ordered) - 1):
            current_value, row_index = ordered[position]
            next_value, _ = ordered[position + 1]
            left_gradient += gradients[row_index]
            left_hessian += hessians[row_index]
            left_count = position + 1
            right_count = len(ordered) - left_count

            if candidate_positions is not None and position not in candidate_positions:
                continue
            if current_value == next_value:
                continue
            if left_count < self.min_leaf_samples or right_count < self.min_leaf_samples:
                continue

            right_gradient = total_gradient - left_gradient
            right_hessian = total_hessian - left_hessian

            if left_hessian < self.min_child_weight or right_hessian < self.min_child_weight:
                continue

            threshold = (current_value + next_value) / 2.0
            gain = self._split_gain(
                total_gradient,
                total_hessian,
                left_gradient,
                left_hessian,
                right_gradient,
                right_hessian,
            )
            if gain > best_gain:
                best_gain = gain
                best_threshold = threshold
                best_position = left_count

        if best_position is None or best_threshold is None:
            return None

        left_indices = [index for _, index in ordered[:best_position]]
        right_indices = [index for _, index in ordered[best_position:]]
        return SplitCandidate(
            feature_index=feature_index,
            threshold=best_threshold,
            gain=best_gain,
            left_indices=left_indices,
            right_indices=right_indices,
        )

    def _sample_row_indices(self, row_count: int, rng: random.Random) -> list[int]:
        if self.subsample >= 1.0:
            return list(range(row_count))
        sample_size = max(2, int(row_count * self.subsample))
        return rng.sample(range(row_count), sample_size)

    def _sample_feature_indices(self, feature_count: int, rng: random.Random) -> list[int]:
        if self.colsample_bytree >= 1.0:
            return list(range(feature_count))
        sample_size = max(1, int(feature_count * self.colsample_bytree))
        sampled = rng.sample(range(feature_count), sample_size)
        return sorted(sampled)

    def _leaf_weight(self, gradient_sum: float, hessian_sum: float) -> float:
        return -gradient_sum / (hessian_sum + self.reg_lambda)

    def _split_gain(
        self,
        total_gradient: float,
        total_hessian: float,
        left_gradient: float,
        left_hessian: float,
        right_gradient: float,
        right_hessian: float,
    ) -> float:
        parent_score = (total_gradient ** 2) / (total_hessian + self.reg_lambda)
        left_score = (left_gradient ** 2) / (left_hessian + self.reg_lambda)
        right_score = (right_gradient ** 2) / (right_hessian + self.reg_lambda)
        return 0.5 * (left_score + right_score - parent_score) - self.gamma

    def _validate_rows(self, rows: list[list[float]]) -> None:
        expected_count = len(self.feature_names)
        for row in rows:
            if len(row) != expected_count:
                raise ValueError(
                    f"Expected {expected_count} features based on the saved URL-only schema, got {len(row)}."
                )
