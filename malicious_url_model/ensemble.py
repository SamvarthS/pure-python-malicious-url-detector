# Ensemble supporter that was never used lol

from __future__ import annotations

import json
from pathlib import Path

from .features import FEATURE_NAMES, FEATURE_SCHEMA_NAME, FEATURE_SCHEMA_VERSION
from .model import PurePythonXGBoostClassifier


class WeightedEnsembleClassifier:
    # Average probabilities

    def __init__(
        self,
        models: list[PurePythonXGBoostClassifier],
        weights: list[float],
        decision_threshold: float = 0.5,
    ) -> None:
        if not models:
            raise ValueError("At least one model is required for an ensemble.")
        if len(models) != len(weights):
            raise ValueError("The number of models must match the number of weights.")
        if any(weight < 0.0 for weight in weights):
            raise ValueError("Ensemble weights must be non-negative.")

        total_weight = sum(weights)
        if total_weight <= 0.0:
            raise ValueError("At least one ensemble weight must be greater than 0.")

        self.models = models
        self.weights = [weight / total_weight for weight in weights]
        self.decision_threshold = decision_threshold
        self.feature_names = tuple(models[0].feature_names or FEATURE_NAMES)
        self.feature_schema_name = getattr(models[0], "feature_schema_name", FEATURE_SCHEMA_NAME)
        self.feature_schema_version = getattr(models[0], "feature_schema_version", FEATURE_SCHEMA_VERSION)
        self.model_type = "weighted_ensemble"

        for model in models[1:]:
            if tuple(model.feature_names) != self.feature_names:
                raise ValueError("All ensemble models must use the same feature schema.")
            if getattr(model, "feature_schema_name", FEATURE_SCHEMA_NAME) != self.feature_schema_name:
                raise ValueError("All ensemble models must use the same feature schema name.")
            if getattr(model, "feature_schema_version", FEATURE_SCHEMA_VERSION) != self.feature_schema_version:
                raise ValueError("All ensemble models must use the same feature schema version.")

    def predict_proba(self, rows: list[list[float]]) -> list[float]:
        probabilities = [0.0 for _ in rows]
        for weight, model in zip(self.weights, self.models):
            model_probabilities = model.predict_proba(rows)
            for index, value in enumerate(model_probabilities):
                probabilities[index] += weight * value
        return probabilities

    def predict(self, rows: list[list[float]], threshold: float | None = None) -> list[int]:
        threshold = self.decision_threshold if threshold is None else threshold
        return [1 if probability >= threshold else 0 for probability in self.predict_proba(rows)]

    def to_payload(self) -> dict:
        return {
            "model_type": self.model_type,
            "decision_threshold": self.decision_threshold,
            "feature_names": list(self.feature_names),
            "feature_schema_name": self.feature_schema_name,
            "feature_schema_version": self.feature_schema_version,
            "weights": self.weights,
            "models": [model.to_payload() for model in self.models],
        }

    def save_model(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_payload(), indent=2), encoding="utf-8")

    @classmethod
    def from_payload(cls, payload: dict) -> "WeightedEnsembleClassifier":
        models = [PurePythonXGBoostClassifier.from_payload(model_payload) for model_payload in payload["models"]]
        ensemble = cls(
            models=models,
            weights=[float(weight) for weight in payload["weights"]],
            decision_threshold=float(payload["decision_threshold"]),
        )
        ensemble.feature_names = tuple(payload.get("feature_names", list(ensemble.feature_names)))
        ensemble.feature_schema_name = payload.get("feature_schema_name", ensemble.feature_schema_name)
        ensemble.feature_schema_version = payload.get("feature_schema_version", ensemble.feature_schema_version)
        return ensemble
