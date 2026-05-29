# load classifier JSONs

from __future__ import annotations

import json
from pathlib import Path

from .ensemble import WeightedEnsembleClassifier
from .model import PurePythonXGBoostClassifier


def classifier_from_payload(payload: dict):
    model_type = payload.get("model_type")
    if model_type == "weighted_ensemble":
        return WeightedEnsembleClassifier.from_payload(payload)
    return PurePythonXGBoostClassifier.from_payload(payload)


def load_saved_classifier(path: str | Path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return classifier_from_payload(payload)
