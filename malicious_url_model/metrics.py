# Evaluation metrics for model

from __future__ import annotations


def confusion_counts(y_true: list[int], y_pred: list[int]) -> dict[str, int]:
    true_positive = sum(expected == 1 and predicted == 1 for expected, predicted in zip(y_true, y_pred))
    true_negative = sum(expected == 0 and predicted == 0 for expected, predicted in zip(y_true, y_pred))
    false_positive = sum(expected == 0 and predicted == 1 for expected, predicted in zip(y_true, y_pred))
    false_negative = sum(expected == 1 and predicted == 0 for expected, predicted in zip(y_true, y_pred))
    return {
        "tp": true_positive,
        "tn": true_negative,
        "fp": false_positive,
        "fn": false_negative,
    }


def accuracy_score(y_true: list[int], y_pred: list[int]) -> float:
    matches = sum(expected == predicted for expected, predicted in zip(y_true, y_pred))
    return matches / len(y_true) if y_true else 0.0


def precision_score(y_true: list[int], y_pred: list[int]) -> float:
    true_positive = sum(expected == 1 and predicted == 1 for expected, predicted in zip(y_true, y_pred))
    predicted_positive = sum(predicted == 1 for predicted in y_pred)
    return true_positive / predicted_positive if predicted_positive else 0.0


def recall_score(y_true: list[int], y_pred: list[int]) -> float:
    true_positive = sum(expected == 1 and predicted == 1 for expected, predicted in zip(y_true, y_pred))
    actual_positive = sum(expected == 1 for expected in y_true)
    return true_positive / actual_positive if actual_positive else 0.0


def specificity_score(y_true: list[int], y_pred: list[int]) -> float:
    counts = confusion_counts(y_true, y_pred)
    denominator = counts["tn"] + counts["fp"]
    return counts["tn"] / denominator if denominator else 0.0


def fbeta_score(y_true: list[int], y_pred: list[int], beta: float = 1.0) -> float:
    if beta <= 0.0:
        raise ValueError("beta must be greater than 0.")

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    beta_squared = beta * beta
    denominator = (beta_squared * precision) + recall
    return ((1.0 + beta_squared) * precision * recall) / denominator if denominator else 0.0


def f1_score(y_true: list[int], y_pred: list[int]) -> float:
    return fbeta_score(y_true, y_pred, beta=1.0)


def find_best_threshold(
    y_true: list[int],
    probabilities: list[float],
    beta: float = 2.0,
    min_threshold: float = 0.10,
    max_threshold: float = 0.90,
    step: float = 0.01,
) -> tuple[float, dict[str, float]]:
    # Threshold selection by maximum F1 score
    if len(y_true) != len(probabilities):
        raise ValueError("Labels and probabilities must have the same length.")
    if not y_true:
        raise ValueError("Cannot tune threshold on an empty dataset.")

    candidate_count = int(round((max_threshold - min_threshold) / step)) + 1
    best_threshold = 0.5
    best_score = -1.0
    best_recall = -1.0
    best_precision = -1.0

    for index in range(candidate_count):
        threshold = min_threshold + (index * step)
        predictions = [1 if probability >= threshold else 0 for probability in probabilities]
        score = fbeta_score(y_true, predictions, beta=beta)
        recall = recall_score(y_true, predictions)
        precision = precision_score(y_true, predictions)

        if (
            score > best_score
            or (score == best_score and recall > best_recall)
            or (score == best_score and recall == best_recall and precision > best_precision)
        ):
            best_threshold = threshold
            best_score = score
            best_recall = recall
            best_precision = precision

    return best_threshold, {
        "fbeta": best_score,
        "recall": best_recall,
        "precision": best_precision,
    }


def classification_report(y_true: list[int], y_pred: list[int]) -> dict[str, float | int]:
    counts = confusion_counts(y_true, y_pred)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    specificity = specificity_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "support": len(y_true),
        "tp": counts["tp"],
        "tn": counts["tn"],
        "fp": counts["fp"],
        "fn": counts["fn"],
    }
