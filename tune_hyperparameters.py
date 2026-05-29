# Hyperparameter tuner for the model 

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import random

from malicious_url_model.dataset import load_url_dataset_sampled, resolve_default_datasets, train_test_split
from malicious_url_model.features import FEATURE_NAMES, FEATURE_SCHEMA_NAME, FEATURE_SCHEMA_VERSION
from malicious_url_model.metrics import classification_report
from malicious_url_model.model import PurePythonXGBoostClassifier


BASELINE_PARAMS: dict[str, float | int] = {
    "n_estimators": 45,
    "learning_rate": 0.12,
    "max_depth": 4,
    "min_leaf_samples": 4,
    "min_child_weight": 1.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "class_weight_multiplier": 1.0,
    "threshold_beta": 2.0,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tune hyperparameters for the pure-Python malicious URL classifier.")
    parser.add_argument("--data", help="Single CSV dataset with url,label columns.")
    parser.add_argument("--train-data", help="Training CSV path.")
    parser.add_argument("--test-data", help="Test CSV path.")
    parser.add_argument("--search-mode", choices=("focused", "broad"), default="focused", help="Use a focused search around the current baseline or a broader sweep.")
    parser.add_argument("--metric", choices=("f1_score", "recall", "precision", "accuracy"), default="f1_score")
    parser.add_argument("--model-out", default="model_tuned.json", help="Path for the best tuned model.")
    parser.add_argument("--results-out", default="tuning_results.json", help="Path for saving full tuning results.")
    parser.add_argument("--max-trials", type=int, default=12, help="Maximum number of hyperparameter combinations to evaluate.")
    parser.add_argument("--validation-ratio", type=float, default=0.20, help="Validation fraction taken from the sampled training rows.")
    parser.add_argument("--threshold-beta", type=float, default=2.0, help="Recall emphasis used while tuning the decision threshold.")
    parser.add_argument("--max-train-rows", type=int, default=16000, help="Training sample size used during the search phase.")
    parser.add_argument("--max-test-rows", type=int, default=3000, help="Test sample size reserved during the search phase when an explicit test file is present.")
    parser.add_argument("--final-train-rows", type=int, default=28000, help="Training sample size used when fitting the final best model.")
    parser.add_argument("--final-test-rows", type=int, default=5000, help="Test sample size used for the final best model report.")
    parser.add_argument("--train-sample-rate", type=float, default=1.0)
    parser.add_argument("--test-sample-rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if not args.data and not args.train_data:
        raise SystemExit("Provide --data or --train-data. A default train dataset was not found.")
    if args.data and args.train_data:
        raise SystemExit("Use either --data or --train-data/--test-data, not both.")
    if not 0.0 < args.validation_ratio < 1.0:
        raise SystemExit("validation_ratio must be in the range (0, 1).")
    if not 0.0 < args.threshold_beta:
        raise SystemExit("threshold_beta must be greater than 0.")
    if args.max_trials < 1:
        raise SystemExit("max_trials must be at least 1.")
    for name in ("train_sample_rate", "test_sample_rate"):
        value = getattr(args, name)
        if not 0.0 < value <= 1.0:
            raise SystemExit(f"{name} must be in the range (0, 1].")


def _load_split(
    data: str | None,
    train_data: str | None,
    test_data: str | None,
    max_train_rows: int,
    max_test_rows: int,
    train_sample_rate: float,
    test_sample_rate: float,
    seed: int,
) -> tuple[list[list[float]], list[int], list[list[float]], list[int], str]:
    if data:
        rows, labels, _ = load_url_dataset_sampled(
            data,
            max_rows=max_train_rows,
            sample_rate=train_sample_rate,
            seed=seed,
            feature_names=FEATURE_NAMES,
        )
        train_rows, train_labels, test_rows, test_labels = train_test_split(
            rows,
            labels,
            test_ratio=0.25,
            seed=seed,
        )
        return train_rows, train_labels, test_rows, test_labels, f"single dataset split from {Path(data)}"

    train_rows, train_labels, _ = load_url_dataset_sampled(
        train_data,
        max_rows=max_train_rows,
        sample_rate=train_sample_rate,
        seed=seed,
        feature_names=FEATURE_NAMES,
    )
    if test_data:
        test_rows, test_labels, _ = load_url_dataset_sampled(
            test_data,
            max_rows=max_test_rows,
            sample_rate=test_sample_rate,
            seed=seed + 1,
            feature_names=FEATURE_NAMES,
        )
        return train_rows, train_labels, test_rows, test_labels, f"explicit train/test datasets: {Path(train_data)} and {Path(test_data)}"

    train_rows, train_labels, test_rows, test_labels = train_test_split(
        train_rows,
        train_labels,
        test_ratio=0.25,
        seed=seed,
    )
    return train_rows, train_labels, test_rows, test_labels, f"single training dataset with internal split: {Path(train_data)}"


def _load_training_rows(
    data: str | None,
    train_data: str | None,
    max_train_rows: int,
    train_sample_rate: float,
    seed: int,
) -> tuple[list[list[float]], list[int], str]:
    if data:
        rows, labels, _ = load_url_dataset_sampled(
            data,
            max_rows=max_train_rows,
            sample_rate=train_sample_rate,
            seed=seed,
            feature_names=FEATURE_NAMES,
        )
        train_rows, train_labels, _, _ = train_test_split(
            rows,
            labels,
            test_ratio=0.25,
            seed=seed,
        )
        return train_rows, train_labels, f"single dataset split from {Path(data)}"

    train_rows, train_labels, _ = load_url_dataset_sampled(
        train_data,
        max_rows=max_train_rows,
        sample_rate=train_sample_rate,
        seed=seed,
        feature_names=FEATURE_NAMES,
    )
    return train_rows, train_labels, f"training dataset from {Path(train_data)}"


def _split_training_and_validation(
    train_rows: list[list[float]],
    train_labels: list[int],
    validation_ratio: float,
    seed: int,
) -> tuple[list[list[float]], list[int], list[list[float]], list[int]]:
    fit_rows, fit_labels, validation_rows, validation_labels = train_test_split(
        train_rows,
        train_labels,
        test_ratio=validation_ratio,
        seed=seed,
    )
    return fit_rows, fit_labels, validation_rows, validation_labels


def _auto_positive_weight(labels: list[int]) -> float:
    positive_count = sum(labels)
    negative_count = len(labels) - positive_count
    if positive_count == 0:
        return 1.0
    return max(1.0, negative_count / positive_count)


def _search_space(search_mode: str) -> list[dict[str, float | int]]:
    if search_mode == "focused":
        values = product(
            (40, 45, 50),
            (0.10, 0.12, 0.14),
            (4,),
            (4, 6),
            (0.9, 1.0, 1.1),
            (0.8, 0.9, 1.0),
            (0.8, 0.9),
            (0.9, 1.0, 1.1),
            (1.75, 2.0, 2.25),
        )
    else:
        values = product(
            (35, 45, 60),
            (0.08, 0.12, 0.16),
            (3, 4),
            (4, 8),
            (0.75, 1.0),
            (0.8, 1.0),
            (0.8, 1.0),
            (1.0, 1.25, 1.5),
            (1.5, 2.0, 2.5),
        )
    space: list[dict[str, float | int]] = []
    for (
        n_estimators,
        learning_rate,
        max_depth,
        min_leaf_samples,
        min_child_weight,
        subsample,
        colsample_bytree,
        class_weight_multiplier,
        threshold_beta,
    ) in values:
        space.append(
            {
                "n_estimators": n_estimators,
                "learning_rate": learning_rate,
                "max_depth": max_depth,
                "min_leaf_samples": min_leaf_samples,
                "min_child_weight": min_child_weight,
                "subsample": subsample,
                "colsample_bytree": colsample_bytree,
                "class_weight_multiplier": class_weight_multiplier,
                "threshold_beta": threshold_beta,
            }
        )
    return space


def _candidate_distance(candidate: dict[str, float | int], baseline: dict[str, float | int]) -> float:
    score = 0.0
    for key, baseline_value in baseline.items():
        candidate_value = candidate[key]
        if isinstance(baseline_value, float):
            score += abs(float(candidate_value) - baseline_value)
        else:
            score += abs(int(candidate_value) - baseline_value)
    return score


def _choose_trials(
    space: list[dict[str, float | int]],
    max_trials: int,
    seed: int,
    search_mode: str,
) -> list[dict[str, float | int]]:
    baseline = BASELINE_PARAMS
    remaining = [candidate for candidate in space if candidate != baseline]
    if max_trials == 1:
        return [baseline]

    rng = random.Random(seed)
    sample_size = min(max_trials - 1, len(remaining))
    if search_mode == "focused":
        buckets: dict[float, list[dict[str, float | int]]] = {}
        for candidate in remaining:
            distance = _candidate_distance(candidate, baseline)
            buckets.setdefault(distance, []).append(candidate)

        chosen: list[dict[str, float | int]] = []
        for distance in sorted(buckets):
            bucket = buckets[distance]
            rng.shuffle(bucket)
            for candidate in bucket:
                chosen.append(candidate)
                if len(chosen) >= sample_size:
                    break
            if len(chosen) >= sample_size:
                break
    else:
        chosen = rng.sample(remaining, sample_size)
    return [baseline, *chosen]


def _fit_and_score(
    params: dict[str, float | int],
    fit_rows: list[list[float]],
    fit_labels: list[int],
    validation_rows: list[list[float]],
    validation_labels: list[int],
    seed: int,
) -> dict[str, object]:
    base_weight = _auto_positive_weight(fit_labels)
    positive_class_weight = base_weight * float(params["class_weight_multiplier"])
    model = PurePythonXGBoostClassifier(
        n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        max_depth=int(params["max_depth"]),
        min_samples_split=max(8, int(params["min_leaf_samples"]) * 2),
        min_leaf_samples=int(params["min_leaf_samples"]),
        min_child_weight=float(params["min_child_weight"]),
        reg_lambda=1.0,
        gamma=0.0,
        max_bins=8,
        subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        positive_class_weight=positive_class_weight,
        feature_names=FEATURE_NAMES,
        random_state=seed,
    )
    model.fit(fit_rows, fit_labels)
    model.tune_decision_threshold(validation_rows, validation_labels, beta=float(params["threshold_beta"]))
    validation_predictions = model.predict(validation_rows)
    validation_report = classification_report(validation_labels, validation_predictions)
    return {
        "params": {
            **params,
            "positive_class_weight": positive_class_weight,
        },
        "decision_threshold": model.decision_threshold,
        "validation_report": validation_report,
    }


def _trial_sort_key(result: dict[str, object], metric: str) -> tuple[float, float, float]:
    report = result["validation_report"]
    return (
        float(report[metric]),
        float(report["recall"]),
        float(report["f1_score"]),
    )


def main() -> None:
    args = build_parser().parse_args()
    default_train, default_test = resolve_default_datasets()
    if not args.data and not args.train_data:
        args.train_data = str(default_train) if default_train else None
    if not args.data and not args.test_data:
        args.test_data = str(default_test) if default_test else None
    _validate_args(args)

    train_rows, train_labels, dataset_mode = _load_training_rows(
        data=args.data,
        train_data=args.train_data,
        max_train_rows=args.max_train_rows,
        train_sample_rate=args.train_sample_rate,
        seed=args.seed,
    )
    fit_rows, fit_labels, validation_rows, validation_labels = _split_training_and_validation(
        train_rows,
        train_labels,
        validation_ratio=args.validation_ratio,
        seed=args.seed + 11,
    )

    trials = _choose_trials(_search_space(args.search_mode), args.max_trials, args.seed, args.search_mode)
    results: list[dict[str, object]] = []

    print(f"Tuning dataset mode: {dataset_mode}", flush=True)
    print(f"Feature schema: {FEATURE_SCHEMA_NAME} v{FEATURE_SCHEMA_VERSION} ({len(FEATURE_NAMES)} URL-only features)", flush=True)
    print(f"Search mode: {args.search_mode}", flush=True)
    print(f"Search metric: {args.metric}", flush=True)
    print(f"Search trials: {len(trials)}", flush=True)
    print(f"Tuning rows: {len(fit_rows)}", flush=True)
    print(f"Validation rows: {len(validation_rows)}", flush=True)

    for index, trial in enumerate(trials, start=1):
        result = _fit_and_score(
            trial,
            fit_rows,
            fit_labels,
            validation_rows,
            validation_labels,
            seed=args.seed + index,
        )
        report = result["validation_report"]
        print(
            f"Trial {index}/{len(trials)} "
            f"metric={report[args.metric]:.3f} "
            f"f1={report['f1_score']:.3f} "
            f"recall={report['recall']:.3f} "
            f"threshold={result['decision_threshold']:.2f}",
            flush=True,
        )
        results.append(result)

    best_result = max(results, key=lambda item: _trial_sort_key(item, args.metric))
    best_params = best_result["params"]

    final_train_rows, final_train_labels, final_test_rows, final_test_labels, final_dataset_mode = _load_split(
        data=args.data,
        train_data=args.train_data,
        test_data=args.test_data,
        max_train_rows=args.final_train_rows,
        max_test_rows=args.final_test_rows,
        train_sample_rate=args.train_sample_rate,
        test_sample_rate=args.test_sample_rate,
        seed=args.seed,
    )
    final_fit_rows, final_fit_labels, final_validation_rows, final_validation_labels = _split_training_and_validation(
        final_train_rows,
        final_train_labels,
        validation_ratio=args.validation_ratio,
        seed=args.seed + 23,
    )

    best_model = PurePythonXGBoostClassifier(
        n_estimators=int(best_params["n_estimators"]),
        learning_rate=float(best_params["learning_rate"]),
        max_depth=int(best_params["max_depth"]),
        min_samples_split=max(8, int(best_params["min_leaf_samples"]) * 2),
        min_leaf_samples=int(best_params["min_leaf_samples"]),
        min_child_weight=float(best_params["min_child_weight"]),
        reg_lambda=1.0,
        gamma=0.0,
        max_bins=8,
        subsample=float(best_params["subsample"]),
        colsample_bytree=float(best_params["colsample_bytree"]),
        positive_class_weight=float(best_params["positive_class_weight"]),
        feature_names=FEATURE_NAMES,
        random_state=args.seed + 99,
    )
    best_model.fit(final_fit_rows, final_fit_labels)
    best_model.tune_decision_threshold(
        final_validation_rows,
        final_validation_labels,
        beta=float(best_params["threshold_beta"]),
    )
    final_predictions = best_model.predict(final_test_rows)
    final_report = classification_report(final_test_labels, final_predictions)
    best_model.save_model(args.model_out)

    payload = {
        "search_metric": args.metric,
        "search_mode": args.search_mode,
        "dataset_mode": dataset_mode,
        "feature_schema": {
            "name": FEATURE_SCHEMA_NAME,
            "version": FEATURE_SCHEMA_VERSION,
            "feature_count": len(FEATURE_NAMES),
        },
        "search_config": {
            "max_trials": args.max_trials,
            "max_train_rows": args.max_train_rows,
            "max_test_rows": args.max_test_rows,
            "final_train_rows": args.final_train_rows,
            "final_test_rows": args.final_test_rows,
            "validation_ratio": args.validation_ratio,
            "seed": args.seed,
        },
        "best_trial": best_result,
        "final_model": {
            "dataset_mode": final_dataset_mode,
            "model_path": args.model_out,
            "decision_threshold": best_model.decision_threshold,
            "report": final_report,
            "params": best_params,
        },
        "trials": results,
    }
    Path(args.results_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("Best validation params:", flush=True)
    print(json.dumps(best_params, indent=2), flush=True)
    print(f"Final model threshold: {best_model.decision_threshold:.2f}", flush=True)
    print(f"Final model F1: {final_report['f1_score']:.3f}", flush=True)
    print(f"Final model Recall: {final_report['recall']:.3f}", flush=True)
    print(f"Final model Precision: {final_report['precision']:.3f}", flush=True)
    print(f"Saved tuned model to: {args.model_out}", flush=True)
    print(f"Saved tuning results to: {args.results_out}", flush=True)


if __name__ == "__main__":
    main()
