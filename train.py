# training

from __future__ import annotations

import argparse
from pathlib import Path

from malicious_url_model.dataset import load_url_dataset_sampled, resolve_default_datasets, train_test_split
from malicious_url_model.features import FEATURE_NAMES, FEATURE_SCHEMA_NAME, FEATURE_SCHEMA_VERSION
from malicious_url_model.metrics import classification_report
from malicious_url_model.model import PurePythonXGBoostClassifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a pure-Python malicious URL classifier.")
    parser.add_argument("--data", help="Single CSV dataset with url,label columns.")
    parser.add_argument("--train-data", help="Training CSV path.")
    parser.add_argument("--test-data", help="Test CSV path.")
    parser.add_argument("--model-out", default="model.json", help="Where to save the trained model.")
    parser.add_argument("--n-estimators", type=int, default=45)
    parser.add_argument("--learning-rate", type=float, default=0.12)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--min-samples-split", type=int, default=8)
    parser.add_argument("--min-leaf-samples", type=int, default=4)
    parser.add_argument("--min-child-weight", type=float, default=1.0)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--gamma", type=float, default=0.0)
    parser.add_argument("--max-bins", type=int, default=8)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    parser.add_argument("--positive-class-weight", type=float, default=None, help="Extra loss weight for malicious URLs. Default auto-balances from training data.")
    parser.add_argument("--validation-ratio", type=float, default=0.15, help="Fraction of training rows held out to tune the decision threshold.")
    parser.add_argument("--threshold-beta", type=float, default=2.0, help="Recall emphasis used when tuning the classification threshold.")
    parser.add_argument("--test-ratio", type=float, default=0.25)
    parser.add_argument("--max-train-rows", type=int, default=20000)
    parser.add_argument("--max-test-rows", type=int, default=5000)
    parser.add_argument("--train-sample-rate", type=float, default=1.0)
    parser.add_argument("--test-sample-rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if not args.data and not args.train_data:
        raise SystemExit("Provide --data or --train-data. A default train dataset was not found.")
    if args.data and args.train_data:
        raise SystemExit("Use either --data or --train-data/--test-data, not both.")
    for name in ("train_sample_rate", "test_sample_rate", "subsample", "colsample_bytree"):
        value = getattr(args, name)
        if not 0.0 < value <= 1.0:
            raise SystemExit(f"{name} must be in the range (0, 1].")
    if not 0.0 <= args.validation_ratio < 1.0:
        raise SystemExit("validation_ratio must be in the range [0, 1).")
    if args.threshold_beta <= 0.0:
        raise SystemExit("threshold_beta must be greater than 0.")
    if args.positive_class_weight is not None and args.positive_class_weight <= 0.0:
        raise SystemExit("positive_class_weight must be greater than 0.")
    if args.min_leaf_samples < 1:
        raise SystemExit("min_leaf_samples must be at least 1.")
    if args.min_child_weight <= 0.0:
        raise SystemExit("min_child_weight must be greater than 0.")


def _load_explicit_split(args: argparse.Namespace) -> tuple[list[list[float]], list[int], list[list[float]], list[int]]:
    train_rows, train_labels, _ = load_url_dataset_sampled(
        args.train_data,
        max_rows=args.max_train_rows,
        sample_rate=args.train_sample_rate,
        seed=args.seed,
        feature_names=FEATURE_NAMES,
    )

    if args.test_data:
        test_rows, test_labels, _ = load_url_dataset_sampled(
            args.test_data,
            max_rows=args.max_test_rows,
            sample_rate=args.test_sample_rate,
            seed=args.seed + 1,
            feature_names=FEATURE_NAMES,
        )
        return train_rows, train_labels, test_rows, test_labels

    train_rows, train_labels, test_rows, test_labels = train_test_split(
        train_rows,
        train_labels,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    return train_rows, train_labels, test_rows, test_labels


def _split_training_and_validation(
    train_rows: list[list[float]],
    train_labels: list[int],
    validation_ratio: float,
    seed: int,
) -> tuple[list[list[float]], list[int], list[list[float]], list[int]]:
    if validation_ratio <= 0.0 or len(train_rows) < 20:
        return train_rows, train_labels, [], []

    fit_rows, fit_labels, validation_rows, validation_labels = train_test_split(
        train_rows,
        train_labels,
        test_ratio=validation_ratio,
        seed=seed,
    )

    if not validation_rows:
        return train_rows, train_labels, [], []
    return fit_rows, fit_labels, validation_rows, validation_labels


def main() -> None:
    args = build_parser().parse_args()
    default_train, default_test = resolve_default_datasets()
    if not args.data and not args.train_data:
        args.train_data = str(default_train) if default_train else None
    if not args.data and not args.test_data:
        args.test_data = str(default_test) if default_test else None
    _validate_args(args)

    if args.data:
        rows, labels, _ = load_url_dataset_sampled(
            args.data,
            max_rows=args.max_train_rows,
            sample_rate=args.train_sample_rate,
            seed=args.seed,
            feature_names=FEATURE_NAMES,
        )
        train_rows, train_labels, test_rows, test_labels = train_test_split(
            rows,
            labels,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        dataset_mode = f"single dataset split from {Path(args.data)}"
    else:
        train_rows, train_labels, test_rows, test_labels = _load_explicit_split(args)
        dataset_mode = f"explicit train/test datasets: {Path(args.train_data)} and {Path(args.test_data) if args.test_data else 'internal split'}"

    fit_rows, fit_labels, validation_rows, validation_labels = _split_training_and_validation(
        train_rows,
        train_labels,
        validation_ratio=args.validation_ratio,
        seed=args.seed + 7,
    )

    model = PurePythonXGBoostClassifier(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_leaf_samples=args.min_leaf_samples,
        min_child_weight=args.min_child_weight,
        reg_lambda=args.reg_lambda,
        gamma=args.gamma,
        max_bins=args.max_bins,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        positive_class_weight=args.positive_class_weight,
        feature_names=FEATURE_NAMES,
        random_state=args.seed,
    )
    model.fit(fit_rows, fit_labels)

    if validation_rows:
        model.tune_decision_threshold(validation_rows, validation_labels, beta=args.threshold_beta)

    predictions = model.predict(test_rows)
    report = classification_report(test_labels, predictions)

    model.save_model(args.model_out)

    print(f"Dataset mode: {dataset_mode}")
    print(f"Feature schema: {FEATURE_SCHEMA_NAME} v{FEATURE_SCHEMA_VERSION} ({len(FEATURE_NAMES)} URL-only features)")
    print(f"Boosting rounds: {args.n_estimators}")
    print(f"Training rows: {len(fit_rows)}")
    print(f"Validation rows: {len(validation_rows)}")
    print(f"Test rows: {len(test_rows)}")
    print(f"Positive class weight: {model.positive_class_weight:.3f}")
    print(f"Decision threshold: {model.decision_threshold:.2f}")
    print(f"Accuracy:    {report['accuracy']:.3f}")
    print(f"Precision:   {report['precision']:.3f}")
    print(f"Recall:      {report['recall']:.3f}")
    print(f"F1 score:    {report['f1_score']:.3f}")
    print(f"Specificity: {report['specificity']:.3f}")
    print(f"Saved model to: {args.model_out}")


if __name__ == "__main__":
    main()
