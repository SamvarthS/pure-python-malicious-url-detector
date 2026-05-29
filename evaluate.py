# Evaluate model

from __future__ import annotations

import argparse
import json
from pathlib import Path

from malicious_url_model.dataset import load_url_dataset_sampled, resolve_default_datasets
from malicious_url_model.loader import load_saved_classifier
from malicious_url_model.metrics import classification_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a saved malicious URL model.")
    _, default_test = resolve_default_datasets()
    parser.add_argument("--model", required=True, help="Path to saved model JSON.")
    parser.add_argument(
        "--data",
        default=str(default_test) if default_test else None,
        help="Path to labeled CSV dataset. Defaults to the workspace test dataset when present.",
    )
    parser.add_argument("--threshold", type=float, help="Optional override for the saved model decision threshold.")
    parser.add_argument("--max-rows", type=int, default=5000, help="Maximum number of rows to evaluate.")
    parser.add_argument("--sample-rate", type=float, default=1.0, help="Optional row sampling rate in the range (0, 1].")
    parser.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    parser.add_argument("--report-out", help="Optional JSON path for saving the evaluation report.")
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if not args.data:
        raise SystemExit("Provide --data or place a default test dataset at malicious_url_model/data/test_dataset.csv.")
    if not 0.0 < args.sample_rate <= 1.0:
        raise SystemExit("sample_rate must be in the range (0, 1].")
    if args.threshold is not None and not 0.0 < args.threshold <= 1.0:
        raise SystemExit("threshold must be in the range (0, 1].")


def main() -> None:
    args = build_parser().parse_args()
    _validate_args(args)

    model = load_saved_classifier(args.model)
    rows, labels, _ = load_url_dataset_sampled(
        args.data,
        max_rows=args.max_rows,
        sample_rate=args.sample_rate,
        seed=args.seed,
        feature_names=model.feature_names,
    )
    probabilities = model.predict_proba(rows)
    threshold = model.decision_threshold if args.threshold is None else args.threshold
    predictions = [1 if probability >= threshold else 0 for probability in probabilities]
    report = classification_report(labels, predictions)

    print(f"Model: {Path(args.model)}")
    print(f"Dataset: {Path(args.data)}")
    print(f"Feature schema: {model.feature_schema_name} v{model.feature_schema_version}")
    print(f"Rows evaluated: {report['support']}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Accuracy:    {report['accuracy']:.3f}")
    print(f"Precision:   {report['precision']:.3f}")
    print(f"Recall:      {report['recall']:.3f}")
    print(f"Specificity: {report['specificity']:.3f}")
    print(f"F1 score:    {report['f1_score']:.3f}")
    print(f"TP: {report['tp']}  TN: {report['tn']}  FP: {report['fp']}  FN: {report['fn']}")

    if args.report_out:
        Path(args.report_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report to: {args.report_out}")


if __name__ == "__main__":
    main()
