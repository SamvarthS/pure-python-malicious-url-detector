# Builds ensemble, never used lol cuz its bad

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from malicious_url_model.dataset import load_url_dataset_sampled, resolve_default_datasets, train_test_split
from malicious_url_model.ensemble import WeightedEnsembleClassifier
from malicious_url_model.features import FEATURE_NAMES, FEATURE_SCHEMA_NAME, FEATURE_SCHEMA_VERSION
from malicious_url_model.loader import load_saved_classifier
from malicious_url_model.metrics import classification_report
from malicious_url_model.model import PurePythonXGBoostClassifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a precision-oriented final ensemble model.")
    parser.add_argument("--reference-model", default="model_tuned_focused_real.json", help="Reference tuned model path.")
    parser.add_argument("--supporting-model", default="model_url_only_real.json", help="Supporting untuned model path.")
    parser.add_argument("--component-mode", choices=("existing", "retrain"), default="existing", help="Use the saved models directly or retrain fresh copies from their parameters on a common fit split.")
    parser.add_argument("--save-reference-as", default="model_final_tuned.json", help="Where to save the preserved tuned model copy.")
    parser.add_argument("--save-supporting-as", default="model_final_original_untuned.json", help="Where to save the preserved untuned model copy.")
    parser.add_argument("--model-out", default="model_final_precision_ensemble.json", help="Where to save the final ensemble model.")
    parser.add_argument("--report-out", default="evaluation_final_precision_ensemble.json", help="Where to save the final ensemble report.")
    parser.add_argument("--train-data", help="Training CSV path.")
    parser.add_argument("--test-data", help="Test CSV path.")
    parser.add_argument("--max-train-rows", type=int, default=32000, help="Training sample size used for the ensemble search.")
    parser.add_argument("--max-test-rows", type=int, default=5000, help="Test sample size used for final reporting.")
    parser.add_argument("--max-validation-rows", type=int, default=None, help="Optional cap for the validation slice used during ensemble weight search.")
    parser.add_argument("--validation-ratio", type=float, default=0.20, help="Validation fraction used for weight and threshold search.")
    parser.add_argument("--weight-step", type=float, default=0.01, help="Step size for supporting-model ensemble weight search.")
    parser.add_argument("--threshold-min", type=float, default=0.20)
    parser.add_argument("--threshold-max", type=float, default=0.70)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--supporting-weight", type=float, help="Optional fixed supporting-model weight. If provided with --decision-threshold, the search phase is skipped.")
    parser.add_argument("--decision-threshold", type=float, help="Optional fixed decision threshold for the final ensemble.")
    parser.add_argument("--reference-threshold-beta", type=float, default=2.0, help="Threshold tuning beta used for the retrained reference model.")
    parser.add_argument("--supporting-threshold-beta", type=float, default=2.0, help="Threshold tuning beta used for the retrained supporting model.")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if not 0.0 < args.validation_ratio < 1.0:
        raise SystemExit("validation_ratio must be in the range (0, 1).")
    if not 0.0 < args.weight_step <= 1.0:
        raise SystemExit("weight_step must be in the range (0, 1].")
    if not 0.0 < args.threshold_step <= 1.0:
        raise SystemExit("threshold_step must be in the range (0, 1].")
    if not 0.0 <= args.threshold_min < args.threshold_max <= 1.0:
        raise SystemExit("threshold_min and threshold_max must form a valid range within [0, 1].")
    if args.supporting_weight is not None and not 0.0 <= args.supporting_weight <= 1.0:
        raise SystemExit("supporting_weight must be in the range [0, 1].")
    if args.decision_threshold is not None and not 0.0 < args.decision_threshold <= 1.0:
        raise SystemExit("decision_threshold must be in the range (0, 1].")
    if (args.supporting_weight is None) != (args.decision_threshold is None):
        raise SystemExit("Provide both --supporting-weight and --decision-threshold to skip the search phase.")


def _copy_model(source: str | Path, destination: str | Path) -> None:
    shutil.copyfile(source, destination)


def _retrain_from_template(
    template: PurePythonXGBoostClassifier,
    rows: list[list[float]],
    labels: list[int],
    threshold_beta: float,
    validation_rows: list[list[float]],
    validation_labels: list[int],
) -> PurePythonXGBoostClassifier:
    model = PurePythonXGBoostClassifier(**template.get_params())
    model.fit(rows, labels)
    model.tune_decision_threshold(validation_rows, validation_labels, beta=threshold_beta)
    return model


def _search_best_ensemble(
    reference_model: PurePythonXGBoostClassifier,
    supporting_model: PurePythonXGBoostClassifier,
    validation_rows: list[list[float]],
    validation_labels: list[int],
    weight_step: float,
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
) -> tuple[WeightedEnsembleClassifier, dict, dict]:
    reference_probabilities = reference_model.predict_proba(validation_rows)
    reference_predictions = reference_model.predict(validation_rows)
    reference_report = classification_report(validation_labels, reference_predictions)

    supporting_probabilities = supporting_model.predict_proba(validation_rows)
    candidate_count = int(round(1.0 / weight_step))
    threshold_count = int(round((threshold_max - threshold_min) / threshold_step)) + 1

    best_result = None
    best_ensemble = None

    for index in range(candidate_count + 1):
        supporting_weight = min(1.0, index * weight_step)
        reference_weight = 1.0 - supporting_weight
        blended_probabilities = [
            (supporting_weight * support_prob) + (reference_weight * reference_prob)
            for support_prob, reference_prob in zip(supporting_probabilities, reference_probabilities)
        ]

        for threshold_index in range(threshold_count):
            threshold = threshold_min + (threshold_index * threshold_step)
            predictions = [1 if probability >= threshold else 0 for probability in blended_probabilities]
            report = classification_report(validation_labels, predictions)

            if (
                report["f1_score"] >= reference_report["f1_score"]
                and report["recall"] >= reference_report["recall"]
                and report["accuracy"] >= reference_report["accuracy"]
                and report["precision"] > reference_report["precision"]
            ):
                score = (
                    report["precision"],
                    report["f1_score"],
                    report["recall"],
                    report["accuracy"],
                    -supporting_weight,
                )
                if best_result is None or score > best_result[0]:
                    ensemble = WeightedEnsembleClassifier(
                        models=[supporting_model, reference_model],
                        weights=[supporting_weight, reference_weight],
                        decision_threshold=threshold,
                    )
                    best_result = (
                        score,
                        {
                            "supporting_weight": supporting_weight,
                            "reference_weight": reference_weight,
                            "decision_threshold": threshold,
                            "validation_report": report,
                        },
                    )
                    best_ensemble = ensemble

    if best_ensemble is not None:
        return best_ensemble, reference_report, best_result[1]

    best_fallback = None
    best_ensemble = None
    for index in range(candidate_count + 1):
        supporting_weight = min(1.0, index * weight_step)
        reference_weight = 1.0 - supporting_weight
        blended_probabilities = [
            (supporting_weight * support_prob) + (reference_weight * reference_prob)
            for support_prob, reference_prob in zip(supporting_probabilities, reference_probabilities)
        ]
        for threshold_index in range(threshold_count):
            threshold = threshold_min + (threshold_index * threshold_step)
            predictions = [1 if probability >= threshold else 0 for probability in blended_probabilities]
            report = classification_report(validation_labels, predictions)
            deficit = (
                max(0.0, reference_report["f1_score"] - report["f1_score"])
                + max(0.0, reference_report["recall"] - report["recall"])
                + max(0.0, reference_report["accuracy"] - report["accuracy"])
                + max(0.0, reference_report["precision"] - report["precision"])
            )
            score = (-deficit, report["precision"], report["f1_score"], report["recall"], report["accuracy"])
            if best_fallback is None or score > best_fallback[0]:
                ensemble = WeightedEnsembleClassifier(
                    models=[supporting_model, reference_model],
                    weights=[supporting_weight, reference_weight],
                    decision_threshold=threshold,
                )
                best_fallback = (
                    score,
                    {
                        "supporting_weight": supporting_weight,
                        "reference_weight": reference_weight,
                        "decision_threshold": threshold,
                        "validation_report": report,
                        "fallback_used": True,
                    },
                )
                best_ensemble = ensemble

    return best_ensemble, reference_report, best_fallback[1]


def main() -> None:
    args = build_parser().parse_args()
    default_train, default_test = resolve_default_datasets()
    if not args.train_data:
        args.train_data = str(default_train) if default_train else None
    if not args.test_data:
        args.test_data = str(default_test) if default_test else None
    _validate_args(args)

    if not args.train_data or not args.test_data:
        raise SystemExit("Both train and test datasets are required for the final ensemble build.")

    reference_template = load_saved_classifier(args.reference_model)
    supporting_template = load_saved_classifier(args.supporting_model)
    if not isinstance(reference_template, PurePythonXGBoostClassifier):
        raise SystemExit("reference-model must be a single PurePythonXGBoostClassifier JSON.")
    if not isinstance(supporting_template, PurePythonXGBoostClassifier):
        raise SystemExit("supporting-model must be a single PurePythonXGBoostClassifier JSON.")

    _copy_model(args.reference_model, args.save_reference_as)
    _copy_model(args.supporting_model, args.save_supporting_as)

    if args.component_mode == "retrain" or args.supporting_weight is None:
        train_rows, train_labels, _ = load_url_dataset_sampled(
            args.train_data,
            max_rows=args.max_train_rows,
            sample_rate=1.0,
            seed=args.seed,
            feature_names=FEATURE_NAMES,
        )
        fit_rows, fit_labels, validation_rows, validation_labels = train_test_split(
            train_rows,
            train_labels,
            test_ratio=args.validation_ratio,
            seed=args.seed + 101,
        )
        if args.max_validation_rows is not None and len(validation_rows) > args.max_validation_rows:
            validation_rows = validation_rows[:args.max_validation_rows]
            validation_labels = validation_labels[:args.max_validation_rows]
    else:
        fit_rows = []
        fit_labels = []
        validation_rows = []
        validation_labels = []

    if args.component_mode == "retrain":
        reference_model = _retrain_from_template(
            reference_template,
            fit_rows,
            fit_labels,
            threshold_beta=args.reference_threshold_beta,
            validation_rows=validation_rows,
            validation_labels=validation_labels,
        )
        supporting_model = _retrain_from_template(
            supporting_template,
            fit_rows,
            fit_labels,
            threshold_beta=args.supporting_threshold_beta,
            validation_rows=validation_rows,
            validation_labels=validation_labels,
        )
    else:
        reference_model = reference_template
        supporting_model = supporting_template

    if args.supporting_weight is not None:
        reference_predictions = reference_model.predict(validation_rows) if validation_rows else []
        reference_validation_report = classification_report(validation_labels, reference_predictions) if validation_rows else {}
        ensemble = WeightedEnsembleClassifier(
            models=[supporting_model, reference_model],
            weights=[args.supporting_weight, 1.0 - args.supporting_weight],
            decision_threshold=args.decision_threshold,
        )
        search_result = {
            "supporting_weight": args.supporting_weight,
            "reference_weight": 1.0 - args.supporting_weight,
            "decision_threshold": args.decision_threshold,
            "validation_report": reference_validation_report,
            "fixed_weights_used": True,
        }
    else:
        ensemble, reference_validation_report, search_result = _search_best_ensemble(
            reference_model=reference_model,
            supporting_model=supporting_model,
            validation_rows=validation_rows,
            validation_labels=validation_labels,
            weight_step=args.weight_step,
            threshold_min=args.threshold_min,
            threshold_max=args.threshold_max,
            threshold_step=args.threshold_step,
        )

    test_rows, test_labels, _ = load_url_dataset_sampled(
        args.test_data,
        max_rows=args.max_test_rows,
        sample_rate=1.0,
        seed=args.seed + 1,
        feature_names=FEATURE_NAMES,
    )
    reference_test_report = classification_report(test_labels, reference_model.predict(test_rows))
    supporting_test_report = classification_report(test_labels, supporting_model.predict(test_rows))
    ensemble_test_report = classification_report(test_labels, ensemble.predict(test_rows))
    ensemble.save_model(args.model_out)

    payload = {
        "feature_schema": {
            "name": FEATURE_SCHEMA_NAME,
            "version": FEATURE_SCHEMA_VERSION,
            "feature_count": len(FEATURE_NAMES),
        },
        "preserved_models": {
            "reference_model_copy": args.save_reference_as,
            "supporting_model_copy": args.save_supporting_as,
        },
        "search_config": {
            "max_train_rows": args.max_train_rows,
            "max_test_rows": args.max_test_rows,
            "max_validation_rows": args.max_validation_rows,
            "validation_ratio": args.validation_ratio,
            "weight_step": args.weight_step,
            "threshold_min": args.threshold_min,
            "threshold_max": args.threshold_max,
            "threshold_step": args.threshold_step,
            "seed": args.seed,
        },
        "reference_validation_report": reference_validation_report,
        "ensemble_search_result": search_result,
        "component_test_reports": {
            "reference_model": reference_test_report,
            "supporting_model": supporting_test_report,
        },
        "final_ensemble_test_report": ensemble_test_report,
        "final_model_path": args.model_out,
    }
    Path(args.report_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Preserved tuned model as: {args.save_reference_as}")
    print(f"Preserved untuned model as: {args.save_supporting_as}")
    print(f"Feature schema: {FEATURE_SCHEMA_NAME} v{FEATURE_SCHEMA_VERSION} ({len(FEATURE_NAMES)} URL-only features)")
    if reference_validation_report:
        print(f"Reference validation F1: {reference_validation_report['f1_score']:.3f}")
        print(f"Reference validation Recall: {reference_validation_report['recall']:.3f}")
        print(f"Reference validation Accuracy: {reference_validation_report['accuracy']:.3f}")
    print(f"Selected supporting weight: {search_result['supporting_weight']:.2f}")
    print(f"Selected reference weight: {search_result['reference_weight']:.2f}")
    print(f"Selected threshold: {search_result['decision_threshold']:.2f}")
    print(f"Final ensemble Accuracy: {ensemble_test_report['accuracy']:.3f}")
    print(f"Final ensemble Precision: {ensemble_test_report['precision']:.3f}")
    print(f"Final ensemble Recall: {ensemble_test_report['recall']:.3f}")
    print(f"Final ensemble F1 score: {ensemble_test_report['f1_score']:.3f}")
    print(f"Saved final ensemble model to: {args.model_out}")
    print(f"Saved final ensemble report to: {args.report_out}")


if __name__ == "__main__":
    main()
