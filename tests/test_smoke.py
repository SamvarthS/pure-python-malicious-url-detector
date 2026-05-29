# smoke test for model

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tune_hyperparameters
from malicious_url_model.dataset import load_url_dataset, load_url_dataset_sampled
from malicious_url_model.domain_check import adjust_probability_with_domain_check, analyze_domain
from malicious_url_model.ensemble import WeightedEnsembleClassifier
from malicious_url_model.features import FEATURE_NAMES, extract_feature_mapping, extract_features
from malicious_url_model.loader import load_saved_classifier
from malicious_url_model.metrics import classification_report, find_best_threshold
from malicious_url_model.model import PurePythonXGBoostClassifier


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class UrlModelSmokeTest(unittest.TestCase):
    def test_feature_vector_size_is_stable(self) -> None:
        features = extract_features("http://example.com/login?user=alice")
        self.assertEqual(len(features), len(FEATURE_NAMES))

    def test_urls_without_scheme_use_host_aware_parsing(self) -> None:
        feature_mapping = extract_feature_mapping("example.com/login/reset")
        self.assertGreater(feature_mapping["host_length"], 0.0)
        self.assertGreater(feature_mapping["path_length"], 0.0)
        self.assertEqual(feature_mapping["https_flag"], 0.0)

    def test_high_roi_lexical_features_are_present(self) -> None:
        feature_mapping = extract_feature_mapping("paypal-security-verification-login-update-now123.com/reset?x=1&y=2")
        self.assertGreater(feature_mapping["full_url_entropy"], 0.0)
        self.assertGreater(feature_mapping["domain_entropy"], 0.0)
        self.assertGreater(feature_mapping["digit_ratio"], 0.0)
        self.assertGreater(feature_mapping["special_char_ratio"], 0.0)
        self.assertGreaterEqual(feature_mapping["subdomain_count"], 0.0)
        self.assertGreaterEqual(feature_mapping["longest_token_length"], 12.0)

    def test_clean_root_domain_check_can_discount_path_heavy_false_positives(self) -> None:
        analysis = analyze_domain(
            "https://www.kaggle.com/datasets/pilarpieiro/tabular-dataset-ready-for-malicious-url-detection"
        )
        adjusted_probability = adjust_probability_with_domain_check(0.7808, analysis)

        self.assertEqual(analysis["root_domain"], "kaggle")
        self.assertEqual(analysis["risk_level"], "low")
        self.assertLess(adjusted_probability, 0.35)

    def test_medium_risk_domain_check_stays_close_to_neutral(self) -> None:
        analysis = analyze_domain("0kw7jd.lat")
        adjusted_probability = adjust_probability_with_domain_check(0.2774, analysis)

        self.assertEqual(analysis["risk_level"], "medium")
        self.assertGreater(adjusted_probability, 0.26)
        self.assertLess(adjusted_probability, 0.30)

    def test_malformed_digit_heavy_domain_is_escalated_to_high_risk(self) -> None:
        analysis = analyze_domain("eferf.3vevou.ref3.3g34.ci4")
        adjusted_probability = adjust_probability_with_domain_check(0.3809, analysis)

        self.assertEqual(analysis["tld"], "ci4")
        self.assertEqual(analysis["malformed_tld_flag"], 1)
        self.assertEqual(analysis["suspicious_chain_flag"], 1)
        self.assertEqual(analysis["risk_level"], "high")
        self.assertGreater(adjusted_probability, 0.45)

    def test_model_can_train_save_and_reload(self) -> None:
        rows, labels, _ = load_url_dataset(PROJECT_ROOT / "data" / "sample_urls.csv")
        model = PurePythonXGBoostClassifier(n_estimators=5, max_depth=2)
        model.fit(rows, labels)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "model.json"
            model.save_model(model_path)
            loaded = PurePythonXGBoostClassifier.load_model(model_path)

        probabilities = loaded.predict_proba(rows[:3])
        self.assertEqual(len(probabilities), 3)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in probabilities))

    def test_large_csv_loader_can_sample_real_dataset(self) -> None:
        train_csv = PROJECT_ROOT / "malicious_url_model" / "data" / "train_dataset.csv"
        if not train_csv.exists():
            self.skipTest("Large training dataset not present in workspace.")

        rows, labels, urls = load_url_dataset_sampled(train_csv, max_rows=25, seed=7)
        self.assertEqual(len(rows), 25)
        self.assertEqual(len(labels), 25)
        self.assertEqual(len(urls), 25)

    def test_loader_uses_reservoir_sampling_instead_of_prefix_slice(self) -> None:
        sample_csv = PROJECT_ROOT / "data" / "sample_urls.csv"

        with mock.patch("malicious_url_model.dataset.extract_features", side_effect=lambda url, feature_names=None: [0.0]):
            _, labels, urls = load_url_dataset_sampled(sample_csv, max_rows=5, seed=99)

        expected_prefix = [
            "https://www.wikipedia.org/wiki/Main_Page",
            "https://github.com/openai/openai-python",
            "https://www.nytimes.com/section/technology",
            "https://www.bankofamerica.com/",
            "https://www.amazon.com/gp/help/customer/display.html",
        ]
        self.assertNotEqual(urls, expected_prefix)
        self.assertEqual(len(labels), 5)

    def test_classification_report_contains_confusion_counts(self) -> None:
        report = classification_report([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(report["tp"], 1)
        self.assertEqual(report["tn"], 1)
        self.assertEqual(report["fp"], 1)
        self.assertEqual(report["fn"], 1)
        self.assertAlmostEqual(report["f1_score"], 0.5)

    def test_threshold_search_prefers_recall_weighted_cutoff(self) -> None:
        threshold, details = find_best_threshold(
            [1, 1, 1, 0],
            [0.30, 0.45, 0.80, 0.60],
            beta=2.0,
        )
        self.assertLessEqual(threshold, 0.45)
        self.assertGreater(details["recall"], 0.60)

    def test_model_can_tune_and_use_saved_threshold(self) -> None:
        rows, labels, _ = load_url_dataset(PROJECT_ROOT / "data" / "sample_urls.csv")
        model = PurePythonXGBoostClassifier(n_estimators=3, max_depth=2)
        model.fit(rows, labels)
        learned_threshold = model.tune_decision_threshold(rows, labels, beta=2.0)
        predictions = model.predict(rows)

        self.assertTrue(0.10 <= learned_threshold <= 0.90)
        self.assertEqual(len(predictions), len(labels))

    def test_model_rejects_wrong_feature_count(self) -> None:
        model = PurePythonXGBoostClassifier()
        with self.assertRaises(ValueError):
            model.predict_proba([[1.0, 2.0]])

    def test_tuning_trial_selector_keeps_baseline(self) -> None:
        trials = tune_hyperparameters._choose_trials(
            tune_hyperparameters._search_space("focused"),
            3,
            seed=13,
            search_mode="focused",
        )
        baseline = tune_hyperparameters.BASELINE_PARAMS
        self.assertEqual(trials[0], baseline)
        self.assertEqual(len(trials), 3)

    def test_weighted_ensemble_can_save_and_reload(self) -> None:
        rows, labels, _ = load_url_dataset(PROJECT_ROOT / "data" / "sample_urls.csv")
        model_a = PurePythonXGBoostClassifier(n_estimators=2, max_depth=2, random_state=1)
        model_b = PurePythonXGBoostClassifier(n_estimators=2, max_depth=2, random_state=2)
        model_a.fit(rows, labels)
        model_b.fit(rows, labels)
        ensemble = WeightedEnsembleClassifier([model_a, model_b], [0.25, 0.75], decision_threshold=0.4)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = Path(tmpdir) / "ensemble.json"
            ensemble.save_model(model_path)
            loaded = load_saved_classifier(model_path)

        probabilities = loaded.predict_proba(rows[:5])
        self.assertEqual(len(probabilities), 5)
        self.assertAlmostEqual(loaded.decision_threshold, 0.4)


if __name__ == "__main__":
    unittest.main()
