# Pure Python Malicious URL Detector

A pure-Python malicious URL classifier built from scratch with:

- URL-only feature extraction using the Python standard library
- a custom gradient-boosted tree model inspired by XGBoost
- a final saved model that can score a pasted URL directly
- a domain-aware post-check to reduce obvious false positives on clean root domains

This project is designed to be easy to run locally from the terminal without needing external ML libraries.

## Project Layout

- `train.py` trains a single boosted-tree model
- `tune_hyperparameters.py` runs focused hyperparameter search
- `build_precision_ensemble.py` builds the final ensemble model
- `evaluate.py` evaluates a saved model on labeled CSV data
- `predict.py` scores a single URL from the command line
- `url_probability_cli.py` starts an interactive terminal CLI for repeated URL checks
- `model_final.json` is the canonical final model

## Dataset Format

Use CSV files with at least these columns:

```csv
url,label
https://example.com,0
http://free-login-security-check.example.net/reset,1
```

- `url`: raw URL string
- `label`: `1` for malicious, `0` for benign

Extra engineered columns are ignored on purpose. The training and prediction pipelines both use the same URL-only feature schema so that a pasted URL can be scored without any external enrichment step.

If present, the default real datasets are:

- `malicious_url_model/data/train_dataset.csv`
- `malicious_url_model/data/test_dataset.csv`

Those large real datasets are not intended to be committed to GitHub in a normal repo because of file-size limits. The repository is set up to track the code, sample data, tests, and final saved models, while keeping the large training and test CSVs local.

## Quick Start

From the project root:

```bash
cd "/Users/sammy/Documents/New project"
```

Train a model:

```bash
python3 train.py --model-out model.json
```

Evaluate a saved model:

```bash
python3 evaluate.py --model model_final.json
```

Score one URL:

```bash
python3 predict.py --model model_final.json --url "https://example.com/login"
```

Open the interactive CLI:

```bash
python3 url_probability_cli.py
```

## Interactive CLI

The interactive CLI is the easiest way to use the final model in the terminal.

Run:

```bash
python3 url_probability_cli.py
```

Then paste a URL when prompted:

```text
URL> https://example.com/login
```

Type `exit` or `quit` to stop.

The CLI shows:

- a domain check section
- raw model probability
- domain-adjusted probability
- raw prediction
- final prediction

The terminal output is color-coded:

- green for lower-risk outcomes
- yellow for medium-risk signals
- red for high-risk signals or malicious results

## How The Final Decision Works

The final CLI output combines two layers:

1. The boosted-tree model scores the full URL using lexical and structural URL features.
2. A domain-focused post-check looks at root-domain quality to reduce false positives and catch obviously synthetic domains.

The domain check currently considers signals such as:

- root-domain hyphen count
- suspicious or malformed TLD shape
- root-domain length
- subdomain count
- digit-to-letter ratio
- host digit density
- host entropy
- suspicious digit-heavy chaining across subdomains

This makes it easier to down-weight path-heavy false positives on legitimate domains while still pushing obviously suspicious domains upward.

## Training

Train with the default real dataset paths:

```bash
python3 train.py --model-out model.json
```

Or pass explicit datasets:

```bash
python3 train.py \
  --train-data malicious_url_model/data/train_dataset.csv \
  --test-data malicious_url_model/data/test_dataset.csv \
  --model-out model.json
```

Useful options:

- `--max-train-rows`
- `--max-test-rows`
- `--n-estimators`
- `--learning-rate`
- `--validation-ratio`

The trainer uses manageable sampling by default because full pure-Python training on millions of rows is slow.

## Hyperparameter Tuning

Run focused tuning around the current baseline:

```bash
python3 tune_hyperparameters.py --model-out model_tuned.json --results-out tuning_results.json
```

Run a broader search:

```bash
python3 tune_hyperparameters.py --search-mode broad --model-out model_tuned.json
```

## Final Ensemble

Build the final ensemble from the tuned and untuned models:

```bash
python3 build_precision_ensemble.py
```

The saved final ensemble can then be used through:

- `model_final.json`
- `predict.py`
- `evaluate.py`
- `url_probability_cli.py`

## Evaluation

Evaluate a saved model:

```bash
python3 evaluate.py --model model_final.json
```

Write the report to JSON:

```bash
python3 evaluate.py --model model_final.json --report-out evaluation_report.json
```

## Notes

- This is a learning-oriented implementation, not a production replacement for the real `xgboost` library.
- The model is intentionally URL-only. It does not depend on Chromium, page rendering, or live website inspection.
- Real-world performance will depend heavily on dataset quality, labeling quality, and sampling strategy.
