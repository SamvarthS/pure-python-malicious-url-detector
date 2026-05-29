# Malicious URL Detector

A Python-based malicious URL classifier that uses URL structure and domain characteristics to detect whether a URL is malicious.

The project includes:

* Custom gradient-boosted decision trees built without external ML libraries
* URL-only feature extraction
* A saved model for direct URL prediction
* Additional domain analysis to reduce false positives

## Files

* `train.py`: Train a model
* `tune_hyperparameters.py`: Hyperparameter tuning
* `build_precision_ensemble.py`: Build the final ensemble
* `evaluate.py`: Evaluate model performance
* `predict.py`: Predict a single URL
* `url_probability_cli.py`: Interactive command-line interface
* `model_final.json`: Final trained model

## Requirements

* Python 3.8+
* No external ML libraries required

## Dataset

CSV format:

```csv
url,label
https://example.com,0
http://suspicious-site.example,1
```

* `0` = Benign
* `1` = Malicious

Only the URL itself is used. No external enrichment or metadata is required.

### Getting Data

The model expects CSV files at:

```text
malicious_url_model/data/train_dataset.csv
malicious_url_model/data/test_dataset.csv
```

Public datasets such as PhishTank or the Kaggle Malicious URLs dataset work well. Large dataset files are not included in this repository because of file size limits.

## Quick Start

### Train

```bash
python3 train.py --model-out model.json
```

### Evaluate

```bash
python3 evaluate.py --model model_final.json
```

### Predict

```bash
python3 predict.py --model model_final.json --url "https://example.com"
```

### Interactive Mode

```bash
python3 url_probability_cli.py
```

## Interactive CLI

The CLI lets you paste URLs repeatedly for instant scoring. It displays:

* Domain check summary
* Raw model probability
* Domain-adjusted probability
* Final prediction

Results are color-coded:

* Green: Low risk
* Yellow: Medium risk
* Red: High risk or malicious

## How It Works

The final prediction combines two layers.

First, a gradient-boosted tree model scores the full URL using lexical and structural features.

Second, a domain-quality check analyzes the root domain to reduce false positives on legitimate URLs while still flagging suspicious ones.

The domain check considers signals such as:

* Hyphen count
* Domain length
* Subdomain depth
* Digit-to-letter ratio
* Host entropy
* TLD patterns
* Digit-heavy chaining across subdomains

## Notes

* Built entirely in Python with no external ML dependencies.
* Uses only URL-based features. No page rendering or live site inspection is performed.
* This project is intended as a learning and research implementation, not a production replacement for libraries like XGBoost.
