# Predict url safety using model and domain check

from __future__ import annotations

import argparse

from malicious_url_model.domain_check import adjust_probability_with_domain_check, analyze_domain
from malicious_url_model.features import extract_features
from malicious_url_model.loader import load_saved_classifier
from malicious_url_model.terminal_ui import (
    bold,
    colorize_level,
    colorize_prediction,
    colorize_probability,
    dim,
    divider,
    italic,
    section_title,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict whether a URL is malicious.")
    parser.add_argument("--model", required=True, help="Path to saved model JSON.")
    parser.add_argument("--url", required=True, help="URL to classify.")
    parser.add_argument("--threshold", type=float, help="Optional override for the saved model decision threshold.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model = load_saved_classifier(args.model)
    features = [extract_features(args.url, feature_names=model.feature_names)]
    probability = model.predict_proba(features)[0]
    domain_analysis = analyze_domain(args.url)
    adjusted_probability = adjust_probability_with_domain_check(probability, domain_analysis)
    threshold = model.decision_threshold if args.threshold is None else args.threshold
    raw_label = "malicious" if probability >= threshold else "benign"
    adjusted_label = "malicious" if adjusted_probability >= threshold else "benign"
    reasons = domain_analysis["reasons"]

    print(divider())
    print(section_title("URL Risk Check"))
    print(f"{dim('URL:')} {args.url}")
    print(f"{dim('Feature schema:')} {model.feature_schema_name} v{model.feature_schema_version}")
    print(divider())
    print(section_title("Domain Check"))
    print(f"{dim('Host:')} {bold(domain_analysis['host'])}")
    print(f"{dim('Root domain:')} {bold(domain_analysis['root_domain'])}")
    print(f"{dim('TLD:')} .{domain_analysis['tld']}")
    print(
        f"{dim('Domain risk:')} "
        f"{colorize_level(domain_analysis['risk_level'].upper(), domain_analysis['risk_level'])} "
        f"({domain_analysis['risk_score']:.2f})"
    )
    print(f"{dim('Hyphen count:')} {domain_analysis['hyphen_count']}")
    print(f"{dim('Root domain length:')} {domain_analysis['root_domain_length']}")
    print(f"{dim('Subdomain count:')} {domain_analysis['subdomain_count']}")
    print(f"{dim('Special-char ratio:')} {domain_analysis['special_char_ratio']:.3f}")
    print(f"{dim('Digit/letter ratio:')} {domain_analysis['digit_letter_ratio']:.3f}")
    print(f"{dim('Host digit ratio:')} {domain_analysis['host_digit_ratio']:.3f}")
    print(f"{dim('Host entropy:')} {domain_analysis['host_entropy']:.3f}")
    print(f"{dim('Malformed TLD:')} {'yes' if domain_analysis['malformed_tld_flag'] else 'no'}")
    print(f"{dim('Suspicious chain:')} {'yes' if domain_analysis['suspicious_chain_flag'] else 'no'}")
    if reasons:
        print(f"{dim('Signals:')} {italic(', '.join(reasons))}")
    else:
        print(f"{dim('Signals:')} {italic('clean-looking root domain')}")
    print(divider())
    print(section_title("Model Output"))
    print(f"{dim('Raw malicious probability:')} {colorize_probability(probability)}")
    print(f"{dim('Domain-adjusted probability:')} {colorize_probability(adjusted_probability)}")
    print(f"{dim('Decision threshold:')} {threshold:.2f}")
    print(f"{dim('Raw prediction:')} {colorize_prediction(raw_label)}")
    print(f"{dim('Final prediction:')} {colorize_prediction(adjusted_label)}")
    print(divider())


if __name__ == "__main__":
    main()
