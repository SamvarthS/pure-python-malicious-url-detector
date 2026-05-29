# Terminal CLI 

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
    parser = argparse.ArgumentParser(
        description="Paste URLs into the terminal and score them with the saved final model."
    )
    parser.add_argument(
        "--model",
        default="model_final.json",
        help="Path to the saved model JSON. Defaults to model_final.json.",
    )
    parser.add_argument(
        "--url",
        help="Optional one-shot URL. If omitted, the script starts an interactive prompt.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        help="Optional override for the saved model decision threshold.",
    )
    return parser


def score_url(model, url: str, threshold_override: float | None) -> None:
    features = [extract_features(url, feature_names=model.feature_names)]
    probability = model.predict_proba(features)[0]
    domain_analysis = analyze_domain(url)
    adjusted_probability = adjust_probability_with_domain_check(probability, domain_analysis)
    threshold = model.decision_threshold if threshold_override is None else threshold_override
    raw_label = "malicious" if probability >= threshold else "benign"
    final_label = "malicious" if adjusted_probability >= threshold else "benign"
    reasons = domain_analysis["reasons"]

    print()
    print(divider())
    print(section_title("URL Risk Check"))
    print(f"{dim('URL:')} {url}")
    print(divider())
    print(section_title("Domain Check"))
    print(f"{dim('Root domain:')} {bold(domain_analysis['root_domain'])}")
    print(f"{dim('TLD:')} .{domain_analysis['tld']}")
    print(
        f"{dim('Domain risk:')} "
        f"{colorize_level(domain_analysis['risk_level'].upper(), domain_analysis['risk_level'])} "
        f"({domain_analysis['risk_score']:.2f})"
    )
    print(
        f"{dim('Signals:')} hyphens={domain_analysis['hyphen_count']}  "
        f"root_len={domain_analysis['root_domain_length']}  "
        f"subdomains={domain_analysis['subdomain_count']}  "
        f"special_ratio={domain_analysis['special_char_ratio']:.3f}  "
        f"digit_letter_ratio={domain_analysis['digit_letter_ratio']:.3f}  "
        f"host_digit_ratio={domain_analysis['host_digit_ratio']:.3f}  "
        f"host_entropy={domain_analysis['host_entropy']:.3f}"
    )
    print(
        f"{dim('Flags:')} malformed_tld={'yes' if domain_analysis['malformed_tld_flag'] else 'no'}  "
        f"suspicious_chain={'yes' if domain_analysis['suspicious_chain_flag'] else 'no'}"
    )
    if reasons:
        print(f"{dim('Reasoning:')} {italic(', '.join(reasons))}")
    else:
        print(f"{dim('Reasoning:')} {italic('clean-looking root domain')}")
    print(divider())
    print(section_title("Model Output"))
    print(f"{dim('Raw malicious probability:')} {colorize_probability(probability)}")
    print(f"{dim('Domain-adjusted probability:')} {colorize_probability(adjusted_probability)}")
    print(f"{dim('Decision threshold:')} {threshold:.2f}")
    print(f"{dim('Raw prediction:')} {colorize_prediction(raw_label)}")
    print(f"{dim('Final prediction:')} {colorize_prediction(final_label)}")
    print(divider())


def interactive_loop(model, threshold_override: float | None) -> None:
    print(divider())
    print(section_title("Malicious URL CLI"))
    print(
        f"{dim('Loaded model:')} final ensemble "
        f"({model.feature_schema_name} v{model.feature_schema_version})"
    )
    print(italic("Paste a URL and press Enter. Type 'exit' or 'quit' to stop."))
    print(divider())

    while True:
        try:
            url = input("URL> ").strip()
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print()
            break

        if not url:
            continue
        if url.lower() in {"exit", "quit"}:
            break

        score_url(model, url, threshold_override)


def main() -> None:
    args = build_parser().parse_args()
    model = load_saved_classifier(args.model)

    if args.url:
        score_url(model, args.url, args.threshold)
        return

    interactive_loop(model, args.threshold)


if __name__ == "__main__":
    main()
