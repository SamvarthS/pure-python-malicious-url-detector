# Domain checker to be used alongside model 

from __future__ import annotations

import re
from urllib.parse import urlsplit

from .features import SUSPICIOUS_TLDS, _entropy, _normalized_url, _safe_divide, _split_host_labels


ADDITIONAL_SUSPICIOUS_TLDS = {
    "cam",
    "cc",
    "cf",
    "fit",
    "icu",
    "live",
    "pw",
    "rest",
    "shop",
    "site",
    "vip",
    "win",
    "zip",
}

DOMAIN_SPECIAL_CHARACTERS = "-_"
VALID_TLD_PATTERN = re.compile(r"^[a-z]{2,24}$")


def analyze_domain(url: str) -> dict[str, float | int | str | list[str]]:
    # Return risk score based on factors from root domain
    parsed = urlsplit(_normalized_url(url))
    host = (parsed.hostname or "").lower()
    primary_domain, subdomain, tld = _split_host_labels(host)
    labels = [label for label in host.split(".") if label]
    subdomain_labels = [label for label in subdomain.split(".") if label]

    root_domain = primary_domain
    root_domain_length = len(root_domain)
    subdomain_count = len(subdomain_labels)
    hyphen_count = root_domain.count("-")
    special_char_count = sum(character in DOMAIN_SPECIAL_CHARACTERS for character in host)
    special_char_ratio = _safe_divide(special_char_count, len(host))

    root_digit_count = sum(character.isdigit() for character in root_domain)
    root_letter_count = sum(character.isalpha() for character in root_domain)
    digit_letter_ratio = _safe_divide(root_digit_count, root_letter_count)
    host_digit_count = sum(character.isdigit() for character in host)
    host_digit_ratio = _safe_divide(host_digit_count, len(host))
    host_entropy = _entropy(host.replace(".", ""))

    suspicious_tld_flag = int(tld in SUSPICIOUS_TLDS or tld in ADDITIONAL_SUSPICIOUS_TLDS)
    malformed_tld_flag = int(not tld or VALID_TLD_PATTERN.fullmatch(tld) is None)
    digit_heavy_label_count = sum(
        _safe_divide(sum(character.isdigit() for character in label), len(label)) >= 0.25
        for label in labels[:-1]
    )
    suspicious_chain_flag = int(subdomain_count >= 3 and digit_heavy_label_count >= 2)

    score = 0.0
    reasons: list[str] = []

    if malformed_tld_flag:
        score += 0.42
        reasons.append("malformed or nonstandard TLD shape")

    if suspicious_tld_flag:
        score += 0.22
        reasons.append(f"suspicious domain ending .{tld}")

    if hyphen_count >= 2:
        score += 0.18
        reasons.append("multiple hyphens in the root domain")
    elif hyphen_count == 1:
        score += 0.08
        reasons.append("hyphen in the root domain")

    if root_domain_length >= 18:
        score += 0.20
        reasons.append("very long root domain")
    elif root_domain_length >= 12:
        score += 0.10
        reasons.append("long root domain")

    if subdomain_count >= 4:
        score += 0.22
        reasons.append("heavy subdomain chaining")
    elif subdomain_count >= 2:
        score += 0.10
        reasons.append("multiple subdomains")

    if suspicious_chain_flag:
        score += 0.24
        reasons.append("suspicious digit-heavy chaining across subdomains")

    if special_char_ratio >= 0.12:
        score += 0.15
        reasons.append("high special-character density in the host")
    elif special_char_ratio >= 0.06:
        score += 0.08
        reasons.append("elevated special-character density in the host")

    if digit_letter_ratio >= 0.35:
        score += 0.18
        reasons.append("high digit-to-letter ratio in the root domain")
    elif digit_letter_ratio >= 0.12:
        score += 0.08
        reasons.append("noticeable digit usage in the root domain")

    if host_digit_ratio >= 0.20:
        score += 0.18
        reasons.append("very high digit density across the full host")
    elif host_digit_ratio >= 0.10:
        score += 0.10
        reasons.append("elevated digit density across the full host")

    if host_entropy >= 3.55:
        score += 0.18
        reasons.append("high entropy in the domain string")
    elif host_entropy >= 3.25 and (digit_heavy_label_count >= 1 or subdomain_count >= 3):
        score += 0.10
        reasons.append("moderately high entropy in the domain string")

    risk_score = min(1.0, score)
    if risk_score >= 0.55:
        risk_level = "high"
    elif risk_score >= 0.25:
        risk_level = "medium"
    else:
        risk_level = "low"

    return {
        "host": host,
        "root_domain": root_domain,
        "tld": tld,
        "root_domain_length": root_domain_length,
        "hyphen_count": hyphen_count,
        "subdomain_count": subdomain_count,
        "special_char_ratio": special_char_ratio,
        "digit_letter_ratio": digit_letter_ratio,
        "host_digit_ratio": host_digit_ratio,
        "host_entropy": host_entropy,
        "suspicious_tld_flag": suspicious_tld_flag,
        "malformed_tld_flag": malformed_tld_flag,
        "suspicious_chain_flag": suspicious_chain_flag,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "reasons": reasons,
    }


def adjust_probability_with_domain_check(model_probability: float, domain_analysis: dict[str, float | int | str | list[str]]) -> float:
    # Bidirectional probability adjustment for final probability score
    risk_score = float(domain_analysis["risk_score"])
    if risk_score < 0.25:
        adjustment_scale = 0.35 + (risk_score / 0.25) * 0.60
    elif risk_score < 0.55:
        adjustment_scale = 0.95 + ((risk_score - 0.25) / 0.30) * 0.15
    else:
        adjustment_scale = 1.10 + ((risk_score - 0.55) / 0.45) * 0.25
    adjusted_probability = model_probability * adjustment_scale
    return max(0.0, min(1.0, adjusted_probability))
