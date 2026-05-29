# Feature extraction from the url

from __future__ import annotations

import ipaddress
import math
import re
from urllib.parse import parse_qsl, urlsplit


FEATURE_SCHEMA_NAME = "url_only"
FEATURE_SCHEMA_VERSION = 3

SUSPICIOUS_TOKENS = (
    "login",
    "verify",
    "update",
    "secure",
    "account",
    "bank",
    "confirm",
    "signin",
    "bonus",
    "free",
    "crypto",
    "wallet",
    "reset",
    "password",
    "token",
    "admin",
    "auth",
    "webscr",
    "ebayisapi",
    "paypal",
)

SUSPICIOUS_TLDS = {
    "biz",
    "click",
    "country",
    "download",
    "gq",
    "loan",
    "ml",
    "mom",
    "review",
    "support",
    "tk",
    "top",
    "work",
    "xyz",
}

SHORTENERS = (
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "is.gd",
    "ow.ly",
    "buff.ly",
    "cutt.ly",
)

FEATURE_NAMES = [
    "url_length",
    "host_length",
    "primary_domain_length",
    "subdomain_length",
    "path_length",
    "query_length",
    "fragment_length",
    "letter_count",
    "digit_count",
    "digit_ratio",
    "special_char_ratio",
    "unique_char_ratio",
    "full_url_entropy",
    "domain_entropy",
    "longest_token_length",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "slash_count",
    "question_mark_count",
    "equals_count",
    "ampersand_count",
    "at_count",
    "hash_count",
    "percent_count",
    "semicolon_count",
    "subdomain_count",
    "path_segment_count",
    "query_param_count",
    "https_flag",
    "has_port_flag",
    "has_credentials_flag",
    "ip_host_flag",
    "shortener_flag",
    "punycode_flag",
    "suspicious_tld_flag",
    "suspicious_token_count",
    "suspicious_host_token_count",
    "suspicious_path_token_count",
    "host_digit_ratio",
    "tld_length",
    "long_host_flag",
    "long_url_flag",
    "double_slash_path_flag",
]


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _normalized_url(url: str) -> str:
    stripped = url.strip()
    if not stripped:
        return ""

    lowered = stripped.lower()
    if stripped.startswith("//"):
        return f"http:{stripped}"
    if "://" not in stripped and not lowered.startswith(("mailto:", "javascript:", "data:")):
        return f"http://{stripped}"
    return stripped


def _tokenize(text: str) -> list[str]:
    return [token for token in re.split(r"[^a-z0-9]+", text.lower()) if token]


def _entropy(text: str) -> float:
    if not text:
        return 0.0

    counts: dict[str, int] = {}
    for character in text:
        counts[character] = counts.get(character, 0) + 1

    length = len(text)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _is_ip_host(host: str) -> int:
    try:
        ipaddress.ip_address(host)
        return 1
    except ValueError:
        return 0


def _split_host_labels(host: str) -> tuple[str, str, str]:
    labels = [label for label in host.split(".") if label]
    if not labels:
        return "", "", ""
    if len(labels) == 1:
        return labels[0], "", labels[0]

    tld = labels[-1]
    primary_domain = labels[-2]
    subdomain = ".".join(labels[:-2])
    return primary_domain, subdomain, tld


def extract_feature_mapping(url: str) -> dict[str, float]:
    # Build feature mapping for a singular url
    normalized_url = _normalized_url(url)
    parsed = urlsplit(normalized_url)

    raw_url = url.strip()
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    fragment = parsed.fragment or ""
    lower_url = normalized_url.lower()
    lower_host = host.lower()
    lower_path = path.lower()

    primary_domain, subdomain, tld = _split_host_labels(host)
    path_segments = [segment for segment in path.split("/") if segment]
    query_params = parse_qsl(query, keep_blank_values=True)

    digit_count = sum(character.isdigit() for character in raw_url)
    host_digit_count = sum(character.isdigit() for character in host)
    letter_count = sum(character.isalpha() for character in raw_url)
    special_char_count = sum(character in "-_=?&%@" for character in raw_url)
    url_tokens = _tokenize(lower_url)
    host_tokens = _tokenize(lower_host)
    path_tokens = _tokenize(lower_path)
    longest_token_length = max((len(token) for token in url_tokens), default=0)
    full_url_entropy = _entropy(raw_url.lower())
    domain_entropy = _entropy(host)

    try:
        has_port_flag = 1.0 if parsed.port is not None else 0.0
    except ValueError:
        has_port_flag = 1.0 if ":" in parsed.netloc.rsplit("@", 1)[-1] else 0.0

    feature_mapping = {
        "url_length": float(len(raw_url)),
        "host_length": float(len(host)),
        "primary_domain_length": float(len(primary_domain)),
        "subdomain_length": float(len(subdomain)),
        "path_length": float(len(path)),
        "query_length": float(len(query)),
        "fragment_length": float(len(fragment)),
        "letter_count": float(letter_count),
        "digit_count": float(digit_count),
        "digit_ratio": _safe_divide(digit_count, len(raw_url)),
        "special_char_ratio": _safe_divide(special_char_count, len(raw_url)),
        "unique_char_ratio": _safe_divide(len(set(raw_url.lower())), len(raw_url)),
        "full_url_entropy": full_url_entropy,
        "url_entropy": full_url_entropy,
        "domain_entropy": domain_entropy,
        "host_entropy": domain_entropy,
        "longest_token_length": float(longest_token_length),
        "dot_count": float(raw_url.count(".")),
        "hyphen_count": float(raw_url.count("-")),
        "underscore_count": float(raw_url.count("_")),
        "slash_count": float(raw_url.count("/")),
        "question_mark_count": float(raw_url.count("?")),
        "equals_count": float(raw_url.count("=")),
        "ampersand_count": float(raw_url.count("&")),
        "at_count": float(raw_url.count("@")),
        "hash_count": float(raw_url.count("#")),
        "percent_count": float(raw_url.count("%")),
        "semicolon_count": float(raw_url.count(";")),
        "subdomain_count": float(max(0, len([part for part in subdomain.split(".") if part]))),
        "path_segment_count": float(len(path_segments)),
        "query_param_count": float(len(query_params)),
        "https_flag": 1.0 if parsed.scheme.lower() == "https" else 0.0,
        "has_port_flag": has_port_flag,
        "has_credentials_flag": 1.0 if parsed.username is not None or "@" in parsed.netloc else 0.0,
        "ip_host_flag": float(_is_ip_host(host)),
        "shortener_flag": 1.0 if any(host == shortener or host.endswith(f".{shortener}") for shortener in SHORTENERS) else 0.0,
        "punycode_flag": 1.0 if "xn--" in host else 0.0,
        "suspicious_tld_flag": 1.0 if tld in SUSPICIOUS_TLDS else 0.0,
        "suspicious_token_count": float(sum(token in SUSPICIOUS_TOKENS for token in url_tokens)),
        "suspicious_host_token_count": float(sum(token in SUSPICIOUS_TOKENS for token in host_tokens)),
        "suspicious_path_token_count": float(sum(token in SUSPICIOUS_TOKENS for token in path_tokens)),
        "host_digit_ratio": _safe_divide(host_digit_count, len(host)),
        "tld_length": float(len(tld)),
        "long_host_flag": 1.0 if len(host) >= 25 else 0.0,
        "long_url_flag": 1.0 if len(raw_url) >= 75 else 0.0,
        "double_slash_path_flag": 1.0 if "//" in path.lstrip("/") else 0.0,
    }
    return feature_mapping


def extract_features(url: str, feature_names: list[str] | tuple[str, ...] | None = None) -> list[float]:
    # convert string into vector by features
    selected_names = FEATURE_NAMES if feature_names is None else list(feature_names)
    feature_mapping = extract_feature_mapping(url)
    missing = [name for name in selected_names if name not in feature_mapping]
    if missing:
        raise ValueError(f"Unknown feature names requested: {missing}")
    return [float(feature_mapping[name]) for name in selected_names]
