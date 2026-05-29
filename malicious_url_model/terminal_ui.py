# CLI program UI 

from __future__ import annotations

import sys


ANSI_ENABLED = sys.stdout.isatty()


def style(text: str, *codes: str) -> str:
    if not ANSI_ENABLED or not codes:
        return text
    prefix = "".join(f"\033[{code}m" for code in codes)
    return f"{prefix}{text}\033[0m"


def bold(text: str) -> str:
    return style(text, "1")


def italic(text: str) -> str:
    return style(text, "3")


def dim(text: str) -> str:
    return style(text, "2")


def color_for_level(level: str) -> str:
    if level == "high":
        return "31"
    if level == "medium":
        return "33"
    return "32"


def colorize_level(text: str, level: str) -> str:
    return style(text, "1", color_for_level(level))


def colorize_probability(probability: float) -> str:
    if probability >= 0.65:
        return style(f"{probability:.4f}", "1", "31")
    if probability >= 0.35:
        return style(f"{probability:.4f}", "1", "33")
    return style(f"{probability:.4f}", "1", "32")


def colorize_prediction(label: str) -> str:
    if label == "malicious":
        return style(label.upper(), "1", "31")
    return style(label.upper(), "1", "32")


def section_title(title: str) -> str:
    return bold(title)


def divider() -> str:
    return style("=" * 58, "2")
