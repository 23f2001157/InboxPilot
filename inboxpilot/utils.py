"""Small shared helpers used across agents."""

from __future__ import annotations

import re
from typing import List, Optional

from inboxpilot import config


def normalize_text(text: str) -> str:
    """Normalise whitespace and common unicode artifacts."""
    if not text:
        return ""
    # Normalise common typographic characters to ASCII where safe.
    text = (
        text.replace("’", "'").replace("‘", "'")
        .replace("“", '"').replace("”", '"')
        .replace("–", "-").replace("—", "-")
        .replace(" ", " ")
    )
    # Collapse Windows / Mac line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Replace HTML line breaks that often appear in pasted email.
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</p>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    # Collapse runs of blank lines.
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    # Collapse horizontal whitespace runs (but keep single newlines).
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(lines).strip()


def tokenize(text: str) -> List[str]:
    """Lower-cased word tokens (used for matching, similarity, etc.)."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def contains_any(text: str, phrases: List[str]) -> List[str]:
    """Return the phrases from ``phrases`` present (word-boundary aware) in text."""
    lowered = text.lower()
    hits = []
    for phrase in phrases:
        # Word-boundary aware match, tolerant of common punctuation.
        pattern = r"(?<![a-z0-9])" + re.escape(phrase.lower()) + r"(?![a-z0-9])"
        if re.search(pattern, lowered):
            hits.append(phrase)
    return hits


def jaccard_similarity(a: str, b: str) -> float:
    """Token-set Jaccard similarity between two texts (for duplicate handling)."""
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def risk_adjust(base: float, delta: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Add a signed delta to a confidence/score and clamp to [lo, hi]."""
    return clamp(base + delta, lo, hi)


def first_cap(text: str) -> str:
    """Capitalise the first letter of a sentence (for draft polish)."""
    if not text:
        return text
    return text[0].upper() + text[1:]
