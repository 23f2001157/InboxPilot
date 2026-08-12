"""Tone / politeness / formality heuristics.

Used by the Reply Agent (to match the sender's tone) and the Quality Agent
(as a lightweight politeness check, Section XI).
"""

from __future__ import annotations

from typing import Dict, Tuple

from inboxpilot.config import POLITE_PHRASES

_FORMAL_MARKERS = [
    "dear", "sincerely", "regards", "kindly", "i would", "i am writing",
    "we would", "hereby", "please find", "should you", "further to",
    "please be informed", "yours sincerely", "best regards",
]

_INFORMAL_MARKERS = [
    "hey", "hi!", "thanks!", "cheers", "lmk", "btw", "awesome", "great!",
    "no worries", "ping", "quick", "sure thing", "no prob",
]

_FRIENDLY_MARKERS = [
    "hope", "please", "thanks", "thank you", "appreciate", "great", "glad",
    "look forward", "happy", "best", "cheers", "kindly",
]


def estimate_politeness(text: str) -> float:
    """0..1 politeness estimate based on marker density and tone words."""
    if not text:
        return 0.0
    lowered = text.lower()
    hits = sum(1 for p in POLITE_PHRASES if p in lowered)
    base = 0.35
    score = base + min(hits, 5) * 0.12
    # Punctuation/imperative penalties.
    if "!" in text and len(text) < 120:
        score -= 0.05
    score += 0.05 if any(m in lowered for m in _FRIENDLY_MARKERS) else 0.0
    return max(0.0, min(1.0, score))


def estimate_formality(text: str) -> float:
    """0..1 formality estimate (0 = informal, 1 = formal)."""
    if not text:
        return 0.0
    lowered = text.lower()
    formal = sum(1 for m in _FORMAL_MARKERS if m in lowered)
    informal = sum(1 for m in _INFORMAL_MARKERS if m in lowered)
    if formal + informal == 0:
        return 0.5
    return max(0.0, min(1.0, formal / (formal + informal)))


def detect_tone(text: str) -> Tuple[str, float]:
    """Return (tone_label, confidence) for the message.

    tone_label in {"formal", "informal", "neutral", "friendly"}.
    """
    formality = estimate_formality(text)
    politeness = estimate_politeness(text)
    lowered = text.lower()
    if formality >= 0.6:
        return "formal", 0.6 + formality * 0.3
    if any(m in lowered for m in _FRIENDLY_MARKERS) and politeness >= 0.5:
        return "friendly", 0.6 + politeness * 0.3
    if any(m in lowered for m in _INFORMAL_MARKERS):
        return "informal", 0.7
    return "neutral", 0.6


def tone_to_reply_style(tone: str) -> str:
    """Map a detected tone to a style directive for the Reply Agent."""
    return {
        "formal": "formal and polite",
        "friendly": "friendly and warm",
        "informal": "casual but still polite",
        "neutral": "professional and neutral",
    }.get(tone, "professional and neutral")
