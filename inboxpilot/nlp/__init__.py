"""Rule-based NLP helpers: dates, entities, tone (Section XI)."""

from inboxpilot.nlp.dates import extract_deadlines
from inboxpilot.nlp.entities import extract_entities
from inboxpilot.nlp.tone import estimate_politeness, estimate_formality, detect_tone

__all__ = [
    "extract_deadlines",
    "extract_entities",
    "estimate_politeness",
    "estimate_formality",
    "detect_tone",
]
