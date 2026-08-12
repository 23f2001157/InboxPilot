"""Tone detection (Input Agent) — friendly / formal / informal / neutral."""

from __future__ import annotations

from inboxpilot.nlp.tone import detect_tone, estimate_politeness


def test_polite_text_is_friendly():
    tone, score = detect_tone(
        "Could you please send the report when you have a moment? Thanks so much!")
    assert tone == "friendly"
    assert score > 0.5


def test_assertive_text_is_low_politeness():
    politeness = estimate_politeness("This must be done immediately. Send it now.")
    assert politeness < 0.5


def test_urgent_text_is_low_politeness():
    politeness = estimate_politeness(
        "URGENT: this is critical and needs immediate attention.")
    assert politeness < 0.5


def test_formal_markers():
    tone, _ = detect_tone("Dear Sir, please find attached the signed agreement. Regards,")
    assert tone in ("formal", "friendly")


def test_neutral_fallback():
    tone, _ = detect_tone("The exam timetable has been released on the portal.")
    assert tone in ("neutral", "formal")
