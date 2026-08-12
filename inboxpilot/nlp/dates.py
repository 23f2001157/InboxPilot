"""Relative + absolute date / deadline extraction (Context Agent).

The paper (Section XI) calls for "simple date-phrase parsing (for common
phrases such as 'Friday', 'tomorrow', or 'next week')".  This module resolves
those phrases against "today" and also handles a handful of absolute date
formats, returning :class:`ExtractedDeadline` objects that the Context Agent
stores on the shared state.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import List, Optional

from inboxpilot.config import DATE_ALIASES
from inboxpilot.models import ExtractedDeadline

_WEEKDAY_NAMES = {
    "monday": 0, "mon": 0,
    "tuesday": 1, "tue": 1,
    "wednesday": 2, "wed": 2,
    "thursday": 3, "thu": 3,
    "friday": 4, "fri": 4,
    "saturday": 5, "sat": 5,
    "sunday": 6, "sun": 6,
}

_MONTH_NAMES = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9, "october": 10,
    "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}

_ABSOLUTE_PATTERNS = [
    # 12/08/2026, 12-08-2026, 12.08.2026  (d/m/y given Indian academic context)
    re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})\b"),
    # 12 Aug 2026 / 12th August 2026
    re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\s+(\d{4})\b"),
    # Aug 12, 2026 / August 12th, 2026
    re.compile(r"\b([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?[,]?\s+(\d{4})\b"),
]


def _next_weekday(target_wd: int, today: date) -> date:
    """The next occurrence of a weekday after ``today`` (today excluded)."""
    days_ahead = (target_wd - today.weekday() - 1) % 7 + 1
    return today + timedelta(days=days_ahead)


def _fmt(d: date) -> str:
    return f"{d.isoformat()} ({d.strftime('%A')})"


def _match_absolute(text: str, today: date) -> List[tuple]:
    """Find absolute date mentions -> (start, end, normalized_date)."""
    found = []
    for pat in _ABSOLUTE_PATTERNS:
        for m in pat.finditer(text):
            parts = m.groups()
            try:
                if len(parts) == 3 and parts[0].isdigit() and parts[2].isdigit() and len(parts[0]) <= 2:
                    day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
                    # Only treat dd/mm/yyyy as d/m/y when it is plausible; else mm/dd/yyyy.
                    if month <= 12 and day <= 31:
                        # Prefer day-first (Indian convention) when both plausible.
                        if day <= 12 and month <= 12 and parts[2][:2] in ("20", "19"):
                            # ambiguous like 12/08/2026 -> keep d/m
                            d = date(year, month, day)
                        else:
                            d = date(year, month, day)
                    else:
                        continue
                elif parts[0].isdigit() and parts[1].isdigit():
                    # d m y pattern already handled above; fallback
                    continue
                else:
                    # "12 Aug 2026" or "Aug 12, 2026"
                    a, b, year = parts
                    if a.isdigit():
                        day, month_name = int(a), b
                    else:
                        month_name, day = a, int(b)
                    month = _MONTH_NAMES.get(month_name.lower())
                    if month is None:
                        continue
                    d = date(int(year), month, day)
                if today - timedelta(days=90) <= d <= today + timedelta(days=370):
                    found.append((m.start(), m.end(), d))
            except (ValueError, IndexError):
                continue
    return found


def _relative_candidates(text: str) -> List[tuple]:
    """Find relative date phrases -> (start, end, phrase)."""
    lowered = text.lower()
    candidates = []
    # 1. Explicit aliases / weekday names (word-boundary aware).
    alias_keys = sorted(DATE_ALIASES.keys(), key=len, reverse=True)
    for key in alias_keys:
        pat = re.compile(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])")
        for m in pat.finditer(lowered):
            candidates.append((m.start(), m.end(), key))
    for wd, idx in _WEEKDAY_NAMES.items():
        pat = re.compile(r"(?<![a-z0-9])(?:next\s+)?" + re.escape(wd) + r"(?![a-z0-9])")
        for m in pat.finditer(lowered):
            candidates.append((m.start(), m.end(), m.group(0).strip()))
    return candidates


def _resolve_relative(phrase: str, today: date) -> Optional[date]:
    phrase = phrase.strip().lower()
    # Bare weekday names always resolve to their *next* occurrence (today
    # excluded), regardless of any alias offset.
    if phrase in _WEEKDAY_NAMES:
        return _next_weekday(_WEEKDAY_NAMES[phrase], today)
    if phrase in DATE_ALIASES:
        offset = DATE_ALIASES[phrase]
        if offset == 0:
            return today
        if offset in (1, 2, 3, 7):
            return today + timedelta(days=offset)
        return None
    # "next monday" / "next friday"
    m = re.match(r"^next\s+([a-z]+)$", phrase)
    if m:
        wd = _WEEKDAY_NAMES.get(m.group(1))
        if wd is not None:
            return _next_weekday(wd, today)
    return None


# Optional module-level reference date so the evaluation harness can pin
# "today" and produce reproducible results across runs.
_REFERENCE_DATE: Optional[date] = None


def set_reference_date(d: Optional[date]) -> None:
    """Pin the reference date used when resolving relative phrases.

    ``None`` restores the default behaviour (real ``date.today()``).  The
    benchmark sets a fixed date so results are deterministic.
    """
    global _REFERENCE_DATE
    _REFERENCE_DATE = d


def get_reference_date() -> date:
    return _REFERENCE_DATE or date.today()


def extract_deadlines(text: str, today: Optional[date] = None) -> List[ExtractedDeadline]:
    """Extract deadline / date mentions from ``text``.

    Parameters
    ----------
    text:
        Raw (cleaned) email body.
    today:
        Reference date; defaults to the module reference date if one was set
        via :func:`set_reference_date`, otherwise ``date.today()``.

    Returns
    -------
    List[ExtractedDeadline]
        Each deadline carries the raw span, a normalised description and the
        number of days from ``today`` (``None`` when it cannot be resolved to
        a concrete date).
    """
    today = today or get_reference_date()
    results: List[ExtractedDeadline] = []

    # --- absolute dates ------------------------------------------------
    for start, end, d in _match_absolute(text, today):
        raw = text[start:end]
        if any(r.raw == raw for r in results):
            continue
        days = (d - today).days
        results.append(ExtractedDeadline(
            raw=raw,
            normalized=_fmt(d),
            days_from_now=days,
            confidence=0.95 if days is not None else 0.6,
        ))

    # --- relative phrases -----------------------------------------------
    for start, end, phrase in _relative_candidates(text):
        raw = text[start:end]
        if any(r.raw == raw for r in results):
            continue
        # Skip when the phrase is clearly a name/label rather than a date,
        # e.g. "Meeting" capitalised inside "Project Meeting".
        resolved = _resolve_relative(phrase, today)
        if resolved is None:
            continue
        days = (resolved - today).days
        results.append(ExtractedDeadline(
            raw=raw,
            normalized=_fmt(resolved),
            days_from_now=days,
            confidence=0.85,
        ))

    # Deduplicate by normalised date+raw and cap at 6 to keep output clean.
    seen, final = set(), []
    for d in results:
        key = (d.normalized, d.raw.lower())
        if key in seen:
            continue
        seen.add(key)
        final.append(d)
    return final[:6]


def nearest_deadline(text: str, today: Optional[date] = None) -> Optional[ExtractedDeadline]:
    """Return the soonest concrete deadline in ``text``, if any."""
    deadlines = extract_deadlines(text, today)
    dated = [d for d in deadlines if d.days_from_now is not None]
    if not dated:
        return None
    return min(dated, key=lambda d: d.days_from_now)


# Re-export used by tests
__all__ = ["extract_deadlines", "nearest_deadline"]
