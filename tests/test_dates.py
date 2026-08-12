"""Deadline extraction (Section V-B) — relative and absolute phrases."""

from __future__ import annotations

from datetime import date

from inboxpilot.nlp.dates import extract_deadlines, nearest_deadline


def _days(text):
    dl = nearest_deadline(text)
    return dl.days_from_now if dl else None


def test_tomorrow_is_one_day():
    assert _days("Please submit by tomorrow.") == 1


def test_today_is_zero_days():
    assert _days("Send the draft before end of today.") == 0


def test_bare_weekday_uses_next_occurrence():
    # 2026-08-09 is a Sunday -> next Friday is the 14th.
    assert _days("Deadline is Friday.") == 5


def test_next_weekday_explicit():
    assert _days("The exam is next Monday.") == 1  # 2026-08-10 (Mon after Sun)


def test_next_week_offsets_seven_days():
    assert _days("Submit by next week.") == 7


def test_absolute_date():
    dl = extract_deadlines("The event is on 14/08/2026.")[0]
    assert dl.days_from_now == 5
    assert dl.normalized.startswith("2026-08-14")


def test_month_day_year():
    dl = extract_deadlines("Workshop on August 15, 2026.")[0]
    assert dl.days_from_now == 6


def test_relative_dates_not_dates_in_plain_text():
    assert _days("Thanks for your help today.") is not None  # "today" is a date


def test_no_date_returns_none():
    assert _days("Just a quick hello!") is None


def test_soonest_deadline_preferred():
    dl = nearest_deadline("Submit by next week but confirm by Friday.")
    assert dl is not None
    assert dl.days_from_now == 5  # Friday beats next week
