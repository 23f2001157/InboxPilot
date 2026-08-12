"""Shared pytest fixtures.

Pins the reference date so relative phrases ("today", "Friday") resolve
deterministically across the suite, and exposes a ready-to-use pipeline.
"""

from __future__ import annotations

from datetime import date

import pytest

from inboxpilot import InboxPilotPipeline
from inboxpilot.nlp.dates import set_reference_date

# A Sunday; "today" = 2026-08-09, next Friday = 2026-08-14.
REFERENCE_DATE = date(2026, 8, 9)


@pytest.fixture(autouse=True)
def _pinned_date():
    set_reference_date(REFERENCE_DATE)
    yield
    set_reference_date(None)


@pytest.fixture
def pipeline():
    return InboxPilotPipeline(use_llm=False, detect_duplicates=True)


def process(pipeline, body, subject="test", **kwargs):
    return pipeline.process(body, subject=subject, message_id=kwargs.pop("message_id", "t"), **kwargs)
