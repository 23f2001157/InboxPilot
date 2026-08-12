"""Triage rules (Section V-A): categories, urgency, and the paper's examples."""

from __future__ import annotations

from inboxpilot.agents.input_agent import InputAgent
from inboxpilot.agents.triage_agent import TriageAgent
from inboxpilot.models import Category, EmailState


def _run(body, subject="subject"):
    st = InputAgent().run(EmailState.from_email(body, subject=subject))
    return TriageAgent(use_llm=False).run(st)


def test_paper_example_1_urgent_confirmation():
    st = _run(
        "Please confirm your participation in the event by 5 pm today, "
        "otherwise the slot will be released.",
        "Event confirmation",
    )
    assert st.category == Category.URGENT_REQUEST
    assert st.urgency_score >= 0.6


def test_urgent_deadline_tomorrow():
    st = _run("Please submit the revised draft before 5 pm today.", "Draft")
    assert st.category == Category.URGENT_REQUEST
    assert st.urgency_score >= 0.6


def test_action_request_not_urgent():
    st = _run("Could you share the weekly report when you get a chance? No rush.", "Report")
    assert st.category == Category.ACTION_REQUEST
    assert st.urgency_score < 0.6


def test_meeting_coordination():
    st = _run("Can we reschedule the project meeting to Thursday afternoon?", "Reschedule")
    assert st.category == Category.MEETING_COORDINATION


def test_meeting_tomorrow_is_not_urgent():
    st = _run("Are you available for a short meeting tomorrow at 2 PM?", "Meeting")
    assert st.category == Category.MEETING_COORDINATION
    assert st.urgency_score < 0.6


def test_follow_up():
    st = _run("Following up on the outline. Any update?", "Re: outline")
    assert st.category == Category.FOLLOW_UP


def test_informational_announcement():
    st = _run("The library will remain open until 9 PM on weekdays from next Monday.", "Notice")
    assert st.category == Category.INFORMATIONAL


def test_low_priority_greeting():
    st = _run("Thanks for your help with the presentation today. Really appreciate it!", "Thanks!")
    assert st.category == Category.LOW_PRIORITY


def test_low_pressure_suppresses_urgent_keyword():
    st = _run("Please fill the volunteer form. No deadline, just whenever you can.", "Volunteer")
    assert st.category == Category.ACTION_REQUEST
    assert st.urgency_score < 0.6


def test_confidence_is_recorded():
    st = _run("Please confirm by end of day today.", "Confirm")
    assert st.triage_confidence > 0.5
    assert any("urgency" in r.lower() or "category" in r.lower()
               for r in st.triage_reasons)
