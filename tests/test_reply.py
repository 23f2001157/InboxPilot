"""Reply generation + escalation (Sections V-C, VI, VIII)."""

from __future__ import annotations

from inboxpilot import InboxPilotPipeline


def _draft(body, subject="subject", message_id="t"):
    pipe = InboxPilotPipeline(use_llm=False, detect_duplicates=False)
    return pipe.process(body, subject=subject, message_id=message_id)


def test_urgent_request_draft_includes_deadline():
    st = _draft("Please submit the revised draft before 5 pm today.")
    assert st.draft_reply
    # Rule templates embed the normalised date (2026-08-09 = "today").
    assert "2026-08-09" in st.draft_reply


def test_meeting_draft_proposes_time():
    st = _draft("Can we reschedule our project meeting to Thursday afternoon?")
    assert st.draft_reply
    assert "thursday" in st.draft_reply.lower()
    assert not st.needs_manual_review


def test_follow_up_with_context_drafts():
    st = _draft("Following up on the project outline I requested. Any update?\n\nMeera",
                message_id="t-fup")
    assert st.draft_reply  # anchored via the sign-off name entity


def test_no_context_follow_up_escalates():
    # Paper's Section VIII escalation walkthrough.
    st = _draft("Following up - any update?", message_id="t-nocontext")
    assert st.needs_manual_review is True
    assert st.draft_reply == ""


def test_informational_suppresses_reply():
    st = _draft("The library will remain open until 9 PM on weekdays.", "Notice")
    assert not st.reply_required  # no reply needed for a notice
    assert st.reply_source in ("", "none")
    assert st.summary  # a summary is generated instead


def test_duplicate_detection_flags():
    body = ("Hi, can we reschedule our project meeting to Thursday afternoon? "
            "I have a class on Wednesday.\n\nThanks,\nNikhil")
    pipe = InboxPilotPipeline(use_llm=False, detect_duplicates=True)
    pipe.process(body, message_id="a")
    second = pipe.process(body, message_id="b")
    assert second.is_duplicate


def test_rule_draft_embeds_soonest_deadline():
    st = _draft("Please send it today.", message_id="t-cons")
    assert st.draft_reply
    assert "2026-08-09" in st.draft_reply  # "today" normalised to the pinned date
