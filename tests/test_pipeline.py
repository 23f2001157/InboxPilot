"""End-to-end pipeline tests (five-agent flow, shared state, trace)."""

from __future__ import annotations

from inboxpilot import InboxPilotPipeline
from inboxpilot.models import Category


def _pipe(**kw):
    kw.setdefault("use_llm", False)
    kw.setdefault("detect_duplicates", False)
    return InboxPilotPipeline(**kw)


def test_all_five_agents_run_and_leave_trace():
    pipe = _pipe()
    st = pipe.process(
        "Could you send the project draft by Friday? Thanks.",
        subject="Draft",
        message_id="e2e",
    )
    agents = [t.agent for t in st.trace]
    for expected in ("Input Agent", "Triage Agent", "Context Agent",
                     "Reply Agent", "Quality Agent"):
        assert expected in agents, f"missing {expected} in trace: {agents}"
    assert st.pipeline_status == "complete"
    assert st.processing_time_ms >= 0


def test_shared_state_flows_into_draft():
    pipe = _pipe()
    st = pipe.process(
        "Please confirm the venue by Friday and send the notes.",
        subject="Venue",
        message_id="flow",
    )
    assert st.category == Category.ACTION_REQUEST
    assert st.deadlines
    assert st.draft_reply


def test_escalation_preserves_trace_and_marks_review():
    pipe = _pipe()
    st = pipe.process("Following up - any update?", message_id="esc")
    assert st.needs_manual_review
    assert st.pipeline_status == "escalated"
    assert not st.draft_reply


def test_dataset_invariant_all_messages_processable():
    from evaluation.benchmark import load_dataset
    dataset = load_dataset()
    pipe = _pipe()
    for e in dataset:
        st = pipe.process(e["body"], subject=e["subject"], message_id=e["id"])
        assert st.category is not None, e["id"]
        assert st.category.value in {c.value for c in Category}, e["id"]
