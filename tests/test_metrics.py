"""Evaluation metrics (Section XII) on a tiny labelled slice."""

from __future__ import annotations

from inboxpilot import InboxPilotPipeline
from evaluation.metrics import compute_metrics, deadline_matches, entity_matches
from evaluation.benchmark import load_dataset

PIPE = InboxPilotPipeline(use_llm=False, detect_duplicates=False)


def _states(dataset):
    return [PIPE.process(e["body"], subject=e["subject"], message_id=e["id"])
            for e in dataset]


def test_metrics_compute_without_error():
    dataset = load_dataset()[:10]
    result = compute_metrics(_states(dataset), dataset, {}, llm_used=False)
    assert result.n == 10
    assert 0.0 <= result.triage_accuracy <= 1.0
    assert 0.0 <= result.deadline_recall <= 1.0
    assert result.processing_mean_ms >= 0
    assert result.explainability_score > 0


def test_deadline_fuzzy_match():
    predicted = [{"raw": "Friday", "normalized": "2026-08-14 (Friday)"}]
    assert deadline_matches("Friday", predicted)
    assert not deadline_matches("Monday", predicted)


def test_entity_fuzzy_match():
    predicted = [{"value": "Prof. Meera Krishnan"}]
    assert entity_matches("Meera Krishnan", predicted)
    assert not entity_matches("Arjun", predicted)


def test_reply_relevance_scores():
    from inboxpilot.agents.reply_agent import ReplyAgent
    from inboxpilot.agents.input_agent import InputAgent
    from inboxpilot.models import EmailState

    st = InputAgent().run(EmailState.from_email(
        "Please submit the draft by tomorrow.\n\nThanks,\nRavi"))
    from inboxpilot.agents.context_agent import ContextAgent
    st = ContextAgent(use_llm=False).run(st)
    st.draft_reply = "Thank you for reaching out. I will submit the draft by tomorrow."
    st.needs_manual_review = False
    assert ReplyAgent._has_reply_anchor(st)  # action 'submit' anchors
