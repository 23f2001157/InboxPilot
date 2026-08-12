"""Pipeline orchestrator (Algorithm 1, Section V-C / V-D).

The controller runs the five agents in sequence, passing the *same growing*
:class:`EmailState` object forward exactly as described in Section V-C:

    S <- InputAgent(E)
    if not S.valid: return rejection notice
    S <- TriageAgent(S)
    S <- ContextAgent(S)
    if S.category requires a reply:
        S <- ReplyAgent(S)
        S <- QualityAgent(S)
    return S

Graceful degradation (Section VII): if any agent fails or produces a
low-confidence result, the pipeline still returns the useful information
computed upstream (triage label, extracted deadlines) instead of failing the
whole request.  Optional near-duplicate detection tags repeated messages.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from inboxpilot import config
from inboxpilot.agents.base import Agent
from inboxpilot.agents.context_agent import ContextAgent
from inboxpilot.agents.input_agent import InputAgent
from inboxpilot.agents.quality_agent import QualityAgent
from inboxpilot.agents.reply_agent import ReplyAgent
from inboxpilot.agents.triage_agent import TriageAgent
from inboxpilot.duplicate import DuplicateTracker
from inboxpilot.models import EmailState


class InboxPilotPipeline:
    """Runs the full agentic triage-and-reply workflow on one email.

    Parameters
    ----------
    use_llm:
        Enable LLM-assisted paths (Triage disambiguation, Context enrichment,
        Reply drafting, summaries) when Ollama is available.  Falls back to
        rule-based behaviour automatically when the backend is unreachable.
    detect_duplicates:
        Track seen messages and flag near-duplicates.
    agents:
        Optional custom agent list (override for experiments / A/B tests).
    """

    def __init__(self, use_llm: bool = True, detect_duplicates: bool = False,
                 agents: Optional[List[Agent]] = None):
        self.use_llm = use_llm
        self.detect_duplicates = detect_duplicates
        self.tracker = DuplicateTracker() if detect_duplicates else None
        self.agents: List[Agent] = agents or [
            InputAgent(),
            TriageAgent(use_llm=use_llm),
            ContextAgent(use_llm=use_llm),
            ReplyAgent(use_llm=use_llm),
            QualityAgent(),
        ]

    # ------------------------------------------------------------------
    def process(self, raw_email: str, subject: str = "",
                message_id: Optional[str] = None,
                received_at=None, **meta) -> EmailState:
        """Run the pipeline on one raw email.  Returns the filled EmailState."""
        state = EmailState.from_email(raw_email=raw_email, subject=subject)
        if received_at is not None:
            state.received_at = received_at
        state.meta.update(meta)

        # ---- Input Agent ---------------------------------------------------
        state = self.agents[0].run_tracked(state)
        if not state.valid:
            state.pipeline_status = "rejected"
            state.ended_at = _now()
            return state

        # ---- Triage + Context ----------------------------------------------
        state = self.agents[1].run_tracked(state)     # Triage
        state = self.agents[2].run_tracked(state)     # Context

        # ---- Optional duplicate check ---------------------------------------
        if self.tracker is not None:
            is_dup, matched_id, sim = self.tracker.check(
                message_id, state.cleaned_text
            )
            state.is_duplicate = is_dup
            state.duplicate_of = matched_id or ""
            state.duplicate_similarity = sim

        # ---- Reply (only when category requires one) ------------------------
        if state.reply_required:
            state = self.agents[3].run_tracked(state)     # Reply
            state = self.agents[4].run_tracked(state)     # Quality
        else:
            # No reply needed: informational/low-priority messages get a summary
            # from the Context Agent; the pipeline completes without a draft.
            state.quality_approved = True
            state.pipeline_status = "complete" if not state.needs_manual_review else "escalated"
            state.meta["overall_confidence"] = round(
                (state.triage_confidence + state.context_confidence) / 2.0, 3
            )
            state.ended_at = _now()
            state.trace.append(_trace_skip_reply(state))

        if state.ended_at is None:
            state.ended_at = _now()
        return state

    # ------------------------------------------------------------------
    def process_batch(self, emails: List[Dict], use_llm: Optional[bool] = None) -> List[EmailState]:
        """Process a batch of ``{"subject","body","id"}`` dicts; resets the tracker."""
        if self.tracker is not None:
            self.tracker.reset()
        results = []
        for e in emails:
            results.append(self.process(
                raw_email=e.get("body", ""),
                subject=e.get("subject", ""),
                message_id=e.get("id") or e.get("dataset_id"),
                dataset_id=e.get("dataset_id"),
            ))
        return results


def _now():
    import time
    return time.time()


def _trace_skip_reply(state: EmailState):
    from inboxpilot.models import AgentTrace
    return AgentTrace(
        agent="Reply Agent",
        status="skipped",
        summary="No reply required for an informational/low-priority message.",
        reasons=["Category does not require a reply (Algorithm 1)."],
    )
