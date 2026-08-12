"""Quality Agent: final checks + confidence aggregation (Section V-B, V-D, XI).

Applies lightweight final-pass checks:
  * length guard on the draft;
  * politeness heuristic (Section XI);
  * consistency: the draft must not contradict an extracted deadline;
  * safety: refuse/toxic content in the input or draft.

It then aggregates the per-agent confidences.  When the aggregate (or any
individual agent's confidence) falls below the escalation threshold the
message is flagged ``needs_manual_review`` instead of being presented as a
final automated answer (Section V-D).
"""

from __future__ import annotations

import time
from typing import List

from inboxpilot import config
from inboxpilot.agents.base import Agent
from inboxpilot.models import EmailState
from inboxpilot.nlp.dates import extract_deadlines
from inboxpilot.nlp.tone import estimate_politeness
from inboxpilot.utils import contains_any, risk_adjust


class QualityAgent(Agent):
    """Review the pipeline output before it reaches the user."""

    name = "Quality Agent"
    description = "Checks the final output for tone, safety, and coherence."

    def run(self, state: EmailState) -> EmailState:
        started = time.time()
        issues: List[str] = []
        escalation: List[str] = []

        # ---- Safety: refuse toxic input -------------------------------------
        toxic = contains_any(state.cleaned_text, config.TOXIC_TERMS)
        if toxic:
            issues.append(f"Input contains potentially harmful language ({toxic[0]}).")
            escalation.append("toxic_input")
            state.draft_reply = ""
            state.quality_issues = issues
            state.needs_manual_review = True
            state.escalation_reasons = escalation
            state.quality_approved = False
            state.pipeline_status = "escalated"
            self._record(state, "escalated",
                         "Blocked: potentially harmful input detected.",
                         issues, started)
            return state

        # ---- Draft present? ------------------------------------------------
        if not state.draft_reply:
            escalation.append("low_confidence")
            state.quality_issues = issues
            state.needs_manual_review = True
            state.escalation_reasons = escalation
            state.quality_approved = False
            state.pipeline_status = "escalated"
            self._record(state, "escalated",
                         "No draft produced; manual review required.",
                         ["No reply could be drafted safely."], started)
            return state

        # ---- Length guard ----------------------------------------------------
        words = state.draft_reply.split()
        if len(words) > config.MAX_DRAFT_WORDS:
            issues.append(f"Draft too long ({len(words)} words; cap {config.MAX_DRAFT_WORDS}).")
            state.draft_reply = " ".join(words[: config.MAX_DRAFT_WORDS]) + " ..."
        elif len(words) < config.MIN_DRAFT_WORDS:
            issues.append("Draft is too short to be a useful reply.")

        # ---- Politeness -------------------------------------------------------
        politeness = estimate_politeness(state.draft_reply)
        if politeness < 0.50:
            issues.append(
                "Draft may read as abrupt; consider a polite opener or 'please'."
            )

        # ---- Consistency with extracted deadlines -----------------------------
        if state.deadlines:
            soonest = min(
                (d for d in state.deadlines if d.days_from_now is not None),
                key=lambda d: d.days_from_now,
                default=None,
            )
            # Rule-template drafts embed the exact normalized deadline (e.g.
            # "2026-08-09 (Sunday)"); re-parsing that text would resolve the
            # weekday to its *next* occurrence and create a false contradiction.
            embedded = soonest.normalized in state.draft_reply if soonest else False
            if soonest is not None and not embedded:
                for d in extract_deadlines(state.draft_reply):
                    if d.days_from_now is not None and d.days_from_now > soonest.days_from_now + 3:
                        issues.append(
                            f"Draft mentions '{d.raw}' which is later than the "
                            f"stated deadline ({soonest.normalized})."
                        )
                        escalation.append("low_confidence")
                        break

        # ---- Confidence aggregation -------------------------------------------
        scores = [state.triage_confidence, state.context_confidence]
        if state.reply_source != "none":
            scores.append(state.reply_confidence)
        overall = (sum(scores) / len(scores)) if scores else 0.0

        if overall < config.CONFIDENCE_ESCALATION_THRESHOLD or \
                any(s < config.CONFIDENCE_ESCALATION_THRESHOLD for s in scores):
            escalation.append("low_confidence")

        if state.reply_confidence < config.CONFIDENCE_VERBOSE_THRESHOLD:
            issues.append("Reply confidence is low; verify the draft before sending.")

        # ---- Final flags --------------------------------------------------------
        # On low-confidence escalation the paper says the Quality Agent
        # *suppresses* the automatic draft and shows the partial analysis
        # instead of a potentially misleading reply (Section V-D, VIII).
        if "low_confidence" in escalation:
            state.draft_reply = ""

        state.quality_issues = issues
        state.escalation_reasons = escalation
        state.needs_manual_review = bool(escalation)
        state.quality_approved = (not issues and not escalation) or (
            not escalation and not any("contradict" in i for i in issues)
        )
        state.pipeline_status = "escalated" if escalation else "complete"
        state.meta["overall_confidence"] = round(overall, 3)
        state.ended_at = time.time()

        status = "escalated" if escalation else "ok"
        summary = (
            "Flagged for manual review (low confidence)."
            if escalation else
            f"Approved draft ({len(words)} words, {len(issues)} minor note(s))."
        )
        self._record(state, status, summary,
                     issues + escalation, started)
        return state
