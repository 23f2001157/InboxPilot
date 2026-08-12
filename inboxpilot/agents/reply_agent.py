"""Reply Agent: context-aware draft replies (Section V-B, XI).

Two modes:
  * **rule templates** — deterministic, fully explainable drafts assembled
    from the Context Agent's output, matched to the sender's tone;
  * **LLM drafts** — when Ollama is available, a structured prompt drafts a
    first-person reply that never invents facts.  If the prompt returns the
    ``NEEDS_REVIEW`` sentinel (insufficient context), the agent lowers its
    confidence so the Quality Agent escalates to manual review
    (Section V-D and VIII, walkthrough example 3).
"""

from __future__ import annotations

import re
import time
from typing import List

from inboxpilot import config
from inboxpilot.agents.base import Agent
from inboxpilot.llm.backend import get_backend
from inboxpilot.llm.prompts import reply_prompt
from inboxpilot.models import Category, EmailState
from inboxpilot.nlp.tone import detect_tone, tone_to_reply_style
from inboxpilot.utils import first_cap, risk_adjust

_NEEDS_REVIEW = "NEEDS_REVIEW"

_GENERIC_STATUS_QUESTION = re.compile(
    r"\bany\s+(?:update|news|response|progress|status|word)\b",
    re.IGNORECASE,
)


def _is_generic_status_question(q: str) -> bool:
    """True for empty-status chases like "any update?" / "any news?",
    including inside a longer sentence ("Following up - any update?")."""
    q = q.strip()
    if _GENERIC_STATUS_QUESTION.search(q):
        return True
    return bool(re.fullmatch(r"(?:just\s+)?checking\s+in[\s!?]*", q, re.IGNORECASE))

# Verbs that imply a concrete deliverable/commitment the user can promise.
# A bare status word like "update" in "any update?" is NOT one of these, so a
# follow-up with no context correctly escalates (paper's walkthrough example 3).
_DELIVERABLE_ACTIONS = {
    "send", "submit", "share", "upload", "attach", "provide", "prepare",
    "finalize", "fill", "complete", "forward", "review", "approve", "sign",
    "register", "rework", "reschedule", "schedule", "attend", "confirm",
    "return",
}


class ReplyAgent(Agent):
    """Generate a suitable response draft for reply-requiring categories."""

    name = "Reply Agent"
    description = "Generates a suitable response draft."

    def __init__(self, use_llm: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.use_llm = use_llm

    def run(self, state: EmailState) -> EmailState:
        started = time.time()

        if not state.reply_required:
            state.reply_source = "none"
            state.reply_confidence = 0.0
            self._record(state, "skipped",
                         "Category does not require a reply; skipped.",
                         ["No reply required for this category."], started)
            return state

        reasons: List[str] = []
        anchor = self._has_reply_anchor(state)
        tone, _ = detect_tone(state.cleaned_text)

        # --- LLM draft first (best quality), fall back to rules -------------
        draft = ""
        source = ""
        if self.use_llm:
            backend = get_backend()
            if backend.is_available():
                llm_draft = backend.complete(
                    reply_prompt(
                        cleaned_text=state.cleaned_text,
                        subject=state.subject,
                        category=state.category.value,
                        urgency=state.urgency_score,
                        intent=state.intent,
                        deadlines=[d.raw for d in state.deadlines],
                        entities=[e.value for e in state.entities],
                        questions=state.questions,
                        tone=tone_to_reply_style(tone),
                    )
                )
                if llm_draft and _NEEDS_REVIEW not in llm_draft.upper():
                    draft = llm_draft.strip()
                    source = "llm"
                    reasons.append(f"LLM ({backend.model}) generated the draft.")
                    state.meta["llm_reply_model"] = backend.model
                else:
                    reasons.append("LLM returned NEEDS_REVIEW (insufficient context).")

        if not draft:
            draft = self._rule_draft(state, tone)
            if draft:
                source = "rule_template"
                reasons.append("Rule template generated the draft.")

        # --- Confidence --------------------------------------------------------
        if not draft:
            state.draft_reply = ""
            state.reply_source = "none"
            state.reply_confidence = 0.15
            state.reply_reasons = [
                "No context available to draft a helpful reply; needs manual review.",
            ]
            self._record(state, "escalated",
                         "No safe draft possible; flagged for manual review.",
                         state.reply_reasons, started)
            return state

        state.draft_reply = draft
        state.reply_source = source
        state.reply_confidence = self._confidence(state, anchor, source)
        state.reply_reasons = reasons
        self._record(state, "ok",
                     f"Drafted reply ({source}, {len(draft.split())} words).",
                     reasons + [f"Tone matched: {tone}."], started)
        return state

    # ------------------------------------------------------------------
    @staticmethod
    def _has_reply_anchor(state: EmailState) -> bool:
        """Is there enough concrete context to draft a *safe* reply?

        Bare signal words ("update", "check") do not count — otherwise the
        paper's "Following up – any update?" example would get a generic
        reply instead of the intended manual-review escalation.
        """
        if state.deadlines:
            return True
        if any(e.kind in ("name", "project", "org") for e in state.entities):
            return True
        if any(a in _DELIVERABLE_ACTIONS for a in state.action_phrases):
            return True
        if state.category == Category.MEETING_COORDINATION:
            return True
        # A content-bearing question ("have you started your part?",
        # "could you confirm the venue for Thursday?") is an anchor; a generic
        # status chase ("any update?", "any news?") is not.
        if any(not _is_generic_status_question(q) for q in state.questions):
            return True
        return False

    def _rule_draft(self, state: EmailState, tone: str) -> str:
        cat = state.category
        deadline = self._deadline_text(state)
        action = self._action_text(state)
        contact = self._contact_text(state)

        if cat == Category.MEETING_COORDINATION:
            preferred = self._preferred_meeting_date(state)
            if preferred:
                return (
                    f"Thank you for the scheduling request. I can make myself "
                    f"available on {preferred}. Please let me know the time that "
                    f"works best for you."
                )
            if state.questions:
                return (
                    "Thank you for the message. I am happy to coordinate on "
                    "this; please let me know what time suits you best."
                )
            return (
                "Thank you for the meeting request. Please send over a few "
                "time slots that work for you and I will confirm one."
            )

        if cat in (Category.URGENT_REQUEST, Category.ACTION_REQUEST):
            lead = "Thank you for the urgent note" if cat == Category.URGENT_REQUEST \
                else "Thank you for reaching out"
            if action and deadline:
                return f"{lead}. I will {action} by {deadline}."
            if action:
                return f"{lead}. I will {action} and follow up with you shortly."
            if deadline:
                return f"{lead}. I will get back to you by {deadline} with an update."
            if state.questions:
                return f"{lead}. I will review the questions and reply shortly."
            return first_cap(
                f"{lead}, I will take care of this and respond as soon as I can."
            )

        if cat == Category.FOLLOW_UP:
            if deadline:
                return (
                    f"Thanks for following up. I am on track and will provide "
                    f"an update by {deadline}."
                )
            if any(not _is_generic_status_question(q) for q in state.questions):
                return "Thanks for following up — I will get back to you on this shortly."
            if action:
                return "Thanks for the reminder. I am working on it and will update you soon."
            # Anchored follow-up with no specific deliverable to promise.
            # (Unanchored follow-ups are escalated by run() before reaching here,
            # which is the paper's "Following up – any update?" behaviour.)
            return "Thanks for following up. I will get back to you shortly with an update."

        # Fallback.
        return "Thank you for your message. I will review it and respond shortly."

    _MEETING_TARGET_RE = re.compile(
        r"\b(?:reschedule|move|shift|postpone|push|change)\b[^.!?]{0,60}?"
        r"\b(?:to|for)\s+(?:the\s+)?"
        r"(monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
        r"tomorrow|next week)\b",
        re.IGNORECASE,
    )

    @classmethod
    def _preferred_meeting_date(cls, state: EmailState) -> str:
        """For reschedule requests, propose the *target* day ("reschedule ...
        to Thursday"), not the day the sender is unavailable.  Falls back to
        the soonest deadline otherwise."""
        m = cls._MEETING_TARGET_RE.search(state.cleaned_text)
        if m:
            target = m.group(1).lower()
            for d in state.deadlines:
                if target in d.raw.lower():
                    return d.normalized if d.days_from_now is not None else d.raw
        return cls._deadline_text(state)

    @staticmethod
    def _deadline_text(state: EmailState) -> str:
        """Bare deadline string, preferring the *soonest* deadline."""
        if not state.deadlines:
            return ""
        d = state.deadlines[0]
        for cand in state.deadlines:
            if cand.days_from_now is not None and d.days_from_now is not None \
                    and cand.days_from_now < d.days_from_now:
                d = cand
        if d.days_from_now is not None:
            return d.normalized
        return d.raw

    @staticmethod
    def _action_text(state: EmailState) -> str:
        if not state.action_phrases:
            return ""
        acts = state.action_phrases[:2]
        if len(acts) == 1:
            return acts[0]
        return f"{acts[0]} and {acts[1]}"

    @staticmethod
    def _contact_text(state: EmailState) -> str:
        email = next((e.value for e in state.entities if e.kind == "email"), "")
        name = next((e.value for e in state.entities if e.kind == "name"), "")
        return name or email

    @staticmethod
    def _confidence(state: EmailState, anchor: bool, source: str) -> float:
        conf = config.DEFAULT_CONFIDENCE if anchor else 0.35
        if source == "llm" and anchor:
            conf = risk_adjust(conf, +0.10)
        if source == "rule_template" and not anchor:
            conf = risk_adjust(conf, -0.15)
        if len(state.cleaned_text) < 40:
            conf = risk_adjust(conf, -0.10)
        if any(q for q in state.questions):
            conf = risk_adjust(conf, +0.05)
        return round(conf, 3)
