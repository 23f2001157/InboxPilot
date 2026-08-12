"""Context Agent: extract deadlines, entities, action cues (Section V-B, XI).

Rule-based parsing (dates / entities / action phrases) is the default, fully
explainable path.  When Ollama is available the agent additionally asks the
LLM for a fixed-shape JSON extraction and *merges* the two sources, so LLM
results cross-check the rules and vice-versa.
"""

from __future__ import annotations

import re
import time
from typing import Dict, List

from inboxpilot import config
from inboxpilot.agents.base import Agent
from inboxpilot.llm.backend import get_backend
from inboxpilot.llm.prompts import context_prompt, summary_prompt
from inboxpilot.models import Category, EmailState, ExtractedDeadline, ExtractedEntity
from inboxpilot.nlp.dates import extract_deadlines
from inboxpilot.nlp.entities import extract_entities
from inboxpilot.utils import contains_any, risk_adjust

_QUESTION_PATTERNS = [
    r"\bcould you (?:please )?(confirm|let me know|send|share|tell me)\b",
    r"\bare you available\b", r"\bwill you\b", r"\bcan you\b",
    r"\bwhen(?:'s)?\b", r"\bwhat time\b", r"\bhow about\b", r"\bis it possible\b",
    r"\bis that (?:ok|fine|good|possible)\b", r"\bdo you have\b",
]

# Things that look like a question but are actually stock email phrases.
_NON_QUESTION = [
    "please find attached", "please be informed", "do not hesitate",
    "if you have any questions", "please do not reply", "for any questions",
]


class ContextAgent(Agent):
    """Extract the practical details required for a reply."""

    name = "Context Agent"
    description = "Extracts entities, deadlines, and action cues."

    def __init__(self, use_llm: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.use_llm = use_llm

    def run(self, state: EmailState) -> EmailState:
        started = time.time()
        text = state.cleaned_text
        reasons: List[str] = []

        # --- Rule-based extraction ------------------------------------------
        state.deadlines = extract_deadlines(text)
        state.entities = extract_entities(text)
        state.action_phrases = self._extract_actions(text)
        state.questions = self._extract_questions(text)

        if state.deadlines:
            reasons.append(f"Found {len(state.deadlines)} deadline/date mention(s).")
        if state.entities:
            kinds = sorted({e.kind for e in state.entities})
            reasons.append(f"Found entities: {', '.join(kinds)}.")
        if state.action_phrases:
            reasons.append("Action cues: " + ", ".join(state.action_phrases[:6]) + ".")
        if state.questions:
            reasons.append(f"Detected {len(state.questions)} question(s).")

        # --- LLM enrichment (merged, never replacing) ------------------------
        llm_used = False
        if self.use_llm:
            backend = get_backend()
            if backend.is_available():
                raw = backend.complete(context_prompt(text, state.subject), format_json=True)
                obj = backend.extract_json_object(raw) if raw else None
                if obj:
                    llm_used = True
                    self._merge_llm(obj, state)
                    state.meta["llm_context_model"] = backend.model
                    reasons.append(f"LLM ({backend.model}) extraction merged with rules.")

        # --- Intent sentence ---------------------------------------------------
        state.intent = self._build_intent(state)

        # --- Summary for informational messages --------------------------------
        if state.category in (Category.INFORMATIONAL, Category.LOW_PRIORITY):
            if llm_used:
                raw = get_backend().complete(summary_prompt(text, state.subject), format_json=True)
                obj = get_backend().extract_json_object(raw) if raw else None
                if obj and obj.get("summary"):
                    state.summary = obj["summary"].strip()
                    state.context_reasons.append("LLM summary generated.")
            if not state.summary:
                state.summary = self._rule_summary(text)
                state.context_reasons.append("Rule-based summary generated.")

        # --- Confidence ---------------------------------------------------------
        state.context_confidence = self._confidence(state)
        state.context_reasons = reasons

        self._record(state, "ok",
                     f"Extracted {len(state.deadlines)} deadlines, "
                     f"{len(state.entities)} entities, {len(state.action_phrases)} actions.",
                     reasons + state.context_reasons[-1:], started)
        return state

    # ------------------------------------------------------------------
    @staticmethod
    def _extract_actions(text: str) -> List[str]:
        hits = contains_any(text, config.ACTION_PHRASES)
        # Keep the most salient, deduplicated set.
        seen, out = set(), []
        for h in hits:
            if h in seen:
                continue
            seen.add(h)
            out.append(h)
        return out[:8]

    @staticmethod
    def _extract_questions(text: str) -> List[str]:
        lowered = text.lower()
        if any(np in lowered for np in _NON_QUESTION):
            return []
        questions: List[str] = []
        # Capture sentences *including* their trailing punctuation (re.split
        # would consume the "?" and erase the question signal).
        sentences = re.findall(r"[^.!?\n]+[.!?]+", text)
        for sent in sentences:
            s = sent.strip()
            if not s or len(s) > 160:
                continue
            lower = s.lower()
            if "?" in s or any(re.search(p, lower) for p in _QUESTION_PATTERNS):
                questions.append(s)
        return questions[:5]

    @staticmethod
    def _build_intent(state: EmailState) -> str:
        parts = []
        if state.action_phrases:
            parts.append(" ".join(f"'{a}'" for a in state.action_phrases[:3]))
        if state.deadlines:
            first = state.deadlines[0]
            when = first.normalized if first.days_from_now is not None else first.raw
            parts.append(f"by {when}")
        project = next((e.value for e in state.entities if e.kind == "project"), None)
        if project:
            parts.append(f"regarding {project}")
        if not parts:
            return "Sender has not stated a clear request."
        return "The sender wants the recipient to " + " ".join(parts) + "."

    @staticmethod
    def _rule_summary(text: str) -> str:
        sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
        for s in sentences:
            if 20 <= len(s) <= 200:
                return s
        return (text[:200] + "...") if len(text) > 200 else text

    def _merge_llm(self, obj: Dict, state: EmailState) -> None:
        existing_entity_vals = {e.value.lower() for e in state.entities}
        for ent in obj.get("entities") or []:
            kind = str(ent.get("kind", "name")).lower()
            value = str(ent.get("value", "")).strip()
            if value and value.lower() not in existing_entity_vals:
                state.entities.append(ExtractedEntity(kind=kind, value=value,
                                                      span="(LLM extraction)"))
                existing_entity_vals.add(value.lower())

        for dl in obj.get("deadlines") or []:
            raw = str(dl).strip()
            if not raw:
                continue
            if any(d.raw.lower() == raw.lower() for d in state.deadlines):
                continue
            state.deadlines.append(ExtractedDeadline(
                raw=raw, normalized=f"(LLM) {raw}", confidence=0.6,
            ))

        for a in obj.get("action_phrases") or []:
            a = str(a).strip()
            if a and a not in state.action_phrases:
                state.action_phrases.append(a)

        for q in obj.get("questions") or []:
            q = str(q).strip()
            if q and q not in state.questions:
                state.questions.append(q)

        intent = obj.get("intent")
        if isinstance(intent, str) and intent.strip():
            state.intent = intent.strip()

    @staticmethod
    def _confidence(state: EmailState) -> float:
        conf = config.DEFAULT_CONFIDENCE
        # Questions are context signals too: a contentful question gives the
        # reply agent something concrete to answer.
        n_signals = (len(state.deadlines) + len(state.entities)
                     + len(state.action_phrases) + len(state.questions))
        if n_signals == 0:
            conf = risk_adjust(conf, -0.35)      # nothing to anchor on
        if n_signals <= 1:
            conf = risk_adjust(conf, -0.10)
        if len(state.cleaned_text) < 40:
            conf = risk_adjust(conf, -0.10)
        return round(conf, 3)
