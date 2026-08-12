"""Triage Agent: urgency score + intent category (Section V-A, V-B, XI).

Hybrid design per Section XI:
  * keyword rules provide the primary, fully-explainable signal;
  * an optional LLM call disambiguates only when the rules are inconclusive
    (conflicting or absent signals), keeping behaviour interpretable.
"""

from __future__ import annotations

import re
import time
from typing import Dict, List, Tuple

from inboxpilot import config
from inboxpilot.agents.base import Agent
from inboxpilot.llm.backend import get_backend
from inboxpilot.llm.prompts import triage_prompt
from inboxpilot.models import Category, EmailState, UrgencyTier
from inboxpilot.nlp.dates import nearest_deadline
from inboxpilot.utils import clamp, contains_any, risk_adjust

# Words that look like "please <verb>" but are stock broadcast phrases.
_REQUEST_PLEASE_EXCLUDE = {
    "be", "find", "see", "refer", "note", "feel", "hesitate", "visit",
    "check", "verify", "contact", "keep", "inform", "plan",
}

_REQUEST_PATTERNS = [
    r"\bcould you\b", r"\bcan you\b", r"\bwould you\b", r"\bwill you\b",
    r"\bcould we\b", r"\bcan we\b",
    r"\bplease\s+(?!(?:" + "|".join(_REQUEST_PLEASE_EXCLUDE) + r")\b)[a-z]+\b",
    r"\bkindly\s+(?!(?:" + "|".join(_REQUEST_PLEASE_EXCLUDE) + r")\b)[a-z]+\b",
    r"\bi need\b", r"\bi would like\b", r"\bi request\b", r"\brequest you to\b",
    r"\bplease let me know\b", r"\bplease respond\b", r"\brsvp\b",
    r"\bmust\s+(?:submit|complete|fill|provide|confirm|do)\b",
]


class TriageAgent(Agent):
    """Assign a category and an urgency score to a validated email."""

    name = "Triage Agent"
    description = "Detects urgency, intent, and message category."

    def __init__(self, use_llm: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.use_llm = use_llm

    def run(self, state: EmailState) -> EmailState:
        started = time.time()
        text = state.cleaned_text

        # --- Urgency scoring ------------------------------------------------
        urgency, urgency_hits = self._score_urgency(text)
        # Low-pressure language ("no deadline", "whenever you can") explicitly
        # overrides urgency cues so polite-but-optional requests stay calm.
        low_pressure = contains_any(text, config.LOW_PRESSURE_PHRASES)
        if low_pressure:
            urgency = 0.15
            urgency_hits = []
        state.urgency_score = urgency
        state.urgency_tier = self._tier(urgency)

        # --- Category by rules ----------------------------------------------
        cat_hits: Dict[str, List[str]] = {
            c: contains_any(text, kws) for c, kws in config.TRIAGE_KEYWORDS.items()
        }
        category, rules_reasons, conflict = self._rule_category(
            text, cat_hits, urgency, low_pressure)

        # --- Optional LLM disambiguation -------------------------------------
        llm_reason = None
        if self.use_llm and conflict:
            backend = get_backend()
            if backend.is_available():
                raw = backend.complete(triage_prompt(text, state.subject), format_json=True)
                obj = backend.extract_json_object(raw) if raw else None
                if obj and obj.get("category") in {c.value for c in Category}:
                    llm_cat = Category(obj["category"])
                    # Trust the LLM only for urgent/meeting/follow-up splits and
                    # keep the rule category when it strongly disagrees on intent.
                    if llm_cat in {
                        Category.URGENT_REQUEST, Category.MEETING_COORDINATION,
                        Category.FOLLOW_UP, Category.INFORMATIONAL,
                    }:
                        category = llm_cat
                        llm_reason = (
                            f"Keyword signals were ambiguous; LLM ({backend.model}) "
                            f"classified as '{llm_cat.value}' ({obj.get('reason', 'no reason')})."
                        )
                        state.meta["llm_triage_model"] = backend.model
                    else:
                        llm_reason = (
                            "Keyword signals were ambiguous; LLM advice overridden to "
                            "preserve rule-based intent."
                        )

        state.category = category
        state.category_label = config.CATEGORY_LABELS.get(category.value, category.value)

        # --- Confidence -------------------------------------------------------
        confidence = self._confidence(text, cat_hits, conflict)
        state.triage_confidence = confidence

        # --- Reasons ----------------------------------------------------------
        reasons = rules_reasons
        if urgency_hits:
            reasons.append(
                "Urgency keywords: " + ", ".join(sorted(set(urgency_hits))[:6])
            )
        if llm_reason:
            reasons.append(llm_reason)
        reasons.append(f"Urgency score {urgency:.2f} ({state.urgency_tier}).")
        state.triage_reasons = reasons

        self._record(state, "ok", f"Classified as '{state.category_label}'.",
                     reasons, started)
        return state

    # ------------------------------------------------------------------
    _EXPLICIT_DEADLINE_RE = re.compile(
        r"\b(?:by|before|no later than|ahead of|deadline|due|expires|"
        r"within)\b",
        re.IGNORECASE,
    )

    @staticmethod
    def _score_urgency(text: str) -> Tuple[float, List[str]]:
        score = config.URGENCY_BASE
        strong = contains_any(text, config.URGENT_STRONG)
        weak = contains_any(text, config.URGENT_WEAK)
        score += len(strong) * config.URGENCY_STRONG_CUE
        score += len(weak) * config.URGENCY_WEAK_CUE

        # Deadline proximity bonus — but only when the mention is a genuine
        # deadline (explicit phrase or the message is a request).  A thank-you
        # that merely mentions "today" must not become urgent, and a scheduling
        # invite ("meeting tomorrow") or broadcast notice is not a deadline
        # (they get a halved bonus and no hard guarantee).
        dl = nearest_deadline(text)
        request = TriageAgent._is_request(text)
        explicit = bool(TriageAgent._EXPLICIT_DEADLINE_RE.search(text))
        meeting_hint = bool(contains_any(text, config.TRIAGE_KEYWORDS["meeting_coordination"]))
        broadcast_hint = bool(contains_any(text, config.TRIAGE_KEYWORDS["informational"]))
        scheduling = meeting_hint or broadcast_hint
        mult = 0.5 if scheduling else 1.0
        if dl is not None and dl.days_from_now is not None and (request or explicit):
            days = dl.days_from_now
            if days <= 0:
                score += 0.35 * mult
            elif days <= 1:
                score += 0.25 * mult
            elif days <= 3:
                score += 0.12 * mult

        # Hard guarantee: a genuine request with a same-day / next-day deadline
        # is always flagged high, whatever the keyword counts happen to say.
        if not scheduling and request and dl is not None \
                and dl.days_from_now is not None and dl.days_from_now <= 1:
            score = max(score, config.URGENCY_HIGH_THRESHOLD + 0.02)

        return clamp(score), strong + weak

    @staticmethod
    def _tier(score: float) -> str:
        if score >= config.URGENCY_HIGH_THRESHOLD:
            return UrgencyTier.HIGH.value
        if score >= config.URGENCY_HIGH_THRESHOLD * 0.6:
            return UrgencyTier.MEDIUM.value
        return UrgencyTier.LOW.value

    # Informational keywords that denote a *broadcast* (notice / announcement)
    # and therefore win even when the message contains soft request language
    # ("please feel free to attend", "please check the portal").
    _STRONG_INFORMATIONAL = {
        "announcement", "circular", "notice", "timetable", "released",
        "will be held", "seminar", "workshop", "newsletter", "drive",
        "placement drive", "orientation", "hostel", "alumni", "campus",
        "policy", "invitation", "schedule is", "attached is",
        "please be informed", "event details", "notify", "notification",
        "on the notice board",
    }

    def _rule_category(self, text: str, cat_hits: Dict[str, List[str]],
                       urgency: float, low_pressure: bool = False
                       ) -> Tuple[Category, List[str], bool]:
        reasons: List[str] = []
        # "no deadline" / "whenever you can" suppresses urgency keywords too.
        if low_pressure:
            cat_hits["urgent_request"] = []
            urgency = 0.15
        matched = {c for c, hits in cat_hits.items() if hits}
        request = self._is_request(text)
        high_urgency = urgency >= config.URGENCY_HIGH_THRESHOLD
        informative = cat_hits["informational"]
        informative_strong = any(k in informative
                                 for k in self._STRONG_INFORMATIONAL)

        if matched:
            tags = ", ".join(sorted(matched))
            reasons.append(f"Matched keyword groups: {tags}.")

        # --- Decision tree (priority order) -------------------------------
        # 1. Pure informational: no request, not urgent, not a chasing/meeting.
        if informative and not request and not high_urgency and "urgent_request" not in matched:
            conflict = len(matched) > 2
            reasons.append("Informational keywords and no request signal -> informational.")
            return Category.INFORMATIONAL, reasons, conflict

        # 2. Urgent requests win over meeting/follow-up (paper's example 1).
        if ("urgent_request" in matched and request) or (high_urgency and request):
            conflict = "informational" in matched or "meeting_coordination" in matched
            reasons.append("Urgent keywords + explicit request -> urgent_request.")
            return Category.URGENT_REQUEST, reasons, conflict

        # 3. Follow-ups / status chases win over meeting keywords when the
        #    point is "any update?" rather than scheduling ("following up on
        #    the schedule" is a chase, not a booking).
        if "follow_up" in matched:
            conflict = "urgent_request" in matched
            reasons.append("Follow-up keywords ('any update'/'checking in') -> follow_up.")
            return Category.FOLLOW_UP, reasons, conflict

        # 4. Meeting / scheduling coordination (RSVP, slots, rescheduling).
        if "meeting_coordination" in matched:
            conflict = False
            reasons.append("Meeting/scheduling keywords -> meeting_coordination.")
            return Category.MEETING_COORDINATION, reasons, conflict

        # 5. Strong broadcasts (notices/announcements) that are not urgent.
        if informative_strong and not high_urgency:
            reasons.append("Broadcast notice/announcement -> informational.")
            return Category.INFORMATIONAL, reasons, False

        # 6. Urgent signal without an explicit request (conservative).
        if "urgent_request" in matched or high_urgency:
            conflict = "informational" in matched or "follow_up" in matched
            reasons.append(
                "High urgency signal with no explicit request -> urgent_request (conservative)."
            )
            return Category.URGENT_REQUEST, reasons, conflict

        # 7. Plain request, not urgent.
        if request:
            reasons.append("Explicit request/action language, not urgent -> action_request.")
            return Category.ACTION_REQUEST, reasons, bool(matched)

        # 8. Weak informational.
        if informative:
            reasons.append("Informational keywords, no request -> informational.")
            return Category.INFORMATIONAL, reasons, False

        reasons.append("No strong signals; low-priority fallback.")
        return Category.LOW_PRIORITY, reasons, True

    @staticmethod
    def _is_request(text: str) -> bool:
        lowered = text.lower()
        for pat in _REQUEST_PATTERNS:
            if re.search(pat, lowered):
                return True
        if "?" in text:
            return True
        return False

    @staticmethod
    def _confidence(text: str, cat_hits: Dict[str, List[str]], conflict: bool) -> float:
        conf = config.DEFAULT_CONFIDENCE
        matched = sum(1 for hits in cat_hits.values() if hits)
        if conflict or matched > 2:
            conf = risk_adjust(conf, -0.15)
        if len(text) < 40:
            conf = risk_adjust(conf, -0.20)
        if matched == 0:
            # A detected request compensates for missing category keywords
            # ("Please send it today." has no keyword group but is clearly a
            # request); otherwise the label is uncertain.
            penalty = -0.05 if TriageAgent._is_request(text) else -0.20
            conf = risk_adjust(conf, penalty)
        return round(conf, 3)
