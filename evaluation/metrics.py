"""Evaluation metrics (Section XII).

Implements the metrics the paper proposes for assessing the system:

* Triage Accuracy — predicted category vs ground-truth label
* Urgency Accuracy  — high / non-high urgency match
* Context Extraction Score — precision & recall over expected deadlines and
  entities (matching is fuzzy: substring / shared date-token)
* Reply Relevance — a 0..3 automatic heuristic, intended to be refined by
  human raters via the exported template
* Processing Time — mean / median / p95 in ms
* Explainability Score — fraction of agents that attach reasons
* Duplicate Handling Rate — near-duplicates correctly flagged
* Escalation Rate — descriptive share of messages routed to manual review
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from inboxpilot.models import EmailState

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

_DAY_WORDS = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "mon", "tue", "wed", "thu", "fri", "sat", "sun",
}
_MONTH_WORDS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
}
_DATE_WORDS = _DAY_WORDS | _MONTH_WORDS | {
    "today", "tomorrow", "tmrw", "tonight", "noon", "midnight", "eod", "week",
    "month", "year", "semester",
}


def _date_tokens(phrase: str) -> set:
    return {t for t in phrase.lower().split() if t in _DATE_WORDS or t.replace(",", "").isdigit()}


def deadline_matches(expected: str, predicted: List[Dict]) -> bool:
    """Fuzzy match of one expected deadline phrase against predicted deadlines."""
    exp = expected.lower()
    exp_tokens = _date_tokens(expected)
    for d in predicted:
        raw = (d.get("raw") or "").lower()
        norm = (d.get("normalized") or "").lower()
        if exp in raw or exp in norm:
            return True
        if raw and raw in exp:
            return True
        if norm and norm in exp:
            return True
        pred_tokens = _date_tokens(raw) | _date_tokens(norm)
        if exp_tokens & pred_tokens:
            return True
    return False


def entity_matches(expected: str, predicted: List[Dict]) -> bool:
    """Match one expected entity value against predicted entities."""
    exp = expected.strip().lower()
    for e in predicted:
        val = (e.get("value") or "").strip().lower()
        if not val:
            continue
        if exp in val or val in exp:
            return True
    return False


def reply_relevance_score(state: EmailState) -> int:
    """Automatic 0..3 heuristic for draft usefulness.

    0 = no draft (suppressed / informational / low-priority handled separately)
    1 = poor draft (too short or unrelated)
    2 = acceptable (a real, plausible reply exists)
    3 = good (references the extracted deadline / action with polite phrasing)
    """
    draft = (state.draft_reply or "").strip()
    if not draft:
        return 0
    words = len(draft.split())
    if words < MIN_DRAFT_WORDS:
        return 1
    score = 2
    # A draft that embeds the extracted deadline or a deliverable action is
    # materially more useful.
    deadline_ref = any((d.get("normalized") or d.get("raw")) in draft
                       for d in (dl.to_dict() for dl in state.deadlines))
    if deadline_ref or any(a in draft.lower()
                           for a in ("send", "submit", "confirm", "share", "upload")):
        score = 3
    if state.needs_manual_review:
        score = min(score, 1)          # low-confidence drafts get downgraded
    return score


MIN_DRAFT_WORDS = 4


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class BenchmarkResult:
    n: int = 0
    triage_accuracy: float = 0.0
    urgency_accuracy: float = 0.0
    deadline_precision: float = 0.0
    deadline_recall: float = 0.0
    entity_precision: float = 0.0
    entity_recall: float = 0.0
    reply_mean_score: float = 0.0
    reply_scale_counts: Dict[str, int] = field(default_factory=dict)
    processing_mean_ms: float = 0.0
    processing_median_ms: float = 0.0
    processing_p95_ms: float = 0.0
    explainability_score: float = 0.0
    duplicate_handling_rate: float = 0.0
    escalation_rate: float = 0.0
    llm_used: bool = False
    details: List[Dict] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "n": self.n,
            "triage_accuracy": round(self.triage_accuracy, 3),
            "urgency_accuracy": round(self.urgency_accuracy, 3),
            "context_deadlines": {
                "precision": round(self.deadline_precision, 3),
                "recall": round(self.deadline_recall, 3),
            },
            "context_entities": {
                "precision": round(self.entity_precision, 3),
                "recall": round(self.entity_recall, 3),
            },
            "reply_relevance": {
                "mean_score": round(self.reply_mean_score, 3),
                "scale_counts": self.reply_scale_counts,
            },
            "processing_time_ms": {
                "mean": round(self.processing_mean_ms, 2),
                "median": round(self.processing_median_ms, 2),
                "p95": round(self.processing_p95_ms, 2),
            },
            "explainability_score": round(self.explainability_score, 3),
            "duplicate_handling_rate": round(self.duplicate_handling_rate, 3),
            "escalation_rate": round(self.escalation_rate, 3),
            "llm_used": self.llm_used,
        }


# ---------------------------------------------------------------------------
# Metric computations
# ---------------------------------------------------------------------------
def compute_metrics(states: Sequence[EmailState], labels: Sequence[Dict],
                    duplicate_groups: Optional[Dict[str, List[str]]] = None,
                    llm_used: bool = False) -> BenchmarkResult:
    """Compute all metrics from pipeline outputs + ground-truth labels."""
    result = BenchmarkResult(n=len(states), llm_used=llm_used)
    if not states:
        return result

    n = len(states)
    triage_hits = urgency_hits = 0
    d_prec_num = d_recall_num = d_pred_total = d_exp_total = 0
    e_prec_num = e_recall_num = e_pred_total = e_exp_total = 0
    reply_scores: List[int] = []
    processing_times: List[float] = []
    explain_fractions: List[float] = []
    escalated = 0
    per_msg: List[Dict] = []

    for state, label in zip(states, labels):
        # Triage
        pred_cat = state.category.value if state.category else "invalid"
        triage_hits += int(pred_cat == label["category"])
        urgency_hits += int(
            (state.urgency_score >= 0.6 and label["urgency_high"] == 1)
            or (state.urgency_score < 0.6 and label["urgency_high"] == 0)
        )

        # Context (only on valid messages)
        exp_dl = label.get("expected_deadlines") or []
        exp_en = label.get("expected_entities") or []
        pred_dl = [d.to_dict() for d in state.deadlines]
        pred_en = [e.to_dict() for e in state.entities]

        d_predicted_matched = sum(1 for d in pred_dl
                                  if any(deadline_matches(e, [d]) for e in exp_dl))
        d_recall = sum(1 for e in exp_dl if deadline_matches(e, pred_dl))
        e_predicted_matched = sum(1 for e in pred_en
                                  if any(entity_matches(x, [e]) for x in exp_en))
        e_recall = sum(1 for x in exp_en if entity_matches(x, pred_en))

        d_pred_total += len(pred_dl)
        d_exp_total += len(exp_dl)
        d_prec_num += d_predicted_matched
        d_recall_num += d_recall
        e_pred_total += len(pred_en)
        e_exp_total += len(exp_en)
        e_prec_num += e_predicted_matched
        e_recall_num += e_recall

        # Reply relevance (only where a reply is expected)
        auto_rel = reply_relevance_score(state)
        if label.get("requires_reply") == "yes":
            reply_scores.append(auto_rel)
        else:
            auto_rel = ""

        processing_times.append(state.processing_time_ms)
        if state.needs_manual_review:
            escalated += 1

        # Explainability: fraction of run agents that produced reasons.
        ran = [t for t in state.trace]
        if ran:
            explain_fractions.append(
                sum(1 for t in ran if t.reasons or t.summary) / len(ran)
            )

        per_msg.append({
            "id": label.get("id", ""),
            "subject": label.get("subject", ""),
            "true_category": label["category"],
            "pred_category": pred_cat,
            "category_correct": pred_cat == label["category"],
            "urgency_score": round(state.urgency_score, 3),
            "urgency_expected_high": label["urgency_high"],
            "deadline_precision": round(d_predicted_matched / len(pred_dl), 3) if pred_dl else 0.0,
            "deadline_recall": round(d_recall / len(exp_dl), 3) if exp_dl else 0.0,
            "entity_precision": round(e_predicted_matched / len(pred_en), 3) if pred_en else 0.0,
            "entity_recall": round(e_recall / len(exp_en), 3) if exp_en else 0.0,
            "processing_ms": round(state.processing_time_ms, 2),
            "needs_review": state.needs_manual_review,
            "draft": state.draft_reply,
            "summary": state.summary,
            "auto_relevance_score": auto_rel,
        })

    result.triage_accuracy = triage_hits / n
    result.urgency_accuracy = urgency_hits / n
    result.deadline_precision = d_prec_num / d_pred_total if d_pred_total else 0.0
    result.deadline_recall = d_recall_num / d_exp_total if d_exp_total else 0.0
    result.entity_precision = e_prec_num / e_pred_total if e_pred_total else 0.0
    result.entity_recall = e_recall_num / e_exp_total if e_exp_total else 0.0

    if reply_scores:
        result.reply_mean_score = statistics.mean(reply_scores)
        result.reply_scale_counts = {
            "none": reply_scores.count(0),
            "poor": reply_scores.count(1),
            "acceptable": reply_scores.count(2),
            "good": reply_scores.count(3),
        }
    if processing_times:
        result.processing_mean_ms = statistics.mean(processing_times)
        result.processing_median_ms = statistics.median(processing_times)
        result.processing_p95_ms = _percentile(processing_times, 95)
    if explain_fractions:
        result.explainability_score = statistics.mean(explain_fractions)
    result.escalation_rate = escalated / n

    # Duplicate handling rate: within each ground-truth duplicate group, the
    # second+ occurrences must be flagged is_duplicate.
    if duplicate_groups:
        result.duplicate_handling_rate = _duplicate_rate(states, duplicate_groups)

    result.details = per_msg
    return result


def _duplicate_rate(states: Sequence[EmailState], groups: Dict[str, List[str]]) -> float:
    by_id = {s.meta.get("dataset_id"): s for s in states if s.meta.get("dataset_id")}
    total = flagged = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        for m in members[1:]:
            state = by_id.get(m)
            if state is None:
                continue
            total += 1
            if state.is_duplicate:
                flagged += 1
    return flagged / total if total else 0.0


def _percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_v = sorted(values)
    k = (len(sorted_v) - 1) * p / 100.0
    f, c = int(k), int(k) + 1
    if c >= len(sorted_v):
        return sorted_v[-1]
    return sorted_v[f] + (sorted_v[c] - sorted_v[f]) * (k - f)
