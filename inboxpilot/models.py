"""Shared structured message object and enums for the InboxPilot AI pipeline.

The paper (Section V-C) specifies that agents communicate through a *shared,
structured message object* rather than free-form text.  ``EmailState`` is that
object: it starts life holding only the raw email, and each agent appends its
fields as the pipeline runs.  A controller simply passes the same growing
object from one agent to the next (Algorithm 1).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional


class Category(str, Enum):
    """Triage categories (Section V-A / V-B)."""

    URGENT_REQUEST = "urgent_request"
    ACTION_REQUEST = "action_request"
    MEETING_COORDINATION = "meeting_coordination"
    FOLLOW_UP = "follow_up"
    INFORMATIONAL = "informational"
    LOW_PRIORITY = "low_priority"
    INVALID = "invalid"

    @property
    def requires_reply(self) -> bool:
        """Whether the pipeline should attempt a reply draft (Algorithm 1)."""
        return self in {
            Category.URGENT_REQUEST,
            Category.ACTION_REQUEST,
            Category.MEETING_COORDINATION,
            Category.FOLLOW_UP,
        }


class UrgencyTier(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass
class AgentTrace:
    """Explainability record for one agent's run (Section II / X)."""

    agent: str
    status: str                      # ok | skipped | escalated | failed
    summary: str                     # one-line human-readable summary
    reasons: List[str] = field(default_factory=list)
    duration_ms: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "agent": self.agent,
            "status": self.status,
            "summary": self.summary,
            "reasons": self.reasons,
            "duration_ms": round(self.duration_ms, 2),
        }


@dataclass
class ExtractedDeadline:
    """A deadline / date mention extracted by the Context Agent."""

    raw: str                         # original text span, e.g. "by Friday"
    normalized: str                  # canonical description, e.g. "2026-08-14 (Friday)"
    days_from_now: Optional[int] = None
    confidence: float = 0.8

    def to_dict(self) -> Dict:
        return {
            "raw": self.raw,
            "normalized": self.normalized,
            "days_from_now": self.days_from_now,
            "confidence": self.confidence,
        }


@dataclass
class ExtractedEntity:
    """A named entity / reference extracted by the Context Agent."""

    kind: str                        # name | email | url | project | org | file | date | task
    value: str
    span: str = ""                   # surrounding snippet, for explainability

    def to_dict(self) -> Dict:
        return {"kind": self.kind, "value": self.value, "span": self.span}


@dataclass
class EmailState:
    """The shared message object that accumulates fields through the pipeline."""

    # -- input -----------------------------------------------------------
    raw_email: str = ""
    subject: str = ""
    received_at: Optional[datetime] = None

    # -- Input Agent ------------------------------------------------------
    cleaned_text: str = ""
    valid: bool = False
    validation_status: str = "pending"          # from config.VALIDITY_FLAGS
    validation_reason: str = ""

    # -- Triage Agent ------------------------------------------------------
    category: Optional[Category] = None
    category_label: str = ""
    urgency_score: float = 0.0
    urgency_tier: str = UrgencyTier.LOW.value
    triage_confidence: float = 0.0
    triage_reasons: List[str] = field(default_factory=list)

    # -- Context Agent -----------------------------------------------------
    deadlines: List[ExtractedDeadline] = field(default_factory=list)
    entities: List[ExtractedEntity] = field(default_factory=list)
    action_phrases: List[str] = field(default_factory=list)
    questions: List[str] = field(default_factory=list)
    intent: str = ""                              # sender intent, one line
    context_confidence: float = 0.0
    context_reasons: List[str] = field(default_factory=list)
    summary: str = ""                             # brief summary (informational messages)

    # -- Reply Agent -------------------------------------------------------
    draft_reply: str = ""
    reply_confidence: float = 0.0
    reply_reasons: List[str] = field(default_factory=list)
    reply_source: str = ""                        # "rule_template" | "llm" | "none"

    # -- Quality Agent -----------------------------------------------------
    quality_approved: bool = False
    quality_issues: List[str] = field(default_factory=list)
    needs_manual_review: bool = False
    escalation_reasons: List[str] = field(default_factory=list)

    # -- Duplicate handling -------------------------------------------------
    is_duplicate: bool = False
    duplicate_of: str = ""
    duplicate_similarity: float = 0.0

    # -- Orchestration ------------------------------------------------------
    trace: List[AgentTrace] = field(default_factory=list)
    pipeline_status: str = "pending"              # pending|complete|rejected|degraded
    started_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None

    # -- metadata ------------------------------------------------------------
    meta: Dict = field(default_factory=dict)      # e.g. {"dataset_id": "...", "llm_model": "..."}

    # ------------------------------------------------------------------
    @property
    def processing_time_ms(self) -> float:
        if self.ended_at is None:
            return 0.0
        return (self.ended_at - self.started_at) * 1000.0

    @property
    def reply_required(self) -> bool:
        return self.category is not None and self.category.requires_reply

    def to_dict(self) -> Dict:
        """Serialise for the UI / evaluation layer."""
        return {
            "raw_email": self.raw_email,
            "subject": self.subject,
            "cleaned_text": self.cleaned_text,
            "valid": self.valid,
            "validation_status": self.validation_status,
            "validation_reason": self.validation_reason,
            "category": self.category.value if self.category else None,
            "category_label": self.category_label,
            "urgency_score": round(self.urgency_score, 3),
            "urgency_tier": self.urgency_tier,
            "triage_confidence": round(self.triage_confidence, 3),
            "triage_reasons": self.triage_reasons,
            "deadlines": [d.to_dict() for d in self.deadlines],
            "entities": [e.to_dict() for e in self.entities],
            "action_phrases": self.action_phrases,
            "questions": self.questions,
            "intent": self.intent,
            "context_confidence": round(self.context_confidence, 3),
            "context_reasons": self.context_reasons,
            "summary": self.summary,
            "draft_reply": self.draft_reply,
            "reply_confidence": round(self.reply_confidence, 3),
            "reply_reasons": self.reply_reasons,
            "reply_source": self.reply_source,
            "quality_approved": self.quality_approved,
            "quality_issues": self.quality_issues,
            "needs_manual_review": self.needs_manual_review,
            "escalation_reasons": self.escalation_reasons,
            "is_duplicate": self.is_duplicate,
            "duplicate_of": self.duplicate_of,
            "duplicate_similarity": round(self.duplicate_similarity, 3),
            "trace": [t.to_dict() for t in self.trace],
            "pipeline_status": self.pipeline_status,
            "processing_time_ms": round(self.processing_time_ms, 2),
            "meta": self.meta,
        }

    @classmethod
    def from_email(cls, raw_email: str, subject: str = "", **kwargs) -> "EmailState":
        return cls(raw_email=raw_email, subject=subject, **kwargs)
