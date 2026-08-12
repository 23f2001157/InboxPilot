"""Agent base classes.

Every InboxPilot agent implements the ``run(state) -> state`` contract and
records an ``AgentTrace`` so the pipeline remains fully explainable
(Section II, X).  Agents should *not* raise for recoverable problems; they
record failure in the state and let the orchestrator apply graceful
degradation (Section VII).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import List, Optional

from inboxpilot.models import AgentTrace, EmailState


class Agent(ABC):
    """Base contract for a pipeline agent."""

    name: str = "agent"
    description: str = ""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    @abstractmethod
    def run(self, state: EmailState) -> EmailState:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _record(self, state: EmailState, status: str, summary: str,
                reasons: Optional[List[str]] = None, started: Optional[float] = None) -> None:
        state.trace.append(AgentTrace(
            agent=self.name,
            status=status,
            summary=summary,
            reasons=reasons or [],
            duration_ms=((time.time() - started) * 1000.0) if started else 0.0,
        ))

    def run_tracked(self, state: EmailState) -> EmailState:
        """Wrap ``run`` with timing + graceful-failure capture."""
        started = time.time()
        try:
            state = self.run(state)
        except Exception as exc:  # noqa: BLE001 - graceful degradation is by design
            state.trace.append(AgentTrace(
                agent=self.name,
                status="failed",
                summary=f"{self.name} failed: {exc}",
                reasons=[str(exc)],
                duration_ms=(time.time() - started) * 1000.0,
            ))
            state.pipeline_status = "degraded"
            state.needs_manual_review = True
            state.escalation_reasons.append("upstream_failure")
        return state
