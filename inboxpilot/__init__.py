"""
InboxPilot AI - A Multi-Agent Smart Email and Action Assistant.

Implements the agentic email triage + reply pipeline described in
"InboxPilot AI: A Multi-Agent Smart Email and Action Assistant" (Anna University).

Five cooperating agents, each with a single responsibility:
    Input Agent   -> clean / validate raw email text
    Triage Agent  -> category + urgency score
    Context Agent -> deadlines, entities, action phrases, questions
    Reply Agent   -> context-aware draft reply
    Quality Agent -> tone / clarity / safety / consistency final check

The agents communicate through a shared, structured message object
(EmailState) that accumulates fields as it passes through the pipeline.
"""

__version__ = "1.0.0"

from inboxpilot.models import EmailState, Category, UrgencyTier
from inboxpilot.pipeline import InboxPilotPipeline

__all__ = [
    "EmailState",
    "Category",
    "UrgencyTier",
    "InboxPilotPipeline",
    "__version__",
]
