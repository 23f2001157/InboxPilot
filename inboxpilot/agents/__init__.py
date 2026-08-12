"""The five cooperating agents of InboxPilot AI (Section V-B)."""

from inboxpilot.agents.input_agent import InputAgent
from inboxpilot.agents.triage_agent import TriageAgent
from inboxpilot.agents.context_agent import ContextAgent
from inboxpilot.agents.reply_agent import ReplyAgent
from inboxpilot.agents.quality_agent import QualityAgent

__all__ = ["InputAgent", "TriageAgent", "ContextAgent", "ReplyAgent", "QualityAgent"]
