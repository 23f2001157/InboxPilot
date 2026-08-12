"""Structured prompts for the LLM-assisted agent paths (Section XI).

The paper asks that the Context and Reply agents use "a structured prompt to a
language model that asks it to return extracted entities in a fixed JSON
format" and that replies be "consistent with the detected tone of the original
message".  These prompt builders produce exactly those structured requests.
"""

from __future__ import annotations

from typing import Dict, List


def triage_prompt(cleaned_text: str, subject: str) -> str:
    """Ask the LLM to disambiguate only when keyword rules are inconclusive."""
    return f"""You are the Triage Agent of an email assistant. Classify the following email.

Subject: {subject or "(none)"}
Email body:
{cleaned_text}

Return ONE JSON object with exactly these fields:
- "category": one of "urgent_request", "action_request", "meeting_coordination",
  "follow_up", "informational", "low_priority"
- "urgency_score": a number from 0 to 1 (how urgently this needs attention)
- "reason": a short single sentence explaining your decision

Only return the JSON object."""


def context_prompt(cleaned_text: str, subject: str) -> str:
    """Ask the LLM to extract structured context as fixed-shape JSON."""
    return f"""You are the Context Agent of an email assistant. Extract structured context from the email.

Subject: {subject or "(none)"}
Email body:
{cleaned_text}

Return ONE JSON object with exactly these fields:
- "intent": one short sentence describing what the sender wants from the recipient
- "deadlines": list of strings, each a date/deadline mentioned in the email
- "entities": list of objects with "kind" ("name","email","url","org","project","file","phone") and "value"
- "action_phrases": list of task verbs or required actions (e.g. "submit", "review", "confirm")
- "questions": list of questions asked in the email (empty list if none)
- "summary": one short sentence summarising the email (2-3 sentences for informational messages)

Only return the JSON object."""


def reply_prompt(cleaned_text: str, subject: str, category: str, urgency: float,
                 intent: str, deadlines: List[str], entities: List[str],
                 questions: List[str], tone: str) -> str:
    """Ask the LLM to draft a short, polite, context-aware reply."""
    deadline_line = "; ".join(deadlines) if deadlines else "none stated"
    entity_line = ", ".join(entities[:8]) if entities else "none"
    question_line = "; ".join(questions) if questions else "none"
    return f"""You are the Reply Agent of an email assistant. Draft a short, polite reply the user can send.

Original email subject: {subject or "(none)"}
Original email body:
{cleaned_text}

Analysis so far:
- Category: {category}
- Urgency: {urgency:.2f} on a 0..1 scale
- Sender intent: {intent or "not clearly stated"}
- Deadlines mentioned: {deadline_line}
- Entities: {entity_line}
- Questions asked: {question_line}

Requirements:
- The reply must be a first-person message from the recipient.
- Tone: {tone}.
- Address the sender's intent and any questions. Do NOT invent facts,
  deadlines, or availability that the original email does not support.
- Keep it under 120 words.
- If the original email does not contain enough context to reply helpfully,
  return exactly: "NEEDS_REVIEW"
Return only the reply text."""


def summary_prompt(cleaned_text: str, subject: str) -> str:
    """Ask the LLM to summarise informational messages (no reply needed)."""
    return f"""You are the Summary Agent of an email assistant. This email does not require a reply; summarise it briefly.

Subject: {subject or "(none)"}
Email body:
{cleaned_text}

Return ONE JSON object with exactly:
- "summary": a concise 1-3 sentence summary a busy user can read in seconds
Only return the JSON object."""
