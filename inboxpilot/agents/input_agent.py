"""Input Agent: clean + validate the raw email text (Section V-B, XI).

Responsibilities
----------------
* Normalise whitespace / unicode / line endings (via :func:`normalize_text`).
* Strip quoted-reply history (lines beginning with ``>`` and "On ... wrote:"
  blocks) and isolate the most recent forwarded message, so downstream agents
  reason about the *actual request* rather than nested quoted history
  (Section VIII, walkthrough example 2).
* Validate that the message contains enough analysable content, setting the
  ``valid`` flag and a ``validation_status`` used by the orchestrator.
"""

from __future__ import annotations

import re
from typing import List, Tuple

from inboxpilot import config
from inboxpilot.agents.base import Agent
from inboxpilot.models import EmailState
from inboxpilot.utils import normalize_text

_FORWARD_MARKER_RE = re.compile(
    r"(?:-{3,}|\*{3,}|={3,})\s*(?:Begin\s+)?Forwarded message\b[^\n]*",
    re.IGNORECASE,
)
_ON_WROTE_RE = re.compile(r"^On\s+.+\bwrote:\s*$", re.IGNORECASE)
_QUOTED_LINE_RE = re.compile(r"^[>|]\s*")
_ORIGINAL_MSG_RE = re.compile(
    r"^-{2,}Original Message-{2,}$|^From:\s+.*$|^Sent:\s+.*$",
    re.IGNORECASE | re.MULTILINE,
)


class InputAgent(Agent):
    """Normalise, de-quote and validate the incoming email."""

    name = "Input Agent"
    description = "Cleans and validates the input email text."

    def run(self, state: EmailState) -> EmailState:
        started = __import__("time").time()
        reasons: List[str] = []

        # 1. Normalise.
        normalized = normalize_text(state.raw_email)
        if not normalized:
            state.cleaned_text = ""
            state.valid = False
            state.validation_status = "empty"
            state.validation_reason = "The pasted message is empty."
            self._record(state, "escalated", "Empty input rejected.", ["empty"], started)
            return state

        # 2. Isolate the most recent forwarded message (drop redundant history).
        isolated, fwd_reasons = self._isolate_forwarded(normalized)
        reasons.extend(fwd_reasons)

        # 3. Strip quoted-reply history.
        dequoted, quote_reasons = self._strip_quotes(isolated)
        reasons.extend(quote_reasons)

        cleaned = self._final_cleanup(dequoted)
        state.cleaned_text = cleaned

        # 4. Validate.
        if len(cleaned) < config.MIN_INPUT_LENGTH:
            state.valid = False
            state.validation_status = "too_short"
            state.validation_reason = (
                f"Message is too short to analyse ({len(cleaned)} characters; "
                f"minimum {config.MIN_INPUT_LENGTH})."
            )
            self._record(state, "escalated",
                         "Input too short for analysis.", reasons + [state.validation_reason], started)
            return state

        if len(normalized) > config.MAX_INPUT_LENGTH:
            state.valid = False
            state.validation_status = "too_long"
            state.validation_reason = (
                f"Input exceeds the {config.MAX_INPUT_LENGTH} character limit."
            )
            self._record(state, "escalated", "Input too long.", reasons + [state.validation_reason], started)
            return state

        state.valid = True
        state.validation_status = "valid"
        state.validation_reason = "Message contains sufficient analysable content."
        self._record(state, "ok",
                     f"Cleaned message ({len(cleaned)} chars), validated.",
                     reasons + [state.validation_reason], started)
        return state

    # ------------------------------------------------------------------
    @staticmethod
    def _isolate_forwarded(text: str) -> Tuple[str, List[str]]:
        """Keep the forwarding note plus the *first* forwarded message.

        Email clients nest history under "----- Forwarded message -----"
        markers; only the top-most forwarded block is the newest actual
        message.  Everything deeper is redundant history.
        """
        matches = list(_FORWARD_MARKER_RE.finditer(text))
        if not matches:
            return text, []
        first = matches[0]
        note = text[: first.start()].strip()
        block_start = first.end()
        block = text[block_start:]
        if len(block) > len(note):
            return f"{note}\n\n{block.strip()}", [
                "Isolated the most recent forwarded message and discarded nested history."
            ]
        return text, []

    @staticmethod
    def _strip_quotes(text: str) -> Tuple[str, List[str]]:
        """Drop quoted-reply history lines and "On ... wrote:" blocks."""
        lines = text.split("\n")
        kept: List[str] = []
        skip_block = False
        reasons: List[str] = []
        for line in lines:
            if _ON_WROTE_RE.match(line.strip()):
                skip_block = True
                reasons.append("Stripped 'On ... wrote:' quoted history.")
                continue
            if skip_block:
                # Quoted block runs until a fresh, non-quoted paragraph begins.
                if line.strip() == "":
                    skip_block = False
                continue
            if _QUOTED_LINE_RE.match(line):
                if not reasons or reasons[-1] != "Removed '>' quoted lines.":
                    reasons.append("Removed '>' quoted lines.")
                continue
            if _ORIGINAL_MSG_RE.match(line.strip()):
                skip_block = True
                reasons.append("Stripped 'Original Message' header block.")
                continue
            kept.append(line)
        return "\n".join(kept), reasons

    @staticmethod
    def _final_cleanup(text: str) -> str:
        text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
        return text.strip()
