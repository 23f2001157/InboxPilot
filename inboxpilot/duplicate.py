"""Near-duplicate detection (Section XII: Duplicate Handling Rate).

Uses token-set Jaccard similarity over the cleaned text.  A simple,
explainable method with no extra dependencies.  The :class:`DuplicateTracker`
remembers previously seen messages so the pipeline can flag repeats; the
module-level :func:`duplicate_groups` is used by the evaluation harness to
measure whether near-duplicate pairs in the sample dataset are detected.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from inboxpilot.config import (
    DUPLICATE_SIMILARITY_NEAR,
    DUPLICATE_SIMILARITY_THRESHOLD,
)
from inboxpilot.utils import jaccard_similarity


class DuplicateTracker:
    """In-memory registry of seen messages for duplicate detection."""

    def __init__(self, threshold: float = DUPLICATE_SIMILARITY_THRESHOLD):
        self.threshold = threshold
        self._seen: List[Tuple[str, str]] = []   # (id, cleaned_text)

    def check(self, message_id: Optional[str], cleaned_text: str) -> Tuple[bool, Optional[str], float]:
        """Return (is_duplicate, matched_id, similarity)."""
        best_id, best_sim = None, 0.0
        for seen_id, seen_text in self._seen:
            sim = jaccard_similarity(cleaned_text, seen_text)
            if sim > best_sim:
                best_sim = sim
                best_id = seen_id
        is_dup = best_sim >= self.threshold
        if message_id is not None:
            self._seen.append((message_id, cleaned_text))
        return is_dup, best_id, best_sim

    def reset(self) -> None:
        self._seen.clear()


def duplicate_groups(texts: Sequence[str]) -> Dict[str, List[int]]:
    """Group indices of near-duplicate messages.

    Messages whose pairwise similarity exceeds the *near* threshold are
    grouped together.  Used by the benchmark to compute the Duplicate
    Handling Rate against ground-truth duplicate groups.
    """
    groups: Dict[str, List[int]] = {}
    n = len(texts)
    for i in range(n):
        assigned = None
        for key, members in groups.items():
            rep = texts[members[0]]
            if jaccard_similarity(texts[i], rep) >= DUPLICATE_SIMILARITY_NEAR:
                assigned = key
                break
        if assigned is None:
            assigned = f"group_{i}"
            groups[assigned] = []
        groups[assigned].append(i)
    return groups


def is_near_duplicate(a: str, b: str) -> bool:
    return jaccard_similarity(a, b) >= DUPLICATE_SIMILARITY_NEAR
