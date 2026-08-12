"""Entity extraction (Context Agent, Section V-B).

Combines fast regex extraction for unambiguous kinds (email, URL, phone, file
names) with cautious heuristics for names, organizations and project
references.  The heuristics deliberately favour *precision* over recall: a
false entity pollutes the reply draft and the evaluation, whereas a missed
entity is merely incomplete.  When Ollama is available, the Context Agent
merges LLM-extracted entities to recover the recall side.
"""

from __future__ import annotations

import re
from typing import List, Set

from inboxpilot.models import ExtractedEntity

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
_FILE_RE = re.compile(r"[\w\-. ]+\.(?:docx?|pdf|xlsx?|pptx?|zip|py|ipynb|tex|md|csv)(?=\b)", re.IGNORECASE)

# Title-cased words that are almost never proper names (sentence starters,
# politeness words, weekday/month names, common nouns in this domain).
_STOP_WORDS: Set[str] = {
    "the", "this", "that", "these", "those", "we", "you", "your", "our", "i",
    "a", "an", "and", "or", "but", "for", "from", "with", "will", "would",
    "can", "could", "should", "please", "kindly", "dear", "hello", "hi",
    "thanks", "thank", "regards", "best", "sincerely", "yours", "cheers",
    "warmly", "student", "students", "dear", "sir", "madam", "team", "all",
    "any", "new", "no", "not", "be", "so", "do", "if", "to", "on", "in",
    "at", "is", "are", "was", "were", "have", "has", "had", "been", "when",
    "what", "where", "who", "which", "how", "am", "pm", "em", "as", "or",
    "by", "before", "after", "over", "under", "of", "your", "etc", "i.e.",
    "e.g.", "also", "even", "however", "therefore", "meanwhile", "available",
    "available", "attached", "below", "above", "here", "there", "please",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "january", "february", "march", "april", "june", "july",
    "august", "september", "october", "november", "december", "may",
    "tomorrow", "today", "tonight", "week", "month", "semester", "year",
    "project", "report", "draft", "outline", "thesis", "paper", "assignment",
    "course", "lab", "class", "meeting", "seminar", "workshop", "drive",
    "placement", "internship", "submission", "submitted", "revised", "final",
    "first", "last", "next", "previous", "updated", "annual", "weekly",
    "details", "schedule", "timetable", "notice", "circular", "invitation",
    "notice", "portal", "form", "link", "office", "department", "university",
    "college", "institute", "session", "class", "review", "feedback", "notes",
    "just", "due", "following", "reminder", "id", "re", "fwd", "sub",
    "regarding", "safety", "audit", "final", "annual", "weekly",
}

# Uppercase acronyms that are not organizations (time units, roman numerals, etc).
_NON_ORG_ACRONYMS: Set[str] = {
    "AM", "PM", "AI", "OK", "CD", "MP", "PC", "PDF", "URL", "RSVP", "FYI",
    "MR", "MRS", "DR", "MS", "ST", "EOD", "ASAP", "MOU", "P", "C", "S", "I",
    "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",
    "XV", "XVI", "XX", "BC", "AD", "CE", "GMT", "IST", "ID", "RM", "CS",
    "DB", "ML", "DL", "IT", "CV", "CPU", "RAM",
}

_ORG_HINTS = {
    "placement", "cell", "department", "university", "college", "institute",
    "committee", "office", "company", "recruitment", "recruiter", "labs",
    "division", "school", "board", "centre", "center", "hiring", "talent",
    "association", "club", "coordinator", "assistant", "secretary", "master",
    "mentor", "librarian", "chair", "director", "manager", "lead", "office",
    "laboratory", "lab", "faculty", "administration", "team",
}

_SALUTATION_CLOSING = (
    r"(?:Dear|Hi|Hello|Regards|Thanks|Thank\s+you|Best|Best\s+Regards|"
    r"Sincerely|Yours\s+faithfully|Yours|Warmly|Cheers|From|By)"
)
_NAME_AFTER_MARKER = re.compile(
    r"(?:" + _SALUTATION_CLOSING + r")[\s,]*((?:[A-Z][A-Za-z'.]{1,40}[\s,]*){1,3})"
)
_TITLE_NAME_RE = re.compile(
    r"\b(?:Prof\.?|Dr\.?|Mr\.?|Mrs\.?|Ms\.?|Er\.?)\s+([A-Z][A-Za-z'.]{1,40}(?:\s+[A-Z][A-Za-z'.]{1,40}){0,2})"
)

_PROJECT_NAMED_RE = re.compile(
    r"\b(?:the\s+)?([A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+){0,3})"
    r"\s+(?:project|assignment|course|thesis|paper|report)\b"
)
_PROJECT_TITLE_RE = re.compile(
    r"\b(?:project|assignment|course|thesis|paper)\s+[\"']?([A-Z][A-Za-z0-9]+(?:[ -][A-Za-z0-9]+)*)[\"']?"
)
_ORG_WITH_HINT_RE = re.compile(
    r"\b([A-Z][A-Za-z']+(?:\s+[A-Z][A-Za-z']+){0,3})\s+"
    r"(?i:(" + "|".join(_ORG_HINTS) + r"))\b"
)
_ACRONYM_RE = re.compile(r"\b(?:[A-Z]{2,5}(?:[ &][A-Z]{2,5})*)\b")
_CAMELCASE_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][A-Za-z]{2,}\b")
_SIGNATURE_LINE_RE = re.compile(
    r"^[A-Z][A-Za-z'.]*(?:\s+[A-Z][A-Za-z'.]*){0,3}$"
)


def extract_entities(text: str) -> List[ExtractedEntity]:
    """Extract entities from ``text`` -> list of ``ExtractedEntity``."""
    entities: List[ExtractedEntity] = []
    seen: Set[tuple] = set()

    def add(kind: str, value: str, span: str = "") -> None:
        value = _clean_span(value)
        if not value or len(value) > 80:
            return
        key = (kind, value.lower())
        if key in seen:
            return
        seen.add(key)
        entities.append(ExtractedEntity(kind=kind, value=value, span=span))

    # Emails / URLs / phones / files
    for m in _EMAIL_RE.finditer(text):
        add("email", m.group(0), _context(text, m.start(), m.end()))
    for m in _URL_RE.finditer(text):
        add("url", m.group(0), _context(text, m.start(), m.end()))
    for m in _PHONE_RE.finditer(text):
        add("phone", m.group(0), _context(text, m.start(), m.end()))
    for m in _FILE_RE.finditer(text):
        add("file", m.group(0), _context(text, m.start(), m.end()))

    # Organizations: capitalized words immediately before an org hint word
    # ("Placement Office", "Dean's Office").  Only leading articles are skipped
    # so "Placement" inside "Placement Cell" is still matched.
    for m in _ORG_WITH_HINT_RE.finditer(text):
        name = _clean_span(m.group(1))
        first = name.split()[0].lower()
        if first in ("the", "a", "an"):
            continue
        add("org", f"{name} {m.group(2)}", _context(text, m.start(), m.end()))

    # Organizations: uppercase acronyms, excluding non-org acronyms.
    for m in _ACRONYM_RE.finditer(text):
        token = m.group(0)
        tokens = [t for t in re.split(r"\s+[& ]\s+", token) if t]
        if any(t in _NON_ORG_ACRONYMS for t in tokens):
            continue
        add("org", token, _context(text, m.start(), m.end()))

    # Organizations: camelCase company names ("TechNova", "DataWorks").
    for m in _CAMELCASE_RE.finditer(text):
        add("org", m.group(0), _context(text, m.start(), m.end()))

    # Common mixed-case tech acronym ("IoT").
    for m in re.finditer(r"\bIoT\b", text):
        add("org", "IoT", _context(text, m.start(), m.end()))

    # Names: "Prof./Dr./..." title patterns.
    for m in _TITLE_NAME_RE.finditer(text):
        name = _clean_span(m.group(1))
        if name and name.split()[0].lower() not in _STOP_WORDS:
            add("name", name, _context(text, m.start(), m.end()))

    # Names: salutation / closing markers ("Dear X,", "Thanks, Y").
    for m in _NAME_AFTER_MARKER.finditer(text):
        raw = m.group(1)
        words = [w.strip().strip(",.") for w in raw.split() if w.strip()]
        good = [w for w in words
                if w and w.lower() not in _STOP_WORDS
                and not w.isupper() and not w.isdigit()]
        if len(good) >= 1:
            add("name", " ".join(good), _context(text, m.start(), m.end()))

    # Names / roles: sign-off lines ("...\n\nRohan", "...\nLibrarian",
    # "Recruiter - DataWorks").  Org-hint words ("Office", "Cell", "Lab")
    # are allowed even though they are stop words, because roles legitimately
    # contain them ("Placement Office").
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in reversed(lines[-4:]):
        norm = line.replace(" - ", " ").replace("—", " ")
        if not _SIGNATURE_LINE_RE.match(norm):
            continue
        words = [w.strip().strip(",.") for w in norm.split() if w.strip()]
        good = [w for w in words
                if (w.lower() not in _STOP_WORDS or w.lower() in _ORG_HINTS)
                and not w.isupper() and not w.isdigit() and len(w) > 1]
        if not good:
            continue
        joined = " ".join(good)
        # "Placement Office" / "Club Secretary" read as roles -> org.
        if any(g.lower() in _ORG_HINTS for g in good):
            add("org", joined, f"sign-off: {line}")
        else:
            add("name", joined, f"sign-off: {line}")

    # Projects: "Project Alpha", "DBMS Mini Project", "Project Mini Database".
    for m in _PROJECT_NAMED_RE.finditer(text):
        prefix = _clean_span(m.group(1))
        if prefix.split()[0].lower() in _STOP_WORDS:
            continue
        add("project", f"{prefix} {m.group(2)}", _context(text, m.start(), m.end()))
    for m in _PROJECT_TITLE_RE.finditer(text):
        title = _clean_span(m.group(1))
        if title:
            add("project", f"{m.group(0).strip()}", _context(text, m.start(), m.end()))

    return entities


def _clean_span(raw: str) -> str:
    raw = raw.strip().strip("(),.:;\"'").strip()
    return re.sub(r"\s+", " ", raw)


def _context(text: str, start: int, end: int, radius: int = 30) -> str:
    lo = max(0, start - radius)
    hi = min(len(text), end + radius)
    return text[lo:hi].replace("\n", " ").strip()
