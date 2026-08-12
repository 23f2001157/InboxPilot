"""Central configuration for InboxPilot AI.

All tunable knobs live here so the behaviour of the pipeline can be
adjusted without touching agent code. This mirrors the paper's design
principle of keeping the system lightweight and explainable.
"""

# ---------------------------------------------------------------------------
# Message categories (Section V-A / V-B)
# ---------------------------------------------------------------------------
# The paper names five categories: urgent request, follow-up, informational
# message, meeting coordination, low-priority.  We add `action_request` as the
# non-urgent member of the "request" family (e.g. "please share the report
# when you get a chance"), which is what a keyword-only triage would otherwise
# force into an awkward bucket.
REPLY_CATEGORIES = ("urgent_request", "action_request", "meeting_coordination", "follow_up")
NON_REPLY_CATEGORIES = ("informational", "low_priority")

CATEGORY_LABELS = {
    "urgent_request": "Urgent Request",
    "action_request": "Action Request",
    "meeting_coordination": "Meeting Coordination",
    "follow_up": "Follow-up",
    "informational": "Informational",
    "low_priority": "Low Priority",
    "invalid": "Invalid / Rejected",
}

# ---------------------------------------------------------------------------
# Input Agent limits (Section V-B, Section XI)
# ---------------------------------------------------------------------------
MIN_INPUT_LENGTH = 15            # below this the message is treated as empty
MAX_INPUT_LENGTH = 8000          # sanity cap to bound processing time
MAX_QUOTED_FRACTION = 0.85       # if >85% of the message is quoted, keep only the newest part
VALIDITY_FLAGS = ("valid", "too_short", "empty", "no_request")

# ---------------------------------------------------------------------------
# Urgency scoring (Section V-A / V-B)
# ---------------------------------------------------------------------------
# Score is 0..1.  Base weight is added per matched cue, then normalised.
URGENCY_BASE = 0.15
URGENCY_STRONG_CUE = 0.30
URGENCY_WEAK_CUE = 0.15
URGENCY_HIGH_THRESHOLD = 0.60

# Phrases that strongly imply an imminent deadline / urgent action.
URGENT_STRONG = [
    "urgent", "asap", "a.s.a.p", "immediately", "right away",
    "before end of day", "by eod", "eod today", "same day", "due today",
    "by today", "tonight", "before noon", "as soon as possible",
    "deadline is today", "please respond", "immediate attention",
]

# Phrases that moderately imply urgency (often a near-future deadline).
URGENT_WEAK = [
    "by tomorrow", "by friday", "by monday", "before tomorrow", "today",
    "by today", "end of today", "end of day", "end of the day",
    "by the end of the week", "this week", "by next week", "deadline",
    "due date", "not later than", "no later than", "kindly confirm",
    "please confirm by", "expires", "assessment link", "within 24 hours",
    "in 24 hours", "at 9 am", "by noon", "before noon",
]

# Phrases that signal a *non*-urgent, low-pressure request.  When present they
# suppress urgency scoring and override the "deadline" urgent keyword, so a
# message saying "no deadline, whenever you can" is not miscast as urgent.
LOW_PRESSURE_PHRASES = [
    "no deadline", "no rush", "no hurry", "not urgent", "no urgency",
    "no pressure", "whenever", "take your time", "at your convenience",
    "when you get a chance", "when you have a moment", "just whenever",
]

# ---------------------------------------------------------------------------
# Triage keywords (Section XI: keyword rules make behaviour interpretable)
# ---------------------------------------------------------------------------
TRIAGE_KEYWORDS = {
    "urgent_request": [
        "urgent", "asap", "a.s.a.p", "immediately", "before end of day",
        "end of day", "end of the day", "deadline", "due date", "please respond",
        "emergency", "critical", "needs immediate", "no later than",
        "as soon as possible", "not be accepted", "will be reassigned",
        "will be released", "slot will be released",
    ],
    "meeting_coordination": [
        "meeting", "schedule", "reschedule", "available for", "discussion",
        "call", "sync", "book a", "join us", "calendar invite",
        "what time works", "are you available", "interview slot",
        "where should", "rsvp", "time works",
    ],
    "follow_up": [
        "following up", "follow up", "any update", "checking in", "check in",
        "just checking", "haven't heard", "no response yet", "any news",
        "status update", "pinging", "reminder", "reminder:",
    ],
    "informational": [
        "announcement", "circular", "notice", "inform", "please be informed",
        "update on", "seminar", "workshop", "webinar", "newsletter",
        "notify", "notification", "schedule is",
        "attached is", "please find attached", "event details", "invitation",
        "timetable", "will be held", "policy", "drive",
        "placement drive", "orientation", "hostel", "alumni", "campus",
        "for your information", "annually", "on the notice board",
        "plan accordingly", "remain open", "weekend", "will remain",
    ],
}

# ---------------------------------------------------------------------------
# Context Agent: action / task phrases (Section V-B)
# ---------------------------------------------------------------------------
ACTION_PHRASES = [
    "send", "submit", "confirm", "review", "share", "prepare", "upload",
    "reschedule", "reply", "schedule", "provide", "attach", "fill", "complete",
    "let me know", "get back to", "approve", "sign", "attend", "register",
    "forward", "update", "finalize", "please check", "take a look", "rework",
]

# Relative date phrases resolved against "today" by nlp/dates.py.
DATE_ALIASES = {
    "today": 0, "tonight": 0, "tomorrow": 1, "tmrw": 1, "tmr": 1,
    "day after tomorrow": 2,
    "monday": 1, "tuesday": 2, "wednesday": 3, "thursday": 4,
    "friday": 5, "saturday": 6, "sunday": 7,              # resolved to the *next* occurrence
    "next week": 7, "this week": 7,
    "end of day": 0, "eod": 0, "end of week": 7, "eow": 7,
    "in 24 hours": 1, "within 24 hours": 1, "in a few days": 3,
}

# ---------------------------------------------------------------------------
# Confidence & escalation (Section V-D)
# ---------------------------------------------------------------------------
CONFIDENCE_ESCALATION_THRESHOLD = 0.45   # below this -> flag for manual review
CONFIDENCE_VERBOSE_THRESHOLD = 0.60      # below this -> warn but still present draft
DEFAULT_CONFIDENCE = 0.75                # rule-based default when signals are consistent

# ---------------------------------------------------------------------------
# Quality Agent (Section V-B, Section XI)
# ---------------------------------------------------------------------------
MAX_DRAFT_WORDS = 160                    # length guard for the draft reply
MIN_DRAFT_WORDS = 4
POLITE_PHRASES = [
    "please", "thank", "thanks", "regards", "best", "kindly", "appreciate",
    "sorry", "apolog", "look forward", "happy to", "i'd be glad",
]
TOXIC_TERMS = [
    "you are useless", "stupid", "idiot", "hate you", "shut up",
    "you're wrong about everything", "i will report you to",
]
ESCALATION_REASONS = ("low_confidence", "ambiguous_context", "toxic_input",
                      "upstream_failure", "duplicate")

# ---------------------------------------------------------------------------
# Duplicate handling (Section XII: Duplicate Handling Rate)
# ---------------------------------------------------------------------------
DUPLICATE_SIMILARITY_THRESHOLD = 0.80    # token-set Jaccard similarity
DUPLICATE_SIMILARITY_NEAR = 0.60         # "near" duplicate band (for reporting)

# ---------------------------------------------------------------------------
# LLM / Ollama backend (Section XI)
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_CHAT_ENDPOINT = "/api/chat"
OLLAMA_TAGS_ENDPOINT = "/api/tags"
OLLAMA_TIMEOUT_SECONDS = 60
PREFERRED_OLLAMA_MODELS = ["llama3.2", "phi3", "llama3.1", "qwen2.5", "mistral"]

# Structured prompts live in inboxpilot/llm/prompts.py.

# ---------------------------------------------------------------------------
# Evaluation (Section XII)
# ---------------------------------------------------------------------------
REPLY_RELEVANCE_SCALES = ("poor", "acceptable", "good")
SAMPLE_DATASET_PATH = "data/sample_emails.csv"
