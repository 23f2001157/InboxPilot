# InboxPilot AI

A local, explainable email-assistant prototype built around a **five-agent
pipeline** — Input → Triage → Context → Reply → Quality — that classifies
incoming mail, drafts replies, and **escalates to manual review** when it is
not confident enough to answer safely.  No cloud APIs: the optional LLM layer
uses a local [Ollama](https://ollama.com) server, and the whole pipeline falls
back to transparent, deterministic **rule-based** behaviour when Ollama is
offline.

```
                    ┌──────────────┐
  raw email ───────▶│ Input Agent  │  clean, segment, preprocess
                    └──────┬───────┘
                           ▼
                    ┌──────────────┐        LLM (Ollama) — optional
                    │ Triage Agent │  category + urgency + confidence
                    └──────┬───────┘
                           ▼
                    ┌──────────────┐
                    │Context Agent │  deadlines, entities, actions,
                    └──────┬───────┘  questions, summary
                           ▼
                    ┌──────────────┐
                    │  Reply Agent │  LLM draft → rule-template fallback
                    └──────┬───────┘
                           ▼
                    ┌──────────────┐
                    │Quality Agent │  consistency, politeness, confidence
                    └──────┬───────┘
                           ▼
              approved draft  or  escalated → manual review
```

## Highlights

- **Six categories** — urgent request, action request, meeting coordination,
  follow-up, informational, low priority — with a 0–1 **urgency score** and a
  **confidence** per agent (Section V-A).
- **Context extraction** — deadlines (relative phrases such as `Friday`,
  `tomorrow`, `next week`, plus absolute dates), entities (names,
  organisations, projects, emails/URLs), action phrases and questions.
- **Safe-by-default replies** — the Reply Agent never fabricates specifics; the
  Quality Agent suppresses the draft and flags the email when confidence is
  too low (e.g. *"Following up - any update?"*).
- **Near-duplicate detection** — Jaccard over token shingles with TF–IDF
  weights flags repeated mail.
- **Graceful degradation** — every stage records *why*, Ollama is optional, and
  rule-based output is always available.
- **Reproducible benchmark** — 51 labelled sample emails, pinned reference date,
  Section XII metrics (triage/urgency accuracy, context P/R, reply relevance,
  escalation rate, explainability, latency).

## Quick start

```bash
pip install -r requirements.txt

# 1. (Optional) pull a small local model for the LLM layer
ollama pull qwen2.5:3b
python scripts/pull_model.py --model qwen2.5:3b

# 2. Try the Streamlit assistant (3-panel workspace + benchmark + docs)
streamlit run ui/app.py

# 3. Run the CLI benchmark over the labelled dataset
python -m evaluation.benchmark

# 4. Run the tests
python -m pytest tests/ -q
```

## Usage (library)

```python
from inboxpilot import InboxPilotPipeline

pipe = InboxPilotPipeline(use_llm=False, detect_duplicates=True)

state = pipe.process(
    "Please confirm the venue by Friday and send the notes.",
    subject="Meeting",
)
print(state.category_label)      # "Action Request"
print(state.urgency_score)       # 0.30
print(state.draft_reply)         # "Thank you for reaching out. I will confirm and send by 2026-08-14 (Friday)."
print(state.needs_manual_review) # False
```

## Project layout

```
inboxpilot/
├── pipeline.py          # Algorithm 1 orchestrator + graceful degradation
├── models.py            # shared EmailState + dataclasses
├── config.py            # keywords, thresholds, aliases (all tunable)
├── duplicate.py         # near-duplicate tracker (Jaccard/TF–IDF)
├── agents/
│   ├── input_agent.py   # cleaning, segmentation, tone
│   ├── triage_agent.py  # category + urgency + confidence (rules → LLM)
│   ├── context_agent.py # deadlines, entities, actions, questions, summary
│   ├── reply_agent.py   # LLM draft → template fallback, anchor logic
│   └── quality_agent.py # consistency, politeness, confidence gate
├── llm/
│   ├── backend.py       # Ollama HTTP client (no SDK), graceful fallback
│   └── prompts.py       # triage/context/reply/summary prompts
└── nlp/
    ├── dates.py         # relative + absolute deadline extraction
    ├── entities.py      # regex entity extraction (precision-first)
    └── tone.py          # politeness / formality / tone heuristics
evaluation/
├── benchmark.py         # CLI runner over data/sample_emails.json
├── metrics.py           # Section XII metrics (P/R, accuracy, relevance)
└── results/             # metrics.json, per_message.csv, reply_ratings.csv
scripts/
├── build_dataset.py     # regenerates the 51-email labelled dataset
└── pull_model.py        # Ollama helper
ui/app.py                # Streamlit app (Assistant / Benchmark / Docs)
tests/                   # pytest suite
data/sample_emails.json  # labelled evaluation dataset
```

## The five agents

1. **Input Agent** — normalises whitespace, strips quoted history and
   signature blocks, and segments salutation / body / closing.
2. **Triage Agent** — assigns a category and urgency via keyword rules plus
   deadline proximity (a same-day or next-day request is always high).  When
   signals conflict, an optional Ollama call disambiguates.
3. **Context Agent** — extracts deadlines, entities, action phrases and
   questions; builds an intent sentence, and (for informational mail) a summary.
4. **Reply Agent** — drafts the reply (LLM first, rule-template fallback),
   matching the detected tone, and refusing to invent specifics it cannot
   support.
5. **Quality Agent** — runs deadline-consistency, tone and length checks,
   computes overall confidence, and either approves the draft or suppresses it
   and routes the email to manual review.

## Escalation behaviour

When the overall confidence — or any single agent's confidence — falls below
the threshold, the draft is **suppressed** and the email is flagged
`needs_manual_review`.  The canonical example:

```
"Following up - any update?"   →  escalated, no draft, reasons recorded
```

## Benchmark results (rule-based, pinned reference date)

| Metric | Value |
|---|---|
| Triage accuracy | 1.000 |
| Urgency accuracy | 1.000 |
| Context — deadlines (P/R) | 0.82 / 0.89 |
| Context — entities (P/R) | 0.87 / 1.00 |
| Reply relevance (mean, 0–3) | 2.63 |
| Explainability score | 1.000 |
| Duplicate handling rate | 1.000 |
| Escalation rate | 0.02 |
| Processing time (mean) | ~1 ms |

Run `python -m evaluation.benchmark` to reproduce; results land in
`evaluation/results/`.

## Notes

- **No external services.** The LLM backend talks to a local Ollama server over
  HTTP (only `requests` is needed — no SDK).  Everything works with Ollama
  stopped.
- **Reference date.** Relative dates resolve against `date.today()` at runtime;
  the benchmark pins a reference date so results are deterministic.
- **Precision-first extraction.** Entity heuristics favour precision (a false
  entity pollutes the reply); the LLM path recovers recall when enabled.
