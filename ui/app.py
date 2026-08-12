"""InboxPilot AI — Streamlit front end.

Three views matching the paper's structure (Sections VIII-XII):

1. **Assistant** — the 3-panel workspace (Input Email | Triage & Context |
   Reply Draft) with an escalation banner when manual review is required.
2. **Benchmark** — run the labelled sample dataset and inspect the metrics
   (Section XII).
3. **Docs** — architecture, agents, and metric definitions.

Run:
    streamlit run ui/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as `streamlit run ui/app.py` from anywhere.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd

from inboxpilot import InboxPilotPipeline
from inboxpilot.config import URGENCY_HIGH_THRESHOLD, SAMPLE_DATASET_PATH
from inboxpilot.models import Category
from evaluation.benchmark import load_dataset, run_benchmark

st.set_page_config(
    page_title="InboxPilot AI",
    page_icon="✉️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CATEGORY_EMOJI = {
    Category.URGENT_REQUEST: "🚨",
    Category.ACTION_REQUEST: "✅",
    Category.MEETING_COORDINATION: "📅",
    Category.FOLLOW_UP: "🔁",
    Category.INFORMATIONAL: "📢",
    Category.LOW_PRIORITY: "💤",
}
CATEGORY_LABEL = {c.value: c.name.replace("_", " ").title() for c in Category}


# ---------------------------------------------------------------------------
# Shared state / helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def _pipeline(use_llm: bool, detect_duplicates: bool) -> InboxPilotPipeline:
    return InboxPilotPipeline(use_llm=use_llm, detect_duplicates=detect_duplicates)


def _tone_badge(score: float) -> str:
    if score >= 0.6:
        return "😊 Polite"
    if score >= 0.4:
        return "😐 Neutral"
    return "😠 Assertive"


def _confidence_bar(label: str, value: float, col) -> None:
    col.markdown(f"**{label}**")
    pct = max(0.0, min(1.0, value))
    col.progress(pct, text=f"{value:.2f}")
    if value < 0.45:
        col.caption("⚠ below confidence threshold")


# ---------------------------------------------------------------------------
# Assistant page
# ---------------------------------------------------------------------------
def _page_assistant() -> None:
    st.title("✉️ InboxPilot AI — Email Assistant")
    st.caption(
        "A five-agent pipeline: Input → Triage → Context → Reply → Quality. "
        "Falls back to transparent rule-based analysis when Ollama is offline."
    )

    col_in, col_triage, col_reply = st.columns(3)

    # ---- Panel 1: Input ------------------------------------------------
    with col_in:
        st.subheader("1 · Input Email")
        subject = st.text_input("Subject", value="Project draft")
        body = st.text_area(
            "Message body",
            value=(
                "Could you please send the updated project draft by Friday and "
                "confirm whether you are available for a short discussion tomorrow?"
            ),
            height=320,
        )
        process = st.button("Analyze & draft reply", type="primary", width="stretch")

    if not process:
        st.stop()

    state = _pipeline(st.session_state.get("use_llm", False),
                      st.session_state.get("detect_duplicates", True)).process(
        body, subject=subject, message_id="ui-session")

    # ---- Panel 2: Triage & Context ------------------------------------
    with col_triage:
        st.subheader("2 · Triage & Context")
        cat = state.category
        label = CATEGORY_LABEL.get(cat.value if cat else "", "Unknown")
        st.markdown(f"### {CATEGORY_EMOJI.get(cat, '❓')} {label}")
        st.markdown(f"**Urgency** · {_tone_badge(state.urgency_score)} · "
                    f"score {state.urgency_score:.2f}")
        st.progress(min(1.0, state.urgency_score))

        if state.is_duplicate:
            st.warning(f"⚠ Likely duplicate of {state.duplicate_of} "
                       f"(similarity {state.duplicate_similarity:.2f})")

        st.markdown("**Deadlines**")
        if state.deadlines:
            for d in state.deadlines:
                suffix = f"— {d.days_from_now} day(s)" if d.days_from_now is not None else ""
                st.markdown(f"- `{d.raw}` {suffix}")
        else:
            st.caption("None extracted")

        st.markdown("**Entities**")
        if state.entities:
            for e in state.entities[:8]:
                st.markdown(f"- `{e.kind}` · {e.value}")
        else:
            st.caption("None extracted")

        st.markdown("**Confidence**")
        _confidence_bar("Triage", state.triage_confidence, st)
        _confidence_bar("Context", state.context_confidence, st)

        with st.expander("Why this category? (explainability)"):
            for r in state.triage_reasons:
                st.markdown(f"- {r}")
            for r in state.context_reasons:
                st.markdown(f"- {r}")

    # ---- Panel 3: Reply Draft -----------------------------------------
    with col_reply:
        st.subheader("3 · Reply Draft")
        if state.needs_manual_review:
            st.error("🚦 **Manual review required**")
            st.markdown("The draft was suppressed because the pipeline lacked "
                        "enough context to answer safely.")
            if state.escalation_reasons:
                st.markdown("**Reasons:** " + ", ".join(state.escalation_reasons))
        else:
            _confidence_bar("Reply", state.reply_confidence, st)
            st.markdown("**Quality gate:** " +
                        ("✅ approved" if state.quality_approved else "⚠ needs attention"))
            draft = state.draft_reply or "_No draft produced._"
            st.text_area("Draft", value=draft, height=160)
            st.button("📋 Copy to clipboard", width="stretch",
                      on_click=lambda: st.toast("Copy from the text area above."))

        if state.summary:
            st.markdown("**Summary** (informational message)")
            st.markdown(f"> {state.summary}")

        st.markdown(f"**Pipeline status:** `{state.pipeline_status}`")
        st.markdown(f"**Processing time:** {state.processing_time_ms:.1f} ms")

        if state.quality_issues:
            with st.expander(f"Quality issues ({len(state.quality_issues)})"):
                for issue in state.quality_issues:
                    st.markdown(f"- {issue}")

        with st.expander("Trace (agent-by-agent)"):
            for step in state.trace:
                st.markdown(f"- **{step.agent}** → {step.status}  "
                            f"({step.duration_ms:.0f} ms)")
                for r in step.reasons:
                    st.markdown(f"    - {r}")


# ---------------------------------------------------------------------------
# Benchmark page
# ---------------------------------------------------------------------------
@st.cache_data
def _run_benchmark_cached(use_llm: bool, detect_duplicates: bool) -> dict:
    dataset = load_dataset(SAMPLE_DATASET_PATH)
    result = run_benchmark(dataset, use_llm=use_llm, detect_duplicates=detect_duplicates)
    return {"summary": result.to_dict(), "details": result.details}


def _page_benchmark() -> None:
    st.title("📊 Benchmark")
    st.caption(
        f"Runs the {SAMPLE_DATASET_PATH} sample set (51 labelled emails) and "
        "reports the Section XII metrics. Relative dates resolve against a "
        "pinned reference date for reproducibility."
    )

    with st.expander("Dataset sample (first 5)"):
        df_head = pd.DataFrame(load_dataset(SAMPLE_DATASET_PATH)[:5])
        st.dataframe(df_head[["id", "category", "subject", "requires_reply"]])

    use_llm = st.toggle("Use Ollama LLM (rule-based fallback otherwise)", value=False)
    detect_dups = st.toggle("Enable duplicate detection", value=True)
    run = st.button("▶ Run benchmark", type="primary")

    if not run:
        st.info("Press **Run benchmark** to evaluate the pipeline over the dataset.")
        st.stop()

    with st.spinner("Evaluating 51 emails…"):
        cached = _run_benchmark_cached(use_llm, detect_dups)
    summary, details = cached["summary"], cached["details"]

    st.markdown("### Overall metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Triage accuracy", f"{summary['triage_accuracy']:.2%}")
    m2.metric("Urgency accuracy", f"{summary['urgency_accuracy']:.2%}")
    m3.metric("Explainability", f"{summary['explainability_score']:.2%}")
    m4.metric("Duplicate handling", f"{summary['duplicate_handling_rate']:.2%}")

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Context: deadlines (P/R)",
              f"{summary['context_deadlines']['precision']:.2f} / "
              f"{summary['context_deadlines']['recall']:.2f}")
    m6.metric("Context: entities (P/R)",
              f"{summary['context_entities']['precision']:.2f} / "
              f"{summary['context_entities']['recall']:.2f}")
    m7.metric("Reply relevance (0-3)", f"{summary['reply_relevance']['mean_score']:.2f}")
    m8.metric("Processing time", f"{summary['processing_time_ms']['mean']:.0f} ms")

    st.markdown("### Per-message breakdown")
    df = pd.DataFrame(details)
    st.dataframe(
        df[[
            "id", "subject", "true_category", "pred_category", "category_correct",
            "urgency_score", "needs_review", "processing_ms",
        ]].sort_values("id"),
        width="stretch", height=420,
    )

    st.markdown("### Reply relevance scale")
    counts = summary["reply_relevance"]["scale_counts"]
    st.dataframe(pd.DataFrame(
        {"score": ["none", "poor", "acceptable", "good"],
         "count": [counts.get("none", 0), counts.get("poor", 0),
                   counts.get("acceptable", 0), counts.get("good", 0)]}),
        width="stretch")

    st.download_button(
        "⬇ Download per-message CSV",
        data=df.to_csv(index=False),
        file_name="inboxpilot_benchmark.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Docs page
# ---------------------------------------------------------------------------
def _page_docs() -> None:
    st.title("📚 Docs")
    st.markdown(
        """
### Architecture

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

### The five agents
- **Input Agent** — normalises whitespace, strips quoted history / signature
  blocks, and segments salutation, body, and closing.
- **Triage Agent** — assigns one of six categories and a 0–1 urgency score via
  keyword + deadline-proximity rules; an Ollama disambiguation step breaks ties.
- **Context Agent** — extracts deadlines, entities, action phrases and
  questions; builds an intent sentence and a summary for informational mail.
- **Reply Agent** — drafts the reply (LLM first, template fallback), matching
  the detected tone.  Returns *NEEDS_REVIEW* when context is insufficient.
- **Quality Agent** — runs tone, length, and deadline-consistency checks,
  computes an overall confidence, and either approves or suppresses the draft
  and flags the email for manual review.

### Escalation (Algorithm 1)
When the Quality Agent's overall confidence falls below the threshold — or any
single agent does — the draft is **suppressed** and the email is routed to
manual review, e.g. *"Following up - any update?"*.

### Metrics (Section XII)
| Metric | Definition |
|---|---|
| Triage accuracy | predicted category == ground-truth label |
| Urgency accuracy | high / non-high match |
| Context P/R | deadlines & entities vs the labelled set (fuzzy match) |
| Reply relevance | 0–3 heuristic (refined by human raters via CSV) |
| Explainability | fraction of agents attaching reasons |
| Duplicate handling | 2nd+ occurrences of near-duplicate groups flagged |
| Processing time | mean / median / p95 ms |

### Run
```
streamlit run ui/app.py          # this app
python -m evaluation.benchmark    # CLI benchmark
python -m pytest                  # tests
```
        """
    )


# ---------------------------------------------------------------------------
# Sidebar + routing
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("InboxPilot AI")
    page = st.radio("View", ["Assistant", "Benchmark", "Docs"])
    st.divider()
    st.session_state["use_llm"] = st.toggle(
        "Ollama LLM (local)", value=False,
        help="Uses the Ollama backend when reachable; falls back to rules.")
    st.session_state["detect_duplicates"] = st.toggle(
        "Duplicate detection", value=True)
    st.divider()
    st.caption("Thresholds")
    st.caption(f"High urgency ≥ {URGENCY_HIGH_THRESHOLD}")
    st.caption(f"Escalation confidence < 0.45")

if page == "Assistant":
    _page_assistant()
elif page == "Benchmark":
    _page_benchmark()
else:
    _page_docs()
