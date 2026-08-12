"""Benchmark runner (Section XII).

Runs the InboxPilot pipeline over the labeled sample dataset and computes all
evaluation metrics.  Relative date phrases are resolved against a pinned
reference date so results are reproducible.

Usage:
    python -m evaluation.benchmark                      # rule-based
    python -m evaluation.benchmark --use-llm            # enable Ollama
    python -m evaluation.benchmark --today 2026-08-09   # pin reference date
    python -m evaluation.benchmark --output-dir evaluation/results

Outputs
-------
* evaluation/results/metrics.json   — summary metrics
* evaluation/results/per_message.csv — per-email breakdown (triage/context/draft)
* evaluation/results/reply_ratings.csv — human-ratable reply drafts
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path
from typing import Dict, List

from inboxpilot import InboxPilotPipeline
from inboxpilot.config import SAMPLE_DATASET_PATH
from inboxpilot.models import EmailState
from inboxpilot.nlp.dates import set_reference_date
from evaluation.metrics import BenchmarkResult, compute_metrics

# Ground-truth duplicate groups (from the dataset) for Duplicate Handling Rate.
DUPLICATE_GROUPS: Dict[str, List[str]] = {}


def load_dataset(path: str = SAMPLE_DATASET_PATH) -> List[Dict]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    # CSV fallback.
    rows: List[Dict] = []
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            row["expected_deadlines"] = [s for s in row["expected_deadlines"].split(";") if s.strip()]
            row["expected_entities"] = [s for s in row["expected_entities"].split(",") if s.strip()]
            row["urgency_high"] = int(row["urgency_high"] or 0)
            rows.append(row)
    return rows


def run_benchmark(dataset: List[Dict], use_llm: bool = False,
                  detect_duplicates: bool = True) -> BenchmarkResult:
    """Run the pipeline on every dataset message and compute metrics."""
    # Rebuild duplicate groups from the data.
    DUPLICATE_GROUPS.clear()
    for e in dataset:
        g = e.get("duplicate_group") or ""
        if g:
            DUPLICATE_GROUPS.setdefault(g, []).append(e["id"])

    pipe = InboxPilotPipeline(use_llm=use_llm, detect_duplicates=detect_duplicates)
    states: List[EmailState] = []
    for e in dataset:
        states.append(pipe.process(
            raw_email=e["body"], subject=e["subject"],
            message_id=e["id"], dataset_id=e["id"],
        ))
    result = compute_metrics(states, dataset, DUPLICATE_GROUPS, llm_used=use_llm)
    result.details = _attach_dataset(result.details, dataset)
    return result


def _attach_dataset(details: List[Dict], dataset: List[Dict]) -> List[Dict]:
    by_id = {e["id"]: e for e in dataset}
    for row in details:
        e = by_id.get(row["id"], {})
        row["expected_entities"] = ", ".join(e.get("expected_entities", []))
        row["expected_deadlines"] = "; ".join(e.get("expected_deadlines", []))
    return details


def _print_summary(result: BenchmarkResult) -> None:
    print("\n=== InboxPilot AI — Benchmark Summary ===")
    print(f"Messages evaluated          : {result.n}")
    print(f"LLM backend used            : {result.llm_used}")
    print(f"Triage accuracy             : {result.triage_accuracy:.3f}")
    print(f"Urgency accuracy            : {result.urgency_accuracy:.3f}")
    print(f"Context — deadlines (P/R)   : {result.deadline_precision:.3f} / {result.deadline_recall:.3f}")
    print(f"Context — entities (P/R)    : {result.entity_precision:.3f} / {result.entity_recall:.3f}")
    print(f"Reply relevance (mean, 0-3) : {result.reply_mean_score:.3f}"
          f"   {result.reply_scale_counts}")
    print(f"Processing time (mean/med/p95): {result.processing_mean_ms:.1f} / "
          f"{result.processing_median_ms:.1f} / {result.processing_p95_ms:.1f} ms")
    print(f"Explainability score        : {result.explainability_score:.3f}")
    print(f"Duplicate handling rate     : {result.duplicate_handling_rate:.3f}")
    print(f"Escalation rate             : {result.escalation_rate:.3f}")


def _write_outputs(result: BenchmarkResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(result.to_dict(), indent=2), encoding="utf-8")

    cols = ["id", "subject", "true_category", "pred_category", "category_correct",
            "urgency_score", "urgency_expected_high", "deadline_precision",
            "deadline_recall", "entity_precision", "entity_recall",
            "processing_ms", "needs_review"]
    with (out_dir / "per_message.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for row in result.details:
            writer.writerow({c: row.get(c, "") for c in cols})

    # Human-rating template for Reply Relevance (the paper calls for a manual
    # rating stage; these columns are for the reviewer).
    rating_cols = ["id", "subject", "true_category", "draft", "summary",
                   "auto_relevance_score", "human_relevance_score", "human_comment"]
    with (out_dir / "reply_ratings.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rating_cols)
        writer.writeheader()
        for row in result.details:
            writer.writerow({
                "id": row["id"], "subject": row["subject"],
                "true_category": row["true_category"],
                "draft": row.get("draft", ""), "summary": row.get("summary", ""),
                "auto_relevance_score": row.get("auto_relevance_score", ""),
                "human_relevance_score": "", "human_comment": "",
            })

    print(f"\nWrote metrics to   {out_dir / 'metrics.json'}")
    print(f"Wrote per-msg CSV  {out_dir / 'per_message.csv'}")
    print(f"Wrote rating CSV   {out_dir / 'reply_ratings.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="InboxPilot AI benchmark")
    parser.add_argument("--use-llm", action="store_true", help="enable Ollama paths")
    parser.add_argument("--no-duplicates", action="store_true")
    parser.add_argument("--today", default="2026-08-09",
                        help="pinned reference date (ISO) for relative dates")
    parser.add_argument("--output-dir", default="evaluation/results")
    args = parser.parse_args()

    set_reference_date(date.fromisoformat(args.today))
    dataset = load_dataset()
    result = run_benchmark(dataset, use_llm=args.use_llm,
                           detect_duplicates=not args.no_duplicates)
    _print_summary(result)
    _write_outputs(result, Path(args.output_dir))


if __name__ == "__main__":
    main()
