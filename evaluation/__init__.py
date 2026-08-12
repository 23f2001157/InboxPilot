"""Evaluation harness (Section XII)."""

from evaluation.metrics import compute_metrics, BenchmarkResult
from evaluation.benchmark import run_benchmark, load_dataset

__all__ = ["compute_metrics", "BenchmarkResult", "run_benchmark", "load_dataset"]
