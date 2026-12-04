"""Synthetic adversarial call generator and 100k-call scale benchmarking."""

from src.simulation.benchmark import run_full_benchmark
from src.simulation.generator import GeneratedCall, generate_labeled_eval_set, stream_synthetic_calls

__all__ = [
    "GeneratedCall",
    "generate_labeled_eval_set",
    "run_full_benchmark",
    "stream_synthetic_calls",
]
