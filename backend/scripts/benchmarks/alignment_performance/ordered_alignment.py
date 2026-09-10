"""Bounded, process-local ordered-alignment timings (no production instrumentation).

Run from backend: uv run python -m
scripts.benchmarks.alignment_performance.ordered_alignment
Timing and tracemalloc use separate passes. Inputs and imports are excluded;
normalization is measured separately from prepared-token alignment. No shared
cache is warmed or retained by these algorithms. Legacy character scoring is
evaluation-only and is measured independently from the runtime policy.
"""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
import re
from statistics import median
from time import perf_counter
import tracemalloc
from collections.abc import Callable

from doc_processing.layout.alignment.ordered_alignment import ordered_token_pairs
from doc_processing.matching.normalization import RenderedAlignmentTokens
from doc_processing.selection.raw_edge_policy import (
    apply_raw_edge_policy,
    compare_raw_to_markdown,
)


def legacy_character_score(raw_text: str, resolved_text: str) -> float:
    """Historical ratio for offline evaluation of a non-fallback selection."""
    return SequenceMatcher(
        None,
        re.sub(r"\s+", " ", raw_text).strip().lower(),
        re.sub(r"\s+", " ", resolved_text).strip().lower(),
    ).ratio()


def measure(operation: Callable[[], object], repetitions: int) -> dict[str, float]:
    timings = []
    for _ in range(repetitions):
        start = perf_counter()
        operation()
        timings.append((perf_counter() - start) * 1000)
    tracemalloc.start()
    operation()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"median_ms": round(median(timings), 4), "peak_kib": round(peak / 1024, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, choices=range(1, 6), default=3)
    args = parser.parse_args()
    for size in (50, 100, 200):
        source = tuple(f"word{index:04d}" for index in range(size))
        cases = {
            "identical": source,
            "one_change": source[: size // 2] + ("changed",) + source[size // 2 + 1 :],
            "divergent": tuple(f"different{index:04d}" for index in range(size)),
        }
        raw = " ".join(source)
        for name, candidate in cases.items():
            text = " ".join(candidate)
            operations: dict[str, Callable[[], object]] = {
                "normalize_both": lambda: (
                    RenderedAlignmentTokens.from_text(raw),
                    RenderedAlignmentTokens.from_text(text),
                ),
                "alignment": lambda: ordered_token_pairs(source, candidate),
                "comparison": lambda: compare_raw_to_markdown(
                    raw_text=raw, candidate_text=text
                ),
                "policy": lambda: apply_raw_edge_policy(raw_text=raw, result_text=text),
                "legacy_diagnostic_only": lambda: legacy_character_score(raw, text),
            }
            print(
                json.dumps(
                    {
                        "tokens": size,
                        "case": name,
                        "repetitions": args.repetitions,
                        **{
                            key: measure(operation, args.repetitions)
                            for key, operation in operations.items()
                        },
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
