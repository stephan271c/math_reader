"""Read-only synthetic benchmark for the dense statement alignment baseline.

Run from ``backend`` with::

    uv run python -m doc_processing.matching.benchmark_statement_alignment

The default workload has the 598-by-729 shape of the observed large-paper
outlier.  Results are emitted as JSON on stdout; the command does not write
fixtures, reports, or application state.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from time import perf_counter
import tracemalloc

from .content import PreparedStatementContent
from .statement_alignment import OrderedStatementRow, align_ordered_statements


BENCHMARK_SCHEMA_VERSION = "statement-alignment-benchmark-v1"


def _rows(side: str, count: int) -> list[OrderedStatementRow]:
    return [
        OrderedStatementRow(
            stable_id=f"{side}-{index:04d}",
            sequence_index=index,
            content=PreparedStatementContent.from_text(
                f"{side}marker{index} "
                + (
                    "alpha beta gamma benchmark source"
                    if side == "source"
                    else "delta epsilon zeta measured candidate"
                )
            ),
        )
        for index in range(count)
    ]


def run_dense_alignment_benchmark(
    source_count: int = 598,
    candidate_count: int = 729,
) -> dict[str, object]:
    """Measure one matcher-only no-anchor dense workload."""

    for name, value in (
        ("source_count", source_count),
        ("candidate_count", candidate_count),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")

    sources = _rows("source", source_count)
    candidates = _rows("candidate", candidate_count)
    tracemalloc.start()
    started = perf_counter()
    result = align_ordered_statements(sources, candidates)
    elapsed_seconds = perf_counter() - started
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    statistics = result.statistics
    return {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "algorithm_version": result.algorithm_version,
        "policy_id": result.policy_id,
        "machine": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
        },
        "workload": {
            "source_row_count": source_count,
            "candidate_row_count": candidate_count,
            "requested_pair_count": source_count * candidate_count,
        },
        "result": {
            "anchor_count": statistics.anchor_count,
            "segment_count": len(statistics.segments),
            "evaluated_pair_count": statistics.evaluated_pair_count,
            "admissible_edge_count": statistics.admissible_edge_count,
            "selected_edge_count": len(result.selected_edges),
            "largest_dp_segment_pair_count": (statistics.largest_dp_segment_pair_count),
            "largest_dp_segment_cell_count": (statistics.largest_dp_segment_cell_count),
            "order_disposition": result.order_disposition,
        },
        "measurement": {
            "elapsed_seconds": round(elapsed_seconds, 6),
            "tracemalloc_peak_bytes": peak_bytes,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark the exact dense statement alignment baseline."
    )
    parser.add_argument("--sources", type=int, default=598)
    parser.add_argument("--candidates", type=int, default=729)
    arguments = parser.parse_args()
    print(
        json.dumps(
            run_dense_alignment_benchmark(arguments.sources, arguments.candidates),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
