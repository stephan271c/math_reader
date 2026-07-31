"""Read-only synthetic benchmark for definitive statement alignment.

Run from ``backend`` with::

    uv run python -m doc_processing.matching.benchmark_statement_alignment

The default workload has the 598-by-729 shape of the observed large-paper
outlier. Results are emitted as JSON; the command writes no application state.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from time import perf_counter
import tracemalloc
from typing import Literal

from .content import PreparedStatementContent
from .statement_alignment import (
    OrderedStatementRow,
    StatementAlignmentConfig,
    align_statements,
)


BENCHMARK_SCHEMA_VERSION = "statement-alignment-benchmark-v3"
BenchmarkWorkload = Literal["sparse-large-paper", "dense-oversized"]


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


def _dense_duplicate_rows(side: str, count: int) -> list[OrderedStatementRow]:
    return [
        OrderedStatementRow(
            stable_id=f"{side}-{index:04d}",
            sequence_index=index,
            content=PreparedStatementContent.from_text(
                "duplicate exact benchmark statement with stable complete body"
            ),
        )
        for index in range(count)
    ]


def run_statement_alignment_benchmark(
    source_count: int = 598,
    candidate_count: int = 729,
    *,
    config: StatementAlignmentConfig = StatementAlignmentConfig(),
    workload: BenchmarkWorkload = "sparse-large-paper",
) -> dict[str, object]:
    """Measure the canonical matcher on one reproducible structural workload."""

    for name, value in (
        ("source_count", source_count),
        ("candidate_count", candidate_count),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(config, StatementAlignmentConfig):
        raise TypeError("statement alignment benchmark config must be typed")
    if workload not in ("sparse-large-paper", "dense-oversized"):
        raise ValueError("unknown statement alignment benchmark workload")

    row_builder = _rows if workload == "sparse-large-paper" else _dense_duplicate_rows
    sources = row_builder("source", source_count)
    candidates = row_builder("candidate", candidate_count)
    tracemalloc.start()
    started = perf_counter()
    result = align_statements(
        sources,
        candidates,
        order_contract=("trusted" if workload == "sparse-large-paper" else "untrusted"),
        config=config,
        collect_diagnostics=True,
        measure_memory=False,
    )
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
            "kind": workload,
            "source_row_count": source_count,
            "candidate_row_count": candidate_count,
            "requested_pair_count": source_count * candidate_count,
        },
        "result": {
            "order_disposition": result.order_disposition,
            "anchor_count": statistics.anchor_count,
            "largest_work_unit_pair_count": (statistics.largest_work_unit_pair_count),
            "retrieved_pair_count": statistics.retrieved_pair_count,
            "evaluated_pair_count": statistics.evaluated_pair_count,
            "admissible_edge_count": statistics.admissible_edge_count,
            "selected_edge_count": len(result.selected_edges),
            "abstained_component_count": statistics.abstained_component_count,
            "phase_seconds": {
                "anchor": statistics.phases.anchor_seconds,
                "retrieval": statistics.phases.retrieval_seconds,
                "evidence": statistics.phases.evidence_seconds,
                "assignment": statistics.phases.assignment_seconds,
                "component_discovery": (statistics.phases.component_discovery_seconds),
            },
        },
        "measurement": {
            "scope": "matcher_only",
            "elapsed_seconds": round(elapsed_seconds, 6),
            "tracemalloc_peak_bytes": peak_bytes,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark definitive sparse statement alignment."
    )
    parser.add_argument("--sources", type=int, default=598)
    parser.add_argument("--candidates", type=int, default=729)
    parser.add_argument(
        "--workload",
        choices=("sparse-large-paper", "dense-oversized"),
        default="sparse-large-paper",
    )
    arguments = parser.parse_args()
    print(
        json.dumps(
            run_statement_alignment_benchmark(
                arguments.sources,
                arguments.candidates,
                workload=arguments.workload,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
