"""Bounded prepared statement searches.

Run from backend with ``uv run python -m
scripts.benchmarks.alignment_performance.statement_search``.

Medians of five warm search-only calls. Scope/query construction is excluded.
The first compiled DP call is reported separately from its five warm calls.
"""

from statistics import median
from time import perf_counter

from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
)
from doc_processing.extraction.statement_offsets import (
    align_token_sequences_semi_global,
    enumerate_exact_fragment_span_matches,
)
from doc_processing.matching.tokens import find_token_sequence_matches


def measure(call, repeats=5):
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        elapsed.append((perf_counter() - start) * 1000)
    return round(median(elapsed), 4)


def main():
    source = tuple(f"word{i}" for i in range(30_000))
    for size in (32, 128, 512):
        query = tuple(f"absent{i}" for i in range(size))
        print(
            "absent", size, measure(lambda: find_token_sequence_matches(source, query))
        )
    for repeated, sizes in ((False, (40, 80, 160, 320)), (True, (20, 40, 80, 160))):
        for size in sizes:
            words = (
                ["alpha"] * (size - 1)
                if repeated
                else [f"word{i}" for i in range(size - 1)]
            )
            context = PreparedStatementSearchContext()
            scope = context.prepare_scope(
                scope_id="benchmark",
                raw_text=" ".join(["alpha"] * 200 if repeated else words),
                document_start=0,
            )
            query = context.prepare_query(" ".join([*words, "absent"]))
            print(
                "repeated" if repeated else "unique",
                size,
                measure(lambda: enumerate_exact_fragment_span_matches(scope, query)),
            )
    query = tuple(f"word{i}" for i in range(160))
    candidate = (*query[:80], "changed", *query[81:])
    print(
        "dp_first_call",
        measure(lambda: align_token_sequences_semi_global(query, candidate), 1),
    )
    print(
        "dp_warm", measure(lambda: align_token_sequences_semi_global(query, candidate))
    )


if __name__ == "__main__":
    main()
