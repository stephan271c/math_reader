"""Python parity implementations for optimized dynamic-programming kernels.

These deterministic implementations deliberately mirror the production
semi-global and LCS/edit-count recurrences without Numba. They catch optimized
kernel drift, but are not independent correctness oracles. Correctness evidence
lives in reviewed goldens and algorithm-independent properties beside the
public tests.
"""

from __future__ import annotations

from collections.abc import Sequence

from doc_processing.extraction.statement_offsets import StatementSemiGlobalAlignment
from doc_processing.matching.evidence import TokenEditCounts


_DIAGONAL = 0
_DELETION = 1
_INSERTION = 2


def align_token_sequences_semi_global_python_reference(
    query: tuple[str, ...],
    candidate: tuple[str, ...],
) -> StatementSemiGlobalAlignment | None:
    """Return the semi-global contract through the Python parity path."""

    if not query or not candidate:
        return None
    columns = len(candidate) + 1
    previous_costs = [0] * columns
    previous_matches = [0] * columns
    previous_starts = list(range(columns))
    operations = [bytearray(columns)]
    for query_index, query_value in enumerate(query, start=1):
        current_costs = [query_index * 2] + [0] * (columns - 1)
        current_matches = [0] * columns
        current_starts = [0] * columns
        current_operations = bytearray(columns)
        current_operations[0] = _DELETION
        for candidate_index, candidate_value in enumerate(candidate, start=1):
            substitution_cost = int(query_value != candidate_value) * 2
            best_cost = previous_costs[candidate_index - 1] + substitution_cost
            best_matches = previous_matches[candidate_index - 1] - int(
                substitution_cost == 0
            )
            best_start = previous_starts[candidate_index - 1]
            operation = _DIAGONAL

            deletion_cost = previous_costs[candidate_index] + 2
            deletion_matches = previous_matches[candidate_index]
            deletion_start = previous_starts[candidate_index]
            if deletion_cost < best_cost or (
                deletion_cost == best_cost
                and (
                    deletion_matches < best_matches
                    or (
                        deletion_matches == best_matches and deletion_start < best_start
                    )
                )
            ):
                best_cost = deletion_cost
                best_matches = deletion_matches
                best_start = deletion_start
                operation = _DELETION

            insertion_cost = current_costs[candidate_index - 1] + 1
            insertion_matches = current_matches[candidate_index - 1]
            insertion_start = current_starts[candidate_index - 1]
            if insertion_cost < best_cost or (
                insertion_cost == best_cost
                and (
                    insertion_matches < best_matches
                    or (
                        insertion_matches == best_matches
                        and insertion_start < best_start
                    )
                )
            ):
                best_cost = insertion_cost
                best_matches = insertion_matches
                best_start = insertion_start
                operation = _INSERTION

            current_costs[candidate_index] = best_cost
            current_matches[candidate_index] = best_matches
            current_starts[candidate_index] = best_start
            current_operations[candidate_index] = operation
        previous_costs = current_costs
        previous_matches = current_matches
        previous_starts = current_starts
        operations.append(current_operations)

    best_end = min(
        range(1, columns),
        key=lambda end: (
            previous_costs[end],
            previous_matches[end],
            abs((end - previous_starts[end]) - len(query)),
            previous_starts[end],
            end,
        ),
    )
    start = previous_starts[best_end]
    if start >= best_end:
        return None

    supported: list[tuple[int, int]] = []
    query_index = len(query)
    candidate_index = best_end
    while query_index > 0:
        operation = operations[query_index][candidate_index]
        if operation == _DIAGONAL:
            if query[query_index - 1] == candidate[candidate_index - 1]:
                supported.append((query_index - 1, candidate_index - 1))
            query_index -= 1
            candidate_index -= 1
        elif operation == _DELETION:
            query_index -= 1
        else:
            candidate_index -= 1
    supported.reverse()
    return StatementSemiGlobalAlignment(
        token_start=start,
        token_end=best_end,
        supported_pairs=tuple(supported),
    )


def ordered_match_and_edit_counts_python_reference(
    source: Sequence[str],
    candidate: Sequence[str],
) -> tuple[int, TokenEditCounts]:
    """Return LCS/edit counts through the Python parity path."""

    rows = len(source) + 1
    columns = len(candidate) + 1
    previous_distance = list(range(columns))
    previous_lcs = [0] * columns
    operations = [bytearray(columns) for _ in range(rows)]

    for source_index in range(1, rows):
        current_distance = [source_index] + [0] * (columns - 1)
        current_lcs = [0] * columns
        operations[source_index][0] = _DELETION
        source_value = source[source_index - 1]
        for candidate_index in range(1, columns):
            equal = source_value == candidate[candidate_index - 1]
            if equal:
                current_lcs[candidate_index] = previous_lcs[candidate_index - 1] + 1
            else:
                current_lcs[candidate_index] = max(
                    previous_lcs[candidate_index],
                    current_lcs[candidate_index - 1],
                )

            diagonal = previous_distance[candidate_index - 1] + int(not equal)
            deletion = previous_distance[candidate_index] + 1
            insertion = current_distance[candidate_index - 1] + 1
            if diagonal <= deletion and diagonal <= insertion:
                current_distance[candidate_index] = diagonal
                operations[source_index][candidate_index] = _DIAGONAL
            elif deletion <= insertion:
                current_distance[candidate_index] = deletion
                operations[source_index][candidate_index] = _DELETION
            else:
                current_distance[candidate_index] = insertion
                operations[source_index][candidate_index] = _INSERTION
        previous_distance = current_distance
        previous_lcs = current_lcs

    insertions = deletions = substitutions = 0
    source_index = len(source)
    candidate_index = len(candidate)
    while source_index or candidate_index:
        operation = (
            operations[source_index][candidate_index]
            if source_index and candidate_index
            else _DELETION
            if source_index
            else _INSERTION
        )
        if operation == _DIAGONAL:
            substitutions += int(
                source[source_index - 1] != candidate[candidate_index - 1]
            )
            source_index -= 1
            candidate_index -= 1
        elif operation == _DELETION:
            deletions += 1
            source_index -= 1
        else:
            insertions += 1
            candidate_index -= 1
    return previous_lcs[-1], TokenEditCounts(insertions, deletions, substitutions)


__all__ = [
    "align_token_sequences_semi_global_python_reference",
    "ordered_match_and_edit_counts_python_reference",
]
