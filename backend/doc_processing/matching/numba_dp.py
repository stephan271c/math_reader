"""Compiled token dynamic-programming kernels with Python-owned encoding."""

from __future__ import annotations

from collections.abc import Sequence

from numba import njit
import numpy as np
from numpy.typing import NDArray


_DIAGONAL = np.uint8(0)
_DELETION = np.uint8(1)
_INSERTION = np.uint8(2)


@njit(cache=True)
def _token_evidence_kernel(
    source: NDArray[np.int32],
    candidate: NDArray[np.int32],
) -> tuple[int, int, int, int]:
    """Return exact LCS and deterministic unit-edit decomposition counts."""

    rows = len(source) + 1
    columns = len(candidate) + 1
    previous_distance = np.arange(columns, dtype=np.int64)
    previous_lcs = np.zeros(columns, dtype=np.int64)
    operations = np.zeros((rows, columns), dtype=np.uint8)

    for source_index in range(1, rows):
        current_distance = np.empty(columns, dtype=np.int64)
        current_lcs = np.empty(columns, dtype=np.int64)
        current_distance[0] = source_index
        current_lcs[0] = 0
        operations[source_index, 0] = _DELETION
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
                operations[source_index, candidate_index] = _DIAGONAL
            elif deletion <= insertion:
                current_distance[candidate_index] = deletion
                operations[source_index, candidate_index] = _DELETION
            else:
                current_distance[candidate_index] = insertion
                operations[source_index, candidate_index] = _INSERTION

        previous_distance = current_distance
        previous_lcs = current_lcs

    insertions = 0
    deletions = 0
    substitutions = 0
    source_index = len(source)
    candidate_index = len(candidate)
    while source_index or candidate_index:
        if source_index and candidate_index:
            operation = operations[source_index, candidate_index]
        elif source_index:
            operation = _DELETION
        else:
            operation = _INSERTION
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

    return int(previous_lcs[-1]), insertions, deletions, substitutions


@njit(cache=True)
def _semi_global_alignment_kernel(
    query: NDArray[np.int32],
    candidate: NDArray[np.int32],
) -> tuple[int, int, NDArray[np.int64], NDArray[np.int64], int]:
    """Return the exact weighted semi-global selection and reverse traceback.

    Tie contract: each endpoint's DP state first minimizes weighted cost, then
    maximizes exact matches, then preserves the earlier start. Final endpoint
    selection uses cost, matches, length delta, start, and end in that order.
    Keeping the earlier start in each state is intentional: a later start lost
    there is not resurrected solely because it has a better final length delta.
    """

    query_length = len(query)
    candidate_length = len(candidate)
    columns = candidate_length + 1
    previous_costs = np.zeros(columns, dtype=np.int64)
    previous_matches = np.zeros(columns, dtype=np.int64)
    previous_starts = np.arange(columns, dtype=np.int64)
    operations = np.zeros((query_length + 1, columns), dtype=np.uint8)

    for query_index in range(1, query_length + 1):
        current_costs = np.empty(columns, dtype=np.int64)
        current_matches = np.empty(columns, dtype=np.int64)
        current_starts = np.empty(columns, dtype=np.int64)
        current_costs[0] = query_index * 2
        current_matches[0] = 0
        current_starts[0] = 0
        operations[query_index, 0] = _DELETION
        query_value = query[query_index - 1]

        for candidate_index in range(1, columns):
            equal = query_value == candidate[candidate_index - 1]
            best_cost = previous_costs[candidate_index - 1] + (0 if equal else 2)
            best_matches = previous_matches[candidate_index - 1] - int(equal)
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
            operations[query_index, candidate_index] = operation

        previous_costs = current_costs
        previous_matches = current_matches
        previous_starts = current_starts

    best_end = 1
    best_cost = previous_costs[best_end]
    best_matches = previous_matches[best_end]
    best_start = previous_starts[best_end]
    best_length_delta = abs((best_end - best_start) - query_length)
    for end in range(2, columns):
        cost = previous_costs[end]
        matches = previous_matches[end]
        start = previous_starts[end]
        length_delta = abs((end - start) - query_length)
        if (
            cost < best_cost
            or cost == best_cost
            and (
                matches < best_matches
                or matches == best_matches
                and (
                    length_delta < best_length_delta
                    or length_delta == best_length_delta
                    and (start < best_start or start == best_start and end < best_end)
                )
            )
        ):
            best_end = end
            best_cost = cost
            best_matches = matches
            best_start = start
            best_length_delta = length_delta

    supported_query = np.empty(query_length, dtype=np.int64)
    supported_candidate = np.empty(query_length, dtype=np.int64)
    supported_count = 0
    query_index = query_length
    candidate_index = best_end
    while query_index > 0:
        operation = operations[query_index, candidate_index]
        if operation == _DIAGONAL:
            if query[query_index - 1] == candidate[candidate_index - 1]:
                supported_query[supported_count] = query_index - 1
                supported_candidate[supported_count] = candidate_index - 1
                supported_count += 1
            query_index -= 1
            candidate_index -= 1
        elif operation == _DELETION:
            query_index -= 1
        else:
            candidate_index -= 1

    return (
        int(best_start),
        best_end,
        supported_query,
        supported_candidate,
        supported_count,
    )


def _encode_token_sequences(
    query: Sequence[str],
    candidate: Sequence[str],
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    token_ids: dict[str, int] = {}
    next_id = 0

    candidate_ids = np.empty(len(candidate), dtype=np.int32)
    for index, value in enumerate(candidate):
        token_id = token_ids.get(value)
        if token_id is None:
            token_id = next_id
            token_ids[value] = token_id
            next_id += 1
        candidate_ids[index] = token_id

    query_ids = np.empty(len(query), dtype=np.int32)
    for index, value in enumerate(query):
        token_id = token_ids.get(value)
        if token_id is None:
            token_id = next_id
            token_ids[value] = token_id
            next_id += 1
        query_ids[index] = token_id
    return query_ids, candidate_ids


def align_token_sequences_numba(
    query: Sequence[str],
    candidate: Sequence[str],
) -> tuple[int, int, tuple[tuple[int, int], ...]] | None:
    """Align one token sequence into another with exact production semantics."""

    if not query or not candidate:
        return None
    query_ids, candidate_ids = _encode_token_sequences(query, candidate)
    start, end, supported_query, supported_candidate, count = (
        _semi_global_alignment_kernel(query_ids, candidate_ids)
    )
    if start >= end:
        return None
    supported_pairs = tuple(
        (
            int(supported_query[index]),
            int(supported_candidate[index]),
        )
        for index in range(count - 1, -1, -1)
    )
    return start, end, supported_pairs


def ordered_match_and_edit_counts_numba(
    source: Sequence[str],
    candidate: Sequence[str],
) -> tuple[int, int, int, int]:
    """Return exact production token-evidence facts from the compiled kernel."""

    source_ids, candidate_ids = _encode_token_sequences(source, candidate)
    return _token_evidence_kernel(source_ids, candidate_ids)


__all__ = [
    "align_token_sequences_numba",
    "ordered_match_and_edit_counts_numba",
]
