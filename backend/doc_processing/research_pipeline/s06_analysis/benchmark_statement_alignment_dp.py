"""Benchmark relaxed statement-alignment DP variants on persisted OCR artifacts.

The production semi-global matcher is the oracle.  This module intentionally
keeps approximate algorithms in the research pipeline until corpus replays show
which speed/correctness trade-offs are acceptable.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
    PreparedStatementSearchQuery,
    PreparedStatementSearchScope,
)
from doc_processing.extraction.statement_offsets import (
    StatementSemiGlobalAlignment,
    _align_token_sequences_semi_global_python as align_token_sequences_semi_global,
)
from doc_processing.matching.evidence import collect_token_evidence


_DIAGONAL = 0
_DELETION = 1
_INSERTION = 2
_NO_OPERATION = 255
_MIN_EXACT_FRAGMENT_TOKENS = 6


@dataclass(frozen=True, slots=True)
class AlignmentCase:
    """One production-shaped rare-token window presented to semi-global DP."""

    case_id: str
    paper_id: str
    source_kind: str
    query: tuple[str, ...]
    candidate: tuple[str, ...]
    anchor_query_index: int
    anchor_candidate_indices: tuple[int, ...]

    @property
    def full_cell_count(self) -> int:
        return len(self.query) * len(self.candidate)


@dataclass(frozen=True, slots=True)
class BandedAlignmentResult:
    alignment: StatementSemiGlobalAlignment | None
    evaluated_cells: int
    touched_band_boundary: bool
    selection_key: tuple[int, int, int, int, int] | None


@dataclass(frozen=True, slots=True)
class AdaptiveAlignmentResult:
    alignment: StatementSemiGlobalAlignment | None
    evaluated_cells: int
    band_runs: int
    used_full_fallback: bool


@dataclass(frozen=True, slots=True)
class AlignmentVariant:
    name: str
    radii: tuple[int, ...]
    full_fallback: bool = False
    require_convergence: bool = False
    minimum_ordered_recall: float | None = None
    minimum_supported_recall: float | None = None


@dataclass(frozen=True, slots=True)
class _BandedRow:
    start: int
    costs: list[int]
    matches: list[int]
    starts: list[int]

    @property
    def end(self) -> int:
        return self.start + len(self.costs) - 1

    def state(self, column: int) -> tuple[int, int, int] | None:
        local_index = column - self.start
        if not 0 <= local_index < len(self.costs):
            return None
        return (
            self.costs[local_index],
            self.matches[local_index],
            self.starts[local_index],
        )


def _better_state(
    candidate: tuple[int, int, int],
    current: tuple[int, int, int] | None,
) -> bool:
    return current is None or candidate < current


def align_token_sequences_anchored_banded(
    query: tuple[str, ...],
    candidate: tuple[str, ...],
    *,
    anchor_query_index: int,
    anchor_candidate_index: int,
    radius: int,
) -> BandedAlignmentResult:
    """Approximate semi-global DP inside a band around one rare-token anchor."""

    if radius < 0:
        raise ValueError("band radius must be non-negative")
    if not query or not candidate:
        return BandedAlignmentResult(None, 0, False, None)
    if not 0 <= anchor_query_index < len(query):
        raise ValueError("query anchor is outside the query")
    if not 0 <= anchor_candidate_index < len(candidate):
        raise ValueError("candidate anchor is outside the candidate")

    candidate_length = len(candidate)
    diagonal_offset = anchor_candidate_index - anchor_query_index
    operation_rows: list[tuple[int, bytearray]] = [(0, bytearray())]
    previous: _BandedRow | None = None
    evaluated_cells = 0

    for query_index, query_value in enumerate(query, start=1):
        row_start = max(0, query_index + diagonal_offset - radius)
        row_end = min(
            candidate_length,
            query_index + diagonal_offset + radius,
        )
        if row_start > row_end:
            return BandedAlignmentResult(None, evaluated_cells, True, None)

        row_width = row_end - row_start + 1
        current_costs = [0] * row_width
        current_matches = [0] * row_width
        current_starts = [0] * row_width
        current_operations = bytearray([_NO_OPERATION]) * row_width

        for candidate_index in range(row_start, row_end + 1):
            local_index = candidate_index - row_start
            if candidate_index == 0:
                current_costs[local_index] = query_index * 2
                current_operations[local_index] = _DELETION
                evaluated_cells += 1
                continue

            best: tuple[int, int, int] | None = None
            operation = _NO_OPERATION

            if query_index == 1:
                diagonal_source = (0, 0, candidate_index - 1)
                deletion_source = (0, 0, candidate_index)
            else:
                assert previous is not None
                diagonal_source = previous.state(candidate_index - 1)
                deletion_source = previous.state(candidate_index)

            if diagonal_source is not None:
                substitution_cost = (
                    int(query_value != candidate[candidate_index - 1]) * 2
                )
                best = (
                    diagonal_source[0] + substitution_cost,
                    diagonal_source[1] - int(substitution_cost == 0),
                    diagonal_source[2],
                )
                operation = _DIAGONAL

            if deletion_source is not None:
                deletion = (
                    deletion_source[0] + 2,
                    deletion_source[1],
                    deletion_source[2],
                )
                if _better_state(deletion, best):
                    best = deletion
                    operation = _DELETION

            if local_index > 0 and current_operations[local_index - 1] != _NO_OPERATION:
                insertion = (
                    current_costs[local_index - 1] + 1,
                    current_matches[local_index - 1],
                    current_starts[local_index - 1],
                )
                if _better_state(insertion, best):
                    best = insertion
                    operation = _INSERTION

            if best is None:
                continue
            current_costs[local_index] = best[0]
            current_matches[local_index] = best[1]
            current_starts[local_index] = best[2]
            current_operations[local_index] = operation
            evaluated_cells += 1

        previous = _BandedRow(
            start=row_start,
            costs=current_costs,
            matches=current_matches,
            starts=current_starts,
        )
        operation_rows.append((row_start, current_operations))

    assert previous is not None
    final_columns = [
        column
        for column in range(max(1, previous.start), previous.end + 1)
        if operation_rows[-1][1][column - previous.start] != _NO_OPERATION
    ]
    if not final_columns:
        return BandedAlignmentResult(None, evaluated_cells, True, None)
    best_end = min(
        final_columns,
        key=lambda end: (
            previous.costs[end - previous.start],
            previous.matches[end - previous.start],
            abs((end - previous.starts[end - previous.start]) - len(query)),
            previous.starts[end - previous.start],
            end,
        ),
    )
    start = previous.starts[best_end - previous.start]
    if start >= best_end:
        return BandedAlignmentResult(None, evaluated_cells, True, None)
    selection_key = (
        previous.costs[best_end - previous.start],
        previous.matches[best_end - previous.start],
        abs((best_end - start) - len(query)),
        start,
        best_end,
    )

    supported: list[tuple[int, int]] = []
    touched_boundary = False
    query_index = len(query)
    candidate_index = best_end
    while query_index > 0:
        row_start, operations = operation_rows[query_index]
        row_end = row_start + len(operations) - 1
        if (row_start > 0 and candidate_index == row_start) or (
            row_end < candidate_length and candidate_index == row_end
        ):
            touched_boundary = True
        local_index = candidate_index - row_start
        if not 0 <= local_index < len(operations):
            return BandedAlignmentResult(None, evaluated_cells, True, None)
        operation = operations[local_index]
        if operation == _DIAGONAL:
            if query[query_index - 1] == candidate[candidate_index - 1]:
                supported.append((query_index - 1, candidate_index - 1))
            query_index -= 1
            candidate_index -= 1
        elif operation == _DELETION:
            query_index -= 1
        elif operation == _INSERTION:
            candidate_index -= 1
        else:
            return BandedAlignmentResult(None, evaluated_cells, True, None)
    supported.reverse()
    return BandedAlignmentResult(
        StatementSemiGlobalAlignment(
            token_start=start,
            token_end=best_end,
            supported_pairs=tuple(supported),
        ),
        evaluated_cells,
        touched_boundary,
        selection_key,
    )


def align_token_sequences_adaptive_banded(
    query: tuple[str, ...],
    candidate: tuple[str, ...],
    *,
    anchor_query_index: int,
    anchor_candidate_indices: Sequence[int],
    radii: Sequence[int],
    full_fallback: bool,
) -> AdaptiveAlignmentResult:
    """Try every rare-token diagonal, widening boundary-touching paths."""

    if not radii:
        raise ValueError("adaptive alignment requires at least one radius")
    if tuple(radii) != tuple(sorted(set(radii))):
        raise ValueError("adaptive alignment radii must be unique and increasing")
    if not anchor_candidate_indices:
        raise ValueError("adaptive alignment requires a candidate anchor")

    anchor_value = query[anchor_query_index]
    query_anchor_indices = tuple(
        index for index, value in enumerate(query) if value == anchor_value
    )
    diagonal_anchors: dict[int, tuple[int, int]] = {}
    for query_index in query_anchor_indices:
        for candidate_index in anchor_candidate_indices:
            diagonal_anchors.setdefault(
                candidate_index - query_index,
                (query_index, candidate_index),
            )

    evaluated_cells = 0
    last_alignment: StatementSemiGlobalAlignment | None = None
    band_runs = 0
    for radius in radii:
        radius_results: list[BandedAlignmentResult] = []
        for query_index, candidate_index in diagonal_anchors.values():
            result = align_token_sequences_anchored_banded(
                query,
                candidate,
                anchor_query_index=query_index,
                anchor_candidate_index=candidate_index,
                radius=radius,
            )
            evaluated_cells += result.evaluated_cells
            band_runs += 1
            if result.alignment is not None and result.selection_key is not None:
                radius_results.append(result)
        if not radius_results:
            continue
        best_result = min(
            radius_results,
            key=lambda item: (
                item.selection_key,
                _alignment_payload(item.alignment),
            ),
        )
        last_alignment = best_result.alignment
        if not best_result.touched_band_boundary:
            return AdaptiveAlignmentResult(
                alignment=best_result.alignment,
                evaluated_cells=evaluated_cells,
                band_runs=band_runs,
                used_full_fallback=False,
            )

    if full_fallback:
        return AdaptiveAlignmentResult(
            alignment=align_token_sequences_semi_global(query, candidate),
            evaluated_cells=evaluated_cells + len(query) * len(candidate),
            band_runs=band_runs,
            used_full_fallback=True,
        )
    return AdaptiveAlignmentResult(
        alignment=last_alignment,
        evaluated_cells=evaluated_cells,
        band_runs=band_runs,
        used_full_fallback=False,
    )


def _statement_queries(payload: dict[str, Any]) -> Iterable[tuple[str, str, int]]:
    response = payload.get("response")
    if not isinstance(response, list):
        return
    for index, row in enumerate(response):
        if not isinstance(row, dict):
            continue
        statement = row.get("statement")
        if isinstance(statement, str) and statement.strip():
            yield "statement", statement, index
        proof = row.get("proof")
        if isinstance(proof, str) and proof.strip():
            yield "proof", proof, index


def _alignment_cases_for_query(
    *,
    case_prefix: str,
    paper_id: str,
    source_kind: str,
    scope: PreparedStatementSearchScope,
    query: PreparedStatementSearchQuery,
    max_candidates: int,
) -> Iterable[AlignmentCase]:
    query_values = query.token_values
    if len(query_values) < 3 or not scope.token_values:
        return
    token_start = 0
    token_end = len(scope.token_values)
    anchor_options = [
        (len(positions), query_index, value, positions)
        for query_index, value in enumerate(query_values)
        if (
            positions := scope.posting_positions(
                value,
                start_token=token_start,
                end_token=token_end,
            )
        )
    ]
    if not anchor_options:
        return
    _count, query_anchor_index, _value, anchor_indices = min(anchor_options)
    slack = max(8, len(query_values) // 2)
    query_counts = Counter(query_values)
    minimum_group_support = max(3, math.ceil(len(query_values) * 0.45))
    minimum_fragment_support = min(
        8,
        max(6, math.ceil(len(query_values) * 0.20)),
    )
    minimum_alignment_support = (
        min(minimum_group_support, minimum_fragment_support)
        if len(query_values) >= _MIN_EXACT_FRAGMENT_TOKENS
        else minimum_group_support
    )
    seen_windows: set[tuple[int, int]] = set()
    for occurrence_index, anchor_index in enumerate(anchor_indices[:max_candidates]):
        window_start = max(
            token_start,
            anchor_index - query_anchor_index - slack,
        )
        window_end = min(
            token_end,
            window_start + len(query_values) * 2 + slack * 2,
        )
        if (window_start, window_end) in seen_windows:
            continue
        seen_windows.add((window_start, window_end))
        window_values = scope.token_values[window_start:window_end]
        window_overlap = sum((query_counts & Counter(window_values)).values())
        if window_overlap < minimum_alignment_support:
            continue
        yield AlignmentCase(
            case_id=f"{case_prefix}:{source_kind}:{occurrence_index}",
            paper_id=paper_id,
            source_kind=source_kind,
            query=query_values,
            candidate=window_values,
            anchor_query_index=query_anchor_index,
            anchor_candidate_indices=tuple(
                index
                for index, value in enumerate(window_values)
                if value == query_values[query_anchor_index]
            ),
        )


def _model_directories(
    processed_output_root: Path,
    *,
    model_directory: str,
    paper_ids: frozenset[str],
) -> list[Path]:
    directories = [
        path
        for path in processed_output_root.rglob(model_directory)
        if path.is_dir()
        and path.parent.name == "llm_output"
        and (not paper_ids or path.parent.parent.name in paper_ids)
    ]
    return sorted(directories, key=lambda path: path.as_posix())


def load_alignment_cases(
    *,
    processed_data_root: Path,
    processed_output_root: Path,
    model_directory: str,
    paper_ids: frozenset[str] = frozenset(),
    max_papers: int | None = None,
    max_cases: int | None = None,
    max_candidates_per_query: int = 256,
) -> tuple[list[AlignmentCase], dict[str, int]]:
    """Load deterministic production-shaped alignment windows from artifacts."""

    if max_papers is not None and max_papers < 1:
        raise ValueError("max_papers must be positive")
    if max_cases is not None and max_cases < 1:
        raise ValueError("max_cases must be positive")
    if max_candidates_per_query < 1:
        raise ValueError("max_candidates_per_query must be positive")

    cases: list[AlignmentCase] = []
    counts = Counter[str]()
    model_directories = _model_directories(
        processed_output_root,
        model_directory=model_directory,
        paper_ids=paper_ids,
    )
    if max_papers is not None and max_papers < len(model_directories):
        model_directories = [
            model_directories[index * len(model_directories) // max_papers]
            for index in range(max_papers)
        ]

    for model_directory_path in model_directories:
        paper_id = model_directory_path.parent.parent.name
        counts["papers"] += 1
        paper_relative = model_directory_path.parent.parent.relative_to(
            processed_output_root
        )
        split_directory = processed_data_root / paper_relative / "split"
        for part_path in sorted(model_directory_path.glob("*_part_*.json")):
            split_path = split_directory / f"{part_path.stem}.md"
            if not split_path.is_file():
                counts["parts_missing_markdown"] += 1
                continue
            try:
                payload = json.loads(part_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                counts["parts_invalid_json"] += 1
                continue
            if not isinstance(payload, dict):
                counts["parts_invalid_payload"] += 1
                continue
            markdown = split_path.read_text(encoding="utf-8")
            context = PreparedStatementSearchContext()
            scope = context.prepare_scope(
                scope_id=part_path.stem,
                raw_text=markdown,
                document_start=0,
            )
            counts["parts"] += 1
            for source_kind, text, row_index in _statement_queries(payload):
                counts[f"{source_kind}_queries"] += 1
                query = context.prepare_query(text)
                case_prefix = f"{part_path.stem}:{row_index}"
                for case in _alignment_cases_for_query(
                    case_prefix=case_prefix,
                    paper_id=paper_id,
                    source_kind=source_kind,
                    scope=scope,
                    query=query,
                    max_candidates=max_candidates_per_query,
                ):
                    cases.append(case)
                    if max_cases is not None and len(cases) >= max_cases:
                        counts["cases"] = len(cases)
                        return cases, dict(counts)
    counts["cases"] = len(cases)
    return cases, dict(counts)


def _alignment_payload(
    alignment: StatementSemiGlobalAlignment | None,
) -> tuple[int, int, tuple[tuple[int, int], ...]] | None:
    if alignment is None:
        return None
    return (
        alignment.token_start,
        alignment.token_end,
        alignment.supported_pairs,
    )


def _alignment_summary(
    payload: tuple[int, int, tuple[tuple[int, int], ...]] | None,
) -> dict[str, Any] | None:
    if payload is None:
        return None
    supported_pairs = payload[2]
    return {
        "token_start": payload[0],
        "token_end": payload[1],
        "supported_pair_count": len(supported_pairs),
        "first_supported_pairs": supported_pairs[:5],
        "last_supported_pairs": supported_pairs[-5:],
    }


def _accepted_group(
    case: AlignmentCase,
    alignment: StatementSemiGlobalAlignment | None,
) -> bool:
    if alignment is None:
        return False
    evidence = collect_token_evidence(
        case.query,
        case.candidate[alignment.token_start : alignment.token_end],
    )
    return (
        evidence.ordered_match_count >= max(3, math.ceil(len(case.query) * 0.45))
        and evidence.candidate_precision >= 0.30
    )


def _time_full(cases: Sequence[AlignmentCase], repeats: int) -> float:
    started = perf_counter()
    for _repeat in range(repeats):
        for case in cases:
            align_token_sequences_semi_global(case.query, case.candidate)
    return perf_counter() - started


def _run_variant(
    case: AlignmentCase,
    variant: AlignmentVariant,
) -> AdaptiveAlignmentResult:
    if not variant.require_convergence:
        return align_token_sequences_adaptive_banded(
            case.query,
            case.candidate,
            anchor_query_index=case.anchor_query_index,
            anchor_candidate_indices=case.anchor_candidate_indices,
            radii=variant.radii,
            full_fallback=variant.full_fallback,
        )
    if len(variant.radii) != 2:
        raise ValueError("convergence variants require exactly two radii")

    lower = align_token_sequences_adaptive_banded(
        case.query,
        case.candidate,
        anchor_query_index=case.anchor_query_index,
        anchor_candidate_indices=case.anchor_candidate_indices,
        radii=(variant.radii[0],),
        full_fallback=False,
    )
    upper = align_token_sequences_adaptive_banded(
        case.query,
        case.candidate,
        anchor_query_index=case.anchor_query_index,
        anchor_candidate_indices=case.anchor_candidate_indices,
        radii=(variant.radii[1],),
        full_fallback=False,
    )
    evaluated_cells = lower.evaluated_cells + upper.evaluated_cells
    converged = lower.alignment == upper.alignment and upper.alignment is not None
    if converged and variant.minimum_ordered_recall is not None:
        assert upper.alignment is not None
        evidence = collect_token_evidence(
            case.query,
            case.candidate[upper.alignment.token_start : upper.alignment.token_end],
        )
        converged = (
            evidence.ordered_match_count / len(case.query)
            >= variant.minimum_ordered_recall
        )
    if converged and variant.minimum_supported_recall is not None:
        assert upper.alignment is not None
        converged = (
            len(upper.alignment.supported_pairs) / len(case.query)
            >= variant.minimum_supported_recall
        )
    if converged:
        return AdaptiveAlignmentResult(
            alignment=upper.alignment,
            evaluated_cells=evaluated_cells,
            band_runs=lower.band_runs + upper.band_runs,
            used_full_fallback=False,
        )
    return AdaptiveAlignmentResult(
        alignment=align_token_sequences_semi_global(case.query, case.candidate),
        evaluated_cells=evaluated_cells + case.full_cell_count,
        band_runs=lower.band_runs + upper.band_runs,
        used_full_fallback=True,
    )


def _time_variant(
    cases: Sequence[AlignmentCase],
    variant: AlignmentVariant,
    repeats: int,
) -> float:
    started = perf_counter()
    for _repeat in range(repeats):
        for case in cases:
            _run_variant(case, variant)
    return perf_counter() - started


def benchmark_alignment_variants(
    cases: Sequence[AlignmentCase],
    variants: Sequence[AlignmentVariant],
    *,
    repeats: int,
    max_difference_examples: int = 20,
) -> dict[str, Any]:
    """Compare variants with exact DP outputs and downstream acceptance."""

    if repeats < 1:
        raise ValueError("benchmark repeats must be positive")
    baseline_started = perf_counter()
    baseline_alignments = [
        align_token_sequences_semi_global(case.query, case.candidate) for case in cases
    ]
    baseline_seconds = perf_counter() - baseline_started
    if repeats > 1:
        baseline_seconds += _time_full(cases, repeats - 1)
    baseline_payloads = [_alignment_payload(item) for item in baseline_alignments]
    baseline_acceptance = [
        _accepted_group(case, alignment)
        for case, alignment in zip(cases, baseline_alignments, strict=True)
    ]
    full_cells = sum(case.full_cell_count for case in cases)
    reports: list[dict[str, Any]] = []

    for variant in variants:
        variant_started = perf_counter()
        results = [_run_variant(case, variant) for case in cases]
        variant_seconds = perf_counter() - variant_started
        if repeats > 1:
            variant_seconds += _time_variant(cases, variant, repeats - 1)
        payloads = [_alignment_payload(result.alignment) for result in results]
        acceptance = [
            _accepted_group(case, result.alignment)
            for case, result in zip(cases, results, strict=True)
        ]
        exact_matches = sum(
            actual == expected
            for actual, expected in zip(payloads, baseline_payloads, strict=True)
        )
        span_matches = sum(
            (actual is None and expected is None)
            or (
                actual is not None
                and expected is not None
                and actual[:2] == expected[:2]
            )
            for actual, expected in zip(payloads, baseline_payloads, strict=True)
        )
        acceptance_matches = sum(
            actual == expected
            for actual, expected in zip(acceptance, baseline_acceptance, strict=True)
        )
        false_negatives = sum(
            expected and not actual
            for actual, expected in zip(acceptance, baseline_acceptance, strict=True)
        )
        false_positives = sum(
            actual and not expected
            for actual, expected in zip(acceptance, baseline_acceptance, strict=True)
        )
        difference_examples = []
        for case, expected, actual, expected_accept, actual_accept in zip(
            cases,
            baseline_payloads,
            payloads,
            baseline_acceptance,
            acceptance,
            strict=True,
        ):
            if expected == actual:
                continue
            difference_examples.append(
                {
                    "case_id": case.case_id,
                    "paper_id": case.paper_id,
                    "source_kind": case.source_kind,
                    "query_tokens": len(case.query),
                    "candidate_tokens": len(case.candidate),
                    "anchor_query_index": case.anchor_query_index,
                    "anchor_candidate_indices": list(case.anchor_candidate_indices),
                    "baseline": _alignment_summary(expected),
                    "variant": _alignment_summary(actual),
                    "baseline_accepted": expected_accept,
                    "variant_accepted": actual_accept,
                }
            )
            if len(difference_examples) >= max_difference_examples:
                break

        evaluated_cells = sum(result.evaluated_cells for result in results)
        reports.append(
            {
                "name": variant.name,
                "radii": list(variant.radii),
                "full_fallback": variant.full_fallback,
                "require_convergence": variant.require_convergence,
                "minimum_ordered_recall": variant.minimum_ordered_recall,
                "minimum_supported_recall": variant.minimum_supported_recall,
                "seconds": variant_seconds,
                "speedup": (
                    baseline_seconds / variant_seconds if variant_seconds else None
                ),
                "exact_alignment_matches": exact_matches,
                "exact_alignment_rate": exact_matches / len(cases) if cases else 1.0,
                "span_matches": span_matches,
                "span_match_rate": span_matches / len(cases) if cases else 1.0,
                "acceptance_matches": acceptance_matches,
                "acceptance_match_rate": (
                    acceptance_matches / len(cases) if cases else 1.0
                ),
                "acceptance_false_negatives": false_negatives,
                "acceptance_false_positives": false_positives,
                "evaluated_cells": evaluated_cells,
                "cell_fraction": evaluated_cells / full_cells if full_cells else 0.0,
                "full_fallback_count": sum(
                    result.used_full_fallback for result in results
                ),
                "difference_examples": difference_examples,
            }
        )

    return {
        "case_count": len(cases),
        "full_cell_count": full_cells,
        "baseline": {
            "name": "exact_full_dp",
            "seconds": baseline_seconds,
            "accepted_group_count": sum(baseline_acceptance),
        },
        "variants": reports,
    }


def _parse_radii(raw: str) -> tuple[int, ...]:
    values = tuple(int(item) for item in raw.split(",") if item.strip())
    if not values or any(value < 0 for value in values):
        raise argparse.ArgumentTypeError(
            "radii must be comma-separated non-negative ints"
        )
    if values != tuple(sorted(set(values))):
        raise argparse.ArgumentTypeError("radii must be unique and increasing")
    return values


def _convergence_variants(
    radii: tuple[int, ...],
) -> tuple[AlignmentVariant, ...]:
    convergence = []
    if {4, 8}.issubset(radii):
        convergence.extend(
            (
                AlignmentVariant(
                    name="converged_bands_4_8_recall_65",
                    radii=(4, 8),
                    require_convergence=True,
                    minimum_ordered_recall=0.65,
                ),
                AlignmentVariant(
                    name="converged_bands_4_8_supported_95",
                    radii=(4, 8),
                    require_convergence=True,
                    minimum_supported_recall=0.95,
                ),
            )
        )
    if {8, 16}.issubset(radii):
        convergence.append(
            AlignmentVariant(
                name="converged_bands_8_16_recall_45",
                radii=(8, 16),
                require_convergence=True,
                minimum_ordered_recall=0.45,
            )
        )
    return tuple(convergence)


def _variants(
    radii: tuple[int, ...],
    *,
    variant_set: str,
) -> tuple[AlignmentVariant, ...]:
    convergence = _convergence_variants(radii)
    if variant_set == "guarded":
        return convergence
    strict = tuple(
        AlignmentVariant(name=f"strict_band_{radius}", radii=(radius,))
        for radius in radii
    )
    return (
        *strict,
        AlignmentVariant(name="adaptive_bands", radii=radii),
        AlignmentVariant(
            name="adaptive_bands_full_fallback",
            radii=radii,
            full_fallback=True,
        ),
        *convergence,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-data-root", type=Path, required=True)
    parser.add_argument("--processed-output-root", type=Path, required=True)
    parser.add_argument("--model-directory", default="GLM-5")
    parser.add_argument("--paper-id", action="append", default=[])
    parser.add_argument("--max-papers", type=int)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--max-candidates-per-query", type=int, default=256)
    parser.add_argument("--radii", type=_parse_radii, default=(4, 8, 16, 32))
    parser.add_argument(
        "--variant-set",
        choices=("all", "guarded"),
        default="all",
    )
    parser.add_argument("--variant", action="append", default=[])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cases, corpus = load_alignment_cases(
        processed_data_root=args.processed_data_root,
        processed_output_root=args.processed_output_root,
        model_directory=args.model_directory,
        paper_ids=frozenset(args.paper_id),
        max_papers=args.max_papers,
        max_cases=args.max_cases,
        max_candidates_per_query=args.max_candidates_per_query,
    )
    variants = _variants(args.radii, variant_set=args.variant_set)
    if args.variant:
        selected_names = frozenset(args.variant)
        variants = tuple(
            variant for variant in variants if variant.name in selected_names
        )
        missing = selected_names - {variant.name for variant in variants}
        if missing:
            raise ValueError(f"Unknown or unavailable variants: {sorted(missing)}")
    report = {
        "corpus": corpus,
        "benchmark": benchmark_alignment_variants(
            cases,
            variants,
            repeats=args.repeats,
        ),
    }
    encoded = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"{encoded}\n", encoding="utf-8")
    if not args.quiet:
        print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "AdaptiveAlignmentResult",
    "AlignmentCase",
    "AlignmentVariant",
    "BandedAlignmentResult",
    "align_token_sequences_adaptive_banded",
    "align_token_sequences_anchored_banded",
    "benchmark_alignment_variants",
    "load_alignment_cases",
]
