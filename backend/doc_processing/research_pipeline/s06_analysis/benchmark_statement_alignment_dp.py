"""Load production-shaped statement-alignment cases from persisted artifacts.

The rejected anchored/banded alignment engines formerly benchmarked here were
removed after corpus and adversarial evaluation showed that they were unsafe.
The useful deterministic case loader remains for the selected Numba kernel and
long-proof endpoint benchmark.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
    PreparedStatementSearchQuery,
    PreparedStatementSearchScope,
)


_MIN_EXACT_FRAGMENT_TOKENS = 6


@dataclass(frozen=True, slots=True)
class AlignmentCase:
    """One production-shaped rare-token window presented to semi-global DP."""

    case_id: str
    paper_id: str
    source_kind: str
    query: tuple[str, ...]
    candidate: tuple[str, ...]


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
    token_end = len(scope.token_values)
    anchor_options = [
        (len(positions), query_index, positions)
        for query_index, value in enumerate(query_values)
        if (
            positions := scope.posting_positions(
                value,
                start_token=0,
                end_token=token_end,
            )
        )
    ]
    if not anchor_options:
        return
    _count, query_anchor_index, anchor_indices = min(anchor_options)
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
        window_start = max(0, anchor_index - query_anchor_index - slack)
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
                for case in _alignment_cases_for_query(
                    case_prefix=f"{part_path.stem}:{row_index}",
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


__all__ = ["AlignmentCase", "load_alignment_cases"]
