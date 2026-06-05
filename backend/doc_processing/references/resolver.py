from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict, cast

from doc_processing.extraction.contracts import FlattenedStatementPayload
from doc_processing.extraction.parts import flatten_statement_payloads
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical as normalize_label,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import parse_sub_locator
from doc_processing.latex_utils.statements.normalization import normalize_statement_text

from .absolute import normalize_resolved_indices, resolve_single_absolute_reference
from .classification import assign_analysis_status
from .context import ResolutionContext
from .equations import load_bbox_index
from .identity import semantic_locator_parts
from .results import ReferenceResolutionResult, UnresolvedReferenceRecord
from .stats import ResolutionStats
from .summary import build_reference_resolution_summary
from .traversal import iter_materialized_references

logger = logging.getLogger(__name__)

RESOLVABLE_TYPE_CANONICAL = {
    "definition",
    "notation",
    "assumption",
    "algorithm",
    "example",
    "exercise",
    "problem",
    "remark",
    "observation",
    "lemma",
    "proposition",
    "theorem",
    "corollary",
    "conjecture",
    "claim",
}

PART_PATTERN = "*_part_*.json"


class UsedByReferencePayload(TypedDict, total=False):
    raw: str
    kind: str
    resolved_type: str
    resolution_method: str
    resolution_confidence: str


class UsedByStatementPayload(TypedDict):
    statement_index: int
    references: list[UsedByReferencePayload]


class ReferenceResolverStatementPayload(TypedDict, total=False):
    """Validated flattened statement after resolver-owned fields are attached."""

    type: str
    author_label: str | None
    system_number: str | None
    inferred: bool
    statement: str
    proof: str | None
    equations: list[str]
    references: list[Any]
    index: int
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    pdf_regions: list[dict[str, object]]
    line_regions: list[dict[str, object]]
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_pdf_regions: list[dict[str, object]]
    proof_line_regions: list[dict[str, object]]
    used_by: list[UsedByStatementPayload]


RESOLVER_STATEMENT_FIELDS = frozenset(
    {
        "type",
        "author_label",
        "system_number",
        "inferred",
        "statement",
        "proof",
        "equations",
        "references",
        "index",
        "markdown_start_offset",
        "markdown_end_offset",
        "markdown_start_line",
        "markdown_end_line",
        "pdf_regions",
        "line_regions",
        "proof_markdown_start_offset",
        "proof_markdown_end_offset",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
        "proof_pdf_regions",
        "proof_line_regions",
    }
)


def build_reference_resolver_statements(
    statements: Sequence[FlattenedStatementPayload],
) -> list[ReferenceResolverStatementPayload]:
    """Project validated flattened inputs into resolver-owned statement payloads."""
    resolver_statements: list[ReferenceResolverStatementPayload] = []
    for statement in statements:
        resolver_statement = {
            key: value
            for key, value in statement.items()
            if key in RESOLVER_STATEMENT_FIELDS
        }
        resolver_statements.append(resolver_statement)
    return cast(list[ReferenceResolverStatementPayload], resolver_statements)


def discover_part_files(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.glob(PART_PATTERN) if path.is_file())


def load_flattened_statements(
    part_files: list[Path],
) -> tuple[list[FlattenedStatementPayload], int, int, list[str]]:
    skipped = 0
    payloads: list[tuple[str, dict[str, Any]]] = []

    for part_file in part_files:
        try:
            payload = json.loads(part_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Skipping unreadable JSON file %s: %s", part_file, exc)
            skipped += 1
            continue
        if not isinstance(payload, dict):
            logger.warning("Skipping %s: JSON payload is not an object", part_file)
            skipped += 1
            continue

        payloads.append((part_file.name, payload))

    flattened = flatten_statement_payloads(payloads)
    return (
        flattened.statements,
        flattened.processed,
        skipped + flattened.skipped,
        flattened.source_files,
    )


def build_statement_registry(
    statements: Sequence[FlattenedStatementPayload],
) -> dict[tuple[str, str], list[int]]:
    registry: dict[tuple[str, str], list[int]] = defaultdict(list)

    for statement in statements:
        statement_type = normalize_type(statement.get("type"))
        if statement_type not in RESOLVABLE_TYPE_CANONICAL:
            continue

        label_candidates = {
            normalize_label(statement.get("author_label")),
            normalize_label(statement.get("system_number")),
        }
        for label in label_candidates:
            if label:
                registry[(statement_type, label)].append(statement["index"])

    return registry


def build_equation_statement_registry(
    statements: Sequence[FlattenedStatementPayload],
) -> dict[str, list[int]]:
    eq_registry: dict[str, list[int]] = defaultdict(list)
    for statement in statements:
        statement_index = statement["index"]
        equations = statement.get("equations")
        if not isinstance(equations, list):
            continue
        for raw_eq in equations:
            normalized = normalize_label(raw_eq)
            if normalized:
                eq_registry[normalized].append(statement_index)
    return eq_registry


def _set_resolution_metadata(
    ref_copy: dict[str, Any],
    *,
    method: str,
    confidence: str,
    candidate_resolutions: list[dict[str, Any]] | None = None,
    sub_locator: str | None = None,
) -> None:
    ref_copy["resolution_method"] = method
    ref_copy["resolution_confidence"] = confidence
    if candidate_resolutions:
        ref_copy["candidate_resolutions"] = candidate_resolutions
    else:
        ref_copy.pop("candidate_resolutions", None)
    if sub_locator:
        ref_copy["sub_locator"] = sub_locator
    else:
        ref_copy.pop("sub_locator", None)


def _resolve_semantic_reference(
    ref_copy: dict[str, Any],
    *,
    statement: ReferenceResolverStatementPayload,
    context: ResolutionContext,
) -> None:
    _ = (statement, context)
    semantic_parts = semantic_locator_parts(ref_copy)
    sub_locator = parse_sub_locator(ref_copy.get("raw"))

    if semantic_parts is None:
        _set_resolution_metadata(
            ref_copy,
            method="semantic_locator_unavailable",
            confidence="low",
            sub_locator=sub_locator,
        )
        return

    _set_resolution_metadata(
        ref_copy,
        method="semantic_locator_deferred",
        confidence="high" if ref_copy.get("citation_items") else "medium",
        sub_locator=sub_locator,
    )


def _compact_used_by_reference(ref: dict[str, Any]) -> UsedByReferencePayload:
    compact: UsedByReferencePayload = {}
    for field_name in (
        "raw",
        "kind",
        "resolved_type",
        "resolution_method",
        "resolution_confidence",
    ):
        value = ref.get(field_name)
        if value is not None:
            compact[field_name] = value
    return compact


def attach_used_by_links(statements: list[ReferenceResolverStatementPayload]) -> None:
    """Attach reverse statement-use links derived from resolved references."""
    for statement in statements:
        statement["used_by"] = []

    pending_by_target: dict[int, dict[int, UsedByStatementPayload]] = defaultdict(dict)
    for fallback_index, source_statement in enumerate(statements):
        source_index = source_statement.get("index")
        if not isinstance(source_index, int):
            source_index = fallback_index

        references = source_statement.get("references")
        if not isinstance(references, list):
            continue

        for ref in references:
            if not isinstance(ref, dict):
                continue

            target_index = ref.get("resolved_index")
            if not isinstance(target_index, int):
                continue
            if target_index == source_index:
                continue
            if target_index < 0 or target_index >= len(statements):
                continue
            if ref.get("citation") is not None:
                continue

            target_links = pending_by_target[target_index]
            source_entry = target_links.get(source_index)
            if source_entry is None:
                source_entry = {
                    "statement_index": source_index,
                    "references": [],
                }
                target_links[source_index] = source_entry
            source_entry["references"].append(_compact_used_by_reference(ref))

    for target_index, source_entries in pending_by_target.items():
        statements[target_index]["used_by"] = sorted(
            source_entries.values(),
            key=lambda entry: entry["statement_index"],
        )


def _resolve_non_absolute_reference(
    ref_copy: dict[str, Any],
    *,
    statement: ReferenceResolverStatementPayload,
    context: ResolutionContext,
    kind_key: str,
) -> None:
    if kind_key == "semantic":
        _resolve_semantic_reference(
            ref_copy,
            statement=statement,
            context=context,
        )
        return

    ref_copy.setdefault("resolution_method", "non_absolute_unresolved")
    ref_copy.setdefault("resolution_confidence", "low")


def _resolve_absolute_reference_and_record(
    ref_copy: dict[str, Any],
    *,
    statement: ReferenceResolverStatementPayload,
    context: ResolutionContext,
    stats: ResolutionStats,
    unresolved: list[UnresolvedReferenceRecord],
    link_equation_bboxes: bool,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
) -> None:
    stats.record_absolute_reference()
    if ref_copy.get("grouped_atomic"):
        ref_copy["resolution_method"] = "grouped_atomic_member"

    resolve_single_absolute_reference(
        ref_copy,
        statement=statement,
        context=context,
        stats=stats,
        link_equation_bboxes=link_equation_bboxes,
        bbox_near_window=bbox_near_window,
        bbox_global_fallback=bbox_global_fallback,
        bbox_anchor_topk=bbox_anchor_topk,
    )

    final_indices = normalize_resolved_indices(ref_copy)
    stats.record_resolution_method(ref_copy, unresolved=not final_indices)
    if final_indices:
        stats.record_absolute_resolved()
        return

    stats.record_absolute_unresolved()
    unresolved.append(UnresolvedReferenceRecord.from_payload(statement, ref_copy))


def _resolve_statement_references(
    statement: ReferenceResolverStatementPayload,
    *,
    context: ResolutionContext,
    stats: ResolutionStats,
    unresolved: list[UnresolvedReferenceRecord],
    link_equation_bboxes: bool,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
) -> list[Any]:
    updated_references: list[Any] = []
    references = statement.get("references")
    if not isinstance(references, list):
        return updated_references

    for ref in references:
        if not isinstance(ref, dict):
            stats.record_reference()
            updated_references.append(ref)
            continue

        for materialized_ref in iter_materialized_references(ref):
            stats.record_reference()
            ref_copy = materialized_ref.payload
            kind_key = materialized_ref.kind_key

            if kind_key != "absolute":
                _resolve_non_absolute_reference(
                    ref_copy,
                    statement=statement,
                    context=context,
                    kind_key=kind_key,
                )
                stats.record_resolution_method(
                    ref_copy,
                    unresolved=not normalize_resolved_indices(ref_copy),
                )
                status = assign_analysis_status(ref_copy)
                stats.record_analysis_status(status, kind_key=kind_key)
                updated_references.append(ref_copy)
                continue

            _resolve_absolute_reference_and_record(
                ref_copy,
                statement=statement,
                context=context,
                stats=stats,
                unresolved=unresolved,
                link_equation_bboxes=link_equation_bboxes,
                bbox_near_window=bbox_near_window,
                bbox_global_fallback=bbox_global_fallback,
                bbox_anchor_topk=bbox_anchor_topk,
            )
            status = assign_analysis_status(ref_copy)
            stats.record_analysis_status(status, kind_key="absolute")
            updated_references.append(ref_copy)

    return updated_references


def resolve_references(
    statements: Sequence[FlattenedStatementPayload],
    registry: dict[tuple[str, str], list[int]],
    equation_statement_registry: dict[str, list[int]],
    *,
    bbox_index: dict[str, Any] | None,
    link_equation_bboxes: bool,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
) -> ReferenceResolutionResult:
    stats = ResolutionStats()
    unresolved: list[UnresolvedReferenceRecord] = []
    resolver_statements = build_reference_resolver_statements(statements)

    context = ResolutionContext(
        statements=resolver_statements,
        registry=registry,
        equation_statement_registry=equation_statement_registry,
        bbox_index=bbox_index,
        statement_norms={
            statement["index"]: normalize_statement_text(statement.get("statement", ""))
            for statement in resolver_statements
        },
    )

    for statement in resolver_statements:
        references = statement.get("references")
        if not isinstance(references, list):
            continue

        updated_references = _resolve_statement_references(
            statement,
            context=context,
            stats=stats,
            unresolved=unresolved,
            link_equation_bboxes=link_equation_bboxes,
            bbox_near_window=bbox_near_window,
            bbox_global_fallback=bbox_global_fallback,
            bbox_anchor_topk=bbox_anchor_topk,
        )
        statement["references"] = updated_references

    attach_used_by_links(resolver_statements)
    return ReferenceResolutionResult(
        stats=stats.as_raw_dict(),
        unresolved=unresolved,
        statements=resolver_statements,
    )


def resolve_directory(
    input_dir: Path,
    print_unresolved: bool = False,
    *,
    link_equation_bboxes: bool = True,
    bbox_near_window: int = 40,
    bbox_global_fallback: bool = True,
    bbox_anchor_topk: int = 3,
) -> dict[str, Any]:
    part_files = discover_part_files(input_dir)
    if not part_files:
        raise FileNotFoundError(
            f"No part files matching {PART_PATTERN!r} found in {input_dir}"
        )

    statements, parts_processed, parts_skipped, source_files = (
        load_flattened_statements(part_files)
    )
    registry = build_statement_registry(statements)
    equation_statement_registry = build_equation_statement_registry(statements)
    bbox_index = load_bbox_index(source_files) if link_equation_bboxes else None

    result = resolve_references(
        statements,
        registry,
        equation_statement_registry,
        bbox_index=bbox_index,
        link_equation_bboxes=link_equation_bboxes,
        bbox_near_window=bbox_near_window,
        bbox_global_fallback=bbox_global_fallback,
        bbox_anchor_topk=bbox_anchor_topk,
    )
    resolved_statements = result.statements

    summary = build_reference_resolution_summary(
        stats=result.stats,
        statements_total=len(resolved_statements),
        bbox_index_loaded=bool(bbox_index),
        extra_fields={
            "input_dir": str(input_dir),
            "parts_processed": parts_processed,
            "parts_skipped": parts_skipped,
        },
    )

    if print_unresolved and result.unresolved:
        print("Unresolved absolute references:")
        for item in result.unresolved:
            print(
                f"  idx={item.index} raw={item.raw!r} target={item.target!r} "
                f"method={item.resolution_method!r}"
            )

    return {"statements": resolved_statements, "summary": summary}
