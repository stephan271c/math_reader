from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from dataclasses import dataclass
from typing import Any, TypeVar, cast

from doc_processing.extraction.contracts import (
    FlattenedStatementPayload,
    NormalizedExtractionPayload,
)
from doc_processing.extraction.normalization import as_normalized_extraction_payload
from doc_processing.extraction.parts import (
    ExtractionPartPayloadError,
    flatten_statement_payloads_strict,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical as normalize_label,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import parse_sub_locator
from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.latex_utils.statements.types import CANONICAL_STATEMENT_TYPES
from doc_processing.layout.artifacts.bbox_index import DocumentBboxIndex

from .absolute import resolve_single_absolute_reference
from .classification import assign_analysis_status, is_citation_reference
from .context import ResolutionContext, StatementIdentityIndexes
from .contracts import (
    InternalReferenceResolverStatementPayload,
    ReferenceResolverStatementPayload,
    ResolverReferencePayload,
    build_internal_reference_resolver_statements,
    has_complete_semantic_locator_payload,
    required_resolver_reference_list,
)
from .equations import load_bbox_index
from .equation_locator import canonical_equation_label
from .identity import AbsoluteReferenceIdentity
from .resolution_state import ReferenceResolutionState
from .resolved_graph import (
    ResolvedReferenceEntry,
    ResolvedReferenceGraph,
    ResolvedReferencePair,
    attach_used_by_resolved_links,
    statement_by_index,
)
from .results import ReferenceResolutionResult, UnresolvedReferenceRecord
from .stats import ResolutionStats
from .summary import build_reference_resolution_summary
from .traversal import iter_materialized_references

logger = logging.getLogger(__name__)

RESOLVABLE_TYPE_CANONICAL = frozenset(CANONICAL_STATEMENT_TYPES)

PART_PATTERN = "*_part_*.json"

_ResolverStatementT = TypeVar(
    "_ResolverStatementT",
    ReferenceResolverStatementPayload,
    InternalReferenceResolverStatementPayload,
)


def load_flattened_statements(
    part_files: list[Path],
) -> tuple[list[FlattenedStatementPayload], int, int, list[str]]:
    """Read part files and return flattened statements plus ingestion counts."""
    skipped = 0
    payloads: list[tuple[str, NormalizedExtractionPayload]] = []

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

        try:
            normalized_payload = as_normalized_extraction_payload(payload)
        except ValueError as exc:
            raise ExtractionPartPayloadError(
                f"Extraction part {part_file.name} violates normalized "
                f"extraction contract: {exc}"
            ) from exc
        payloads.append((part_file.name, normalized_payload))

    flattened = flatten_statement_payloads_strict(payloads)
    return (
        [statement.to_payload() for statement in flattened.statements],
        flattened.processed,
        skipped,
        flattened.source_files,
    )


def build_statement_identity_indexes(
    statements: Sequence[InternalReferenceResolverStatementPayload],
) -> StatementIdentityIndexes:
    """Index visible author labels and generated numbers without conflation."""

    author_labels: dict[tuple[str, str], list[int]] = defaultdict(list)
    system_numbers: dict[tuple[str, str], list[int]] = defaultdict(list)

    for statement in statements:
        statement_type = normalize_type(statement.get("type"))
        if statement_type not in RESOLVABLE_TYPE_CANONICAL:
            continue

        statement_index = statement.get("index")
        if not isinstance(statement_index, int):
            continue
        author_label = normalize_label(statement.get("author_label"))
        if author_label:
            author_labels[(statement_type, author_label)].append(statement_index)
        system_number = normalize_label(statement.get("system_number"))
        if system_number:
            system_numbers[(statement_type, system_number)].append(statement_index)

    return StatementIdentityIndexes(
        author_labels={key: tuple(value) for key, value in author_labels.items()},
        system_numbers={key: tuple(value) for key, value in system_numbers.items()},
    )


def build_equation_statement_registry(
    statements: Sequence[InternalReferenceResolverStatementPayload],
) -> dict[str, list[int]]:
    """Index statement-declared equation labels for explicit fallback linking."""
    eq_registry: dict[str, list[int]] = defaultdict(list)
    for statement in statements:
        statement_index = statement.get("index")
        if not isinstance(statement_index, int):
            continue
        equations = statement.get("equations")
        if not isinstance(equations, list):
            continue
        for raw_eq in equations:
            normalized = canonical_equation_label(raw_eq)
            if normalized:
                eq_registry[normalized].append(statement_index)
    return eq_registry


def attach_used_by_links(
    statements: Sequence[_ResolverStatementT],
) -> None:
    """Attach reverse statement-use links derived from validated references."""

    indexed = statement_by_index(statements)
    references_by_source: dict[int, list[ResolvedReferencePair]] = {}
    for position, (source_index, statement) in enumerate(indexed.items()):
        references_by_source[source_index] = [
            (
                reference,
                None
                if is_citation_reference(reference)
                else ReferenceResolutionState.from_payload(reference),
            )
            for reference in required_resolver_reference_list(
                statement,
                position=position,
            )
        ]
    attach_used_by_resolved_links(
        cast(
            Mapping[int, InternalReferenceResolverStatementPayload],
            indexed,
        ),
        references_by_source,
    )


def _resolve_statement_references(
    statement: InternalReferenceResolverStatementPayload,
    *,
    context: ResolutionContext,
    stats: ResolutionStats,
    unresolved: list[UnresolvedReferenceRecord],
    link_equation_bboxes: bool,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
) -> list[ResolvedReferenceEntry]:
    updated_references: list[ResolvedReferenceEntry] = []
    references = statement["references"]

    for ref in references:
        for materialized_ref in iter_materialized_references(ref):
            stats.record_reference()
            ref_copy = materialized_ref.payload
            kind_key = materialized_ref.kind_key

            if kind_key != "absolute":
                if kind_key == "semantic":
                    has_semantic_locator = has_complete_semantic_locator_payload(
                        ref_copy
                    )
                    sub_locator = parse_sub_locator(ref_copy.get("raw"))
                    if not has_semantic_locator:
                        ref_copy["resolution_method"] = "semantic_locator_unavailable"
                        ref_copy["resolution_confidence"] = "low"
                    else:
                        ref_copy["resolution_method"] = "semantic_locator_deferred"
                        ref_copy["resolution_confidence"] = (
                            "high" if ref_copy.get("citation_items") else "medium"
                        )
                    ref_copy.pop("candidate_resolutions", None)
                    if sub_locator:
                        ref_copy["sub_locator"] = sub_locator
                    else:
                        ref_copy.pop("sub_locator", None)
                else:
                    ref_copy.setdefault("resolution_method", "non_absolute_unresolved")
                    ref_copy.setdefault("resolution_confidence", "low")
                resolution_state = ReferenceResolutionState.from_payload(ref_copy)
                stats.record_resolution_method(
                    ref_copy,
                    unresolved=not resolution_state.is_resolved,
                )
                status = assign_analysis_status(ref_copy, state=resolution_state)
                stats.record_analysis_status(status, kind_key=kind_key)
                identity = (
                    None
                    if is_citation_reference(ref_copy)
                    or ref_copy.get("equation_reference") is True
                    else AbsoluteReferenceIdentity.from_reference_payload(ref_copy)
                )
                updated_references.append(
                    ResolvedReferenceEntry.from_resolved_payload(
                        cast(ResolverReferencePayload, ref_copy),
                        state=resolution_state,
                        identity=identity,
                    )
                )
                continue

            stats.record_absolute_reference()
            if ref_copy.get("grouped_atomic"):
                ref_copy["resolution_method"] = "grouped_atomic_member"

            resolution_state, identity = resolve_single_absolute_reference(
                ref_copy,
                statement=statement,
                context=context,
                stats=stats,
                link_equation_bboxes=link_equation_bboxes,
                bbox_near_window=bbox_near_window,
                bbox_global_fallback=bbox_global_fallback,
                bbox_anchor_topk=bbox_anchor_topk,
            )
            stats.record_resolution_method(
                ref_copy,
                unresolved=not resolution_state.is_resolved,
            )
            if resolution_state.is_resolved:
                stats.record_absolute_resolved()
            else:
                stats.record_absolute_unresolved()
                unresolved.append(
                    UnresolvedReferenceRecord.from_payload(statement, ref_copy)
                )
            status = assign_analysis_status(ref_copy, state=resolution_state)
            stats.record_analysis_status(status, kind_key="absolute")
            updated_references.append(
                ResolvedReferenceEntry.from_resolved_payload(
                    cast(ResolverReferencePayload, ref_copy),
                    state=resolution_state,
                    identity=(
                        None if ref_copy.get("equation_reference") is True else identity
                    ),
                )
            )

    return updated_references


@dataclass(frozen=True, slots=True)
class ResolvedReferenceGraphResult:
    graph: ResolvedReferenceGraph
    stats: ResolutionStats
    unresolved: list[UnresolvedReferenceRecord]


def resolve_reference_graph(
    statements: Sequence[Mapping[str, Any]],
    *,
    bbox_index: DocumentBboxIndex | None,
    link_equation_bboxes: bool,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
    bbox_page_meta: Mapping[int, Mapping[str, float]] | None = None,
) -> ResolvedReferenceGraphResult:
    """Resolve references once into an owned graph without publishing payloads."""
    stats = ResolutionStats()
    unresolved: list[UnresolvedReferenceRecord] = []
    resolver_statements = build_internal_reference_resolver_statements(statements)
    admitted_statement_by_index = statement_by_index(resolver_statements)
    statement_identities = build_statement_identity_indexes(resolver_statements)
    equation_statement_registry = build_equation_statement_registry(resolver_statements)

    context = ResolutionContext(
        statements=resolver_statements,
        statement_by_index=admitted_statement_by_index,
        statement_identities=statement_identities,
        equation_statement_registry=equation_statement_registry,
        bbox_index=bbox_index,
        statement_norms={
            index: normalize_statement_text(statement.get("statement", ""))
            for index, statement in admitted_statement_by_index.items()
        },
        bbox_page_meta={
            page: dict(meta) for page, meta in (bbox_page_meta or {}).items()
        },
    )

    entries_by_source: dict[int, list[ResolvedReferenceEntry]] = {}
    for statement in resolver_statements:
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
        entries_by_source[statement["index"]] = updated_references

    return ResolvedReferenceGraphResult(
        graph=ResolvedReferenceGraph(
            admitted_statement_by_index,
            entries_by_source,
        ),
        stats=stats,
        unresolved=unresolved,
    )


def resolve_references(
    statements: Sequence[Mapping[str, Any]],
    *,
    bbox_index: DocumentBboxIndex | None,
    link_equation_bboxes: bool,
    bbox_near_window: int,
    bbox_global_fallback: bool,
    bbox_anchor_topk: int,
) -> ReferenceResolutionResult:
    """Resolve standalone input and immediately publish one detached payload."""

    resolved = resolve_reference_graph(
        statements,
        bbox_index=bbox_index,
        link_equation_bboxes=link_equation_bboxes,
        bbox_near_window=bbox_near_window,
        bbox_global_fallback=bbox_global_fallback,
        bbox_anchor_topk=bbox_anchor_topk,
    )
    return ReferenceResolutionResult(
        stats=resolved.stats,
        unresolved=resolved.unresolved,
        statements=resolved.graph.publish(),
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
    """Resolve a directory of part files into statements plus summary metadata."""
    part_files = sorted(path for path in input_dir.glob(PART_PATTERN) if path.is_file())
    if not part_files:
        raise FileNotFoundError(
            f"No part files matching {PART_PATTERN!r} found in {input_dir}"
        )

    statements, parts_processed, parts_skipped, source_files = (
        load_flattened_statements(part_files)
    )
    bbox_index = load_bbox_index(source_files) if link_equation_bboxes else None

    result = resolve_references(
        statements,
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
