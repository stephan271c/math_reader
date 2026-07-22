"""Production-neutral orchestration for deterministic TeX statement extraction."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
import re
import shutil
from typing import Any

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)
from doc_processing.latex_utils.references.policy import ReferencePolicy
from .archive import materialize_source_archive
from .contracts import (
    ArchiveLimits,
    AuxCompilationResult,
    AuxCompiler,
    ProofOwnershipEvidence,
    SourceGraph,
    TexDocumentPosition,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceDiagnostic,
    TexSourceSpan,
    TexStatement,
)
from .latex_parser.equation_candidates import extract_equation_candidates
from .latex_parser.label_index import build_global_label_index
from .latex_parser.non_math_labels import (
    collect_non_math_label_objects,
    collect_non_math_label_scopes,
)
from .latex_parser.reference_linking import link_references
from .latex_parser.statement_extraction import _collect_blocked_spans, parse_statements
from .latex_utils.references.bibliography import extract_bibliography_registry
from .latex_utils.references.mentions import extract_references_from_text
from .latex_utils.statements.aliases import (
    NormalizedLatexSource,
    normalize_latex_structure_aliases_with_map,
)
from .latex_utils.statements.context import line_number_from_pos, line_positions
from .latex_utils.statements.discovery import discover_statement_environments
from .latex_utils.syntax.environments import scan_latex_document
from .reference_linking.contracts import ReferenceTarget as LinkingReferenceTarget
from .source_graph import select_source_graph


TEX_EXTRACTION_SCHEMA_VERSION = 1
_OWNER_REF_RE = re.compile(
    r"\\(?:ref|autoref|cref|Cref|eqref)\*?\s*\{\s*([^{}]+?)\s*\}",
    re.I,
)
_VISIBLE_OWNER_RE = re.compile(
    r"\b(?:theorem|lemma|proposition|corollary|definition|remark)\s*[~ ]+"
    r"(?P<number>[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)",
    re.I,
)


def _line_span(text: str, start: int, end: int) -> tuple[int, int]:
    _, positions = line_positions(text)
    return line_number_from_pos(positions, start), line_number_from_pos(positions, end)


def _source_span(source_file: str, text: str, start: int, end: int) -> TexSourceSpan:
    if start < 0 or end < start or end > len(text):
        raise ValueError(f"public TeX span is outside raw source {source_file}")
    line_start, line_end = _line_span(text, start, end)
    return TexSourceSpan(
        source_file=source_file,
        char_start=start,
        char_end=end,
        line_start=line_start,
        line_end=line_end,
    )


def _copied_source_paths(
    source_texts: Mapping[str, str], reachable_files: tuple[str, ...]
) -> set[str]:
    """Identify only byte-identical secondary files as copied sources."""
    canonical_by_text: dict[str, str] = {}
    copied: set[str] = set()
    for source_file in reachable_files:
        text = source_texts.get(source_file)
        if text is None:
            continue
        if text in canonical_by_text:
            copied.add(source_file)
        else:
            canonical_by_text[text] = source_file
    return copied


def _positions_for_raw_offset(
    graph: SourceGraph,
    source_file: str,
    raw_offset: int,
) -> list[TexDocumentPosition]:
    positions = [
        TexDocumentPosition(
            segment_order=segment.document_order,
            char_offset=raw_offset,
            source_occurrence=segment.source_occurrence,
        )
        for segment in graph.source_segments
        if segment.source_file == source_file
        and segment.char_start <= raw_offset < segment.char_end
    ]
    if positions:
        return positions
    # Empty/end-of-file fragments have no non-empty containing segment. Keep a
    # deterministic position adjacent to the last occurrence of that source.
    candidates = [
        segment
        for segment in graph.source_segments
        if segment.source_file == source_file
    ]
    if not candidates:
        return []
    segment = candidates[-1]
    return [
        TexDocumentPosition(
            segment_order=segment.document_order,
            char_offset=raw_offset,
            source_occurrence=segment.source_occurrence,
        )
    ]


def _expand_statement_rows(
    rows: list[dict[str, Any]],
    *,
    graph: SourceGraph,
    copied_sources: set[str],
) -> list[dict[str, Any]]:
    expanded: list[dict[str, Any]] = []
    for row in rows:
        source_file = str(row["source_file_rel"])
        if source_file in copied_sources:
            continue
        raw_span = row.get("_statement_span")
        if not isinstance(raw_span, tuple) or len(raw_span) != 2:
            raise ValueError("parsed TeX statement is missing its source span")
        for position in _positions_for_raw_offset(graph, source_file, int(raw_span[0])):
            occurrence = dict(row)
            occurrence["_document_position"] = position
            occurrence["_source_occurrence"] = position.source_occurrence
            expanded.append(occurrence)
    expanded.sort(key=lambda row: row["_document_position"])
    return expanded


def _display_number(
    latex_label: str | None,
    aux: AuxCompilationResult,
) -> str | None:
    normalized = normalize_reference_label_canonical(latex_label)
    if normalized is None:
        return None
    return aux.label_to_display_number.get(normalized)


def _statement_contracts(
    rows: list[dict[str, Any]],
    source_texts: Mapping[str, str],
    aux: AuxCompilationResult,
) -> tuple[tuple[TexStatement, ...], dict[int, str]]:
    statements: list[TexStatement] = []
    index_to_id: dict[int, str] = {}
    for index, row in enumerate(rows):
        row["index"] = index
        source_file = str(row["source_file_rel"])
        raw_span = row.get("_statement_span")
        if not isinstance(raw_span, tuple) or len(raw_span) != 2:
            raise ValueError("parsed TeX statement is missing its source span")
        tex_id = f"tex-statement-{index}"
        index_to_id[index] = tex_id
        span = _source_span(
            source_file,
            source_texts[source_file],
            int(raw_span[0]),
            int(raw_span[1]),
        )
        raw_tex = source_texts[source_file][span.char_start : span.char_end]
        if raw_tex != str(row["statement"]):
            raise ValueError("statement text does not match its raw source span")
        document_position = row.get("_document_position")
        if not isinstance(document_position, TexDocumentPosition):
            raise ValueError("parsed TeX statement is missing document order")
        statements.append(
            TexStatement(
                tex_id=tex_id,
                canonical_type=str(row["type"]),
                environment_name=str(row.get("_environment_name") or row["type"]),
                latex_label=(str(row["label"]) if row.get("label") else None),
                display_number=_display_number(row.get("label"), aux),
                raw_tex=raw_tex,
                span=span,
                source_order=index,
                document_position=document_position,
                environment_span=(
                    _source_span(
                        source_file,
                        source_texts[source_file],
                        int(row["_environment_span"][0]),
                        int(row["_environment_span"][1]),
                    )
                    if isinstance(row.get("_environment_span"), tuple)
                    and len(row["_environment_span"]) == 2
                    else None
                ),
            )
        )
    return tuple(statements), index_to_id


def _owner_label_index(
    statements: tuple[TexStatement, ...],
) -> dict[str, list[TexStatement]]:
    index: dict[str, list[TexStatement]] = defaultdict(list)
    for statement in statements:
        normalized = normalize_reference_label_canonical(statement.latex_label)
        if normalized:
            index[normalized].append(statement)
    return index


def _owner_number_index(
    statements: tuple[TexStatement, ...],
) -> dict[str, list[TexStatement]]:
    index: dict[str, list[TexStatement]] = defaultdict(list)
    for statement in statements:
        normalized = normalize_reference_label_canonical(statement.display_number)
        if normalized:
            index[normalized].append(statement)
    return index


def _ownership_from_title(
    *,
    title: str | None,
    statements: tuple[TexStatement, ...],
    proof_position: TexDocumentPosition,
) -> ProofOwnershipEvidence:
    if not title:
        return ProofOwnershipEvidence(association_status="unassociated")
    label_index = _owner_label_index(statements)
    number_index = _owner_number_index(statements)
    raw_reference: str | None = None
    candidates: list[TexStatement] = []
    explicit = _OWNER_REF_RE.search(title)
    if explicit is not None:
        raw_reference = explicit.group(0)
        for raw_label in explicit.group(1).split(","):
            label = normalize_reference_label_canonical(raw_label)
            if label:
                candidates.extend(label_index.get(label, ()))
    else:
        visible = _VISIBLE_OWNER_RE.search(title)
        if visible is not None:
            raw_reference = visible.group(0)
            number = normalize_reference_label_canonical(visible.group("number"))
            if number:
                candidates.extend(number_index.get(number, ()))
    candidates = list(dict.fromkeys(candidates))
    if not candidates:
        return ProofOwnershipEvidence(
            association_status="unassociated",
            raw_owner_reference=raw_reference,
        )
    if len(candidates) > 1:
        return ProofOwnershipEvidence(
            association_status="ambiguous",
            association_method="explicit_title_reference",
            raw_owner_reference=raw_reference,
            candidate_owner_ids=tuple(item.tex_id for item in candidates),
        )
    owner = candidates[0]
    owner_position = owner.document_position or TexDocumentPosition(
        owner.source_order, owner.span.char_start
    )
    eligible = proof_position > owner_position
    return ProofOwnershipEvidence(
        association_status="associated" if eligible else "ineligible",
        association_method="explicit_title_reference",
        owner_statement_id=owner.tex_id if eligible else None,
        raw_owner_reference=raw_reference,
        resolved_owner_label=owner.latex_label,
        resolved_visible_number=owner.display_number,
        eligible_by_source_order=eligible,
        candidate_owner_ids=(owner.tex_id,),
    )


def _proof_contracts(
    *,
    rows: list[dict[str, Any]],
    statements: tuple[TexStatement, ...],
    source_texts: Mapping[str, str],
    normalized_sources: Mapping[str, NormalizedLatexSource],
    graph: SourceGraph,
    statement_env_names: list[str],
) -> tuple[tuple[TexProofCandidate, ...], dict[tuple[str, int, int], str]]:
    structural_owners: dict[tuple[str, int, int, int], TexStatement] = {}
    for row, statement in zip(rows, statements, strict=True):
        raw_span = row.get("_proof_span")
        if isinstance(raw_span, tuple) and len(raw_span) == 2:
            structural_owners[
                (
                    statement.span.source_file,
                    int(raw_span[0]),
                    int(raw_span[1]),
                    (
                        statement.document_position.source_occurrence
                        if statement.document_position is not None
                        else 0
                    ),
                )
            ] = statement

    discovered: dict[tuple[str, int, int], tuple[str, str | None]] = {}
    for source_file in graph.reachable_files:
        normalized_source = normalized_sources[source_file]
        text = normalized_source.text
        scan = scan_latex_document(text, [*statement_env_names, "proof"])
        for environment in scan.environments:
            if environment.base_name != "proof":
                continue
            raw_start, raw_end = normalized_source.raw_span(
                environment.start, environment.end
            )
            key = (source_file, raw_start, raw_end)
            discovered[key] = (
                source_texts[source_file][raw_start:raw_end],
                environment.optional_args[0].strip()
                if environment.optional_args and environment.optional_args[0].strip()
                else None,
            )

    # Plain proof markers captured by the mature adjacent parser may not be a
    # formal proof environment. Retain them as independently identified spans.
    for row, statement in zip(rows, statements, strict=True):
        raw_span = row.get("_proof_span")
        proof_text = row.get("proof")
        if isinstance(raw_span, tuple) and len(raw_span) == 2 and proof_text:
            key = (statement.span.source_file, int(raw_span[0]), int(raw_span[1]))
            discovered.setdefault(key, (str(proof_text), None))

    ordered: list[
        tuple[TexDocumentPosition, tuple[str, int, int], tuple[str, str | None]]
    ] = []
    for key, payload in discovered.items():
        source_file, start, _ = key
        for position in _positions_for_raw_offset(graph, source_file, start):
            ordered.append((position, key, payload))
    ordered.sort(key=lambda item: (item[0], item[1][2]))
    proof_ids: dict[tuple[str, int, int], str] = {}
    candidates: list[TexProofCandidate] = []
    for source_order, (position, key, (raw_tex, title)) in enumerate(ordered):
        source_file, start, end = key
        proof_id = f"tex-proof-{source_order}"
        proof_ids.setdefault(key, proof_id)
        span = _source_span(source_file, source_texts[source_file], start, end)
        if source_texts[source_file][start:end] != raw_tex:
            raise ValueError("proof text does not match its raw source span")
        structural_owner = structural_owners.get((*key, position.source_occurrence))
        explicit_ownership = _ownership_from_title(
            title=title,
            statements=statements,
            proof_position=position,
        )
        if explicit_ownership.association_status != "unassociated":
            ownership = explicit_ownership
        elif structural_owner is not None:
            ownership = ProofOwnershipEvidence(
                association_status="associated",
                association_method="structural_adjacency",
                owner_statement_id=structural_owner.tex_id,
                structural_adjacency=True,
                resolved_owner_label=structural_owner.latex_label,
                resolved_visible_number=structural_owner.display_number,
            )
        else:
            ownership = explicit_ownership
        candidates.append(
            TexProofCandidate(
                proof_id=proof_id,
                raw_tex=raw_tex,
                span=span,
                source_order=source_order,
                document_position=position,
                title=title,
                ownership=ownership,
            )
        )
    return tuple(candidates), proof_ids


def _apply_proof_ids(
    statements: tuple[TexStatement, ...],
    proofs: tuple[TexProofCandidate, ...],
) -> tuple[TexStatement, ...]:
    by_owner: dict[str, list[str]] = defaultdict(list)
    for proof in proofs:
        owner_id = proof.ownership.owner_statement_id
        if proof.ownership.association_status == "associated" and owner_id:
            by_owner[owner_id].append(proof.proof_id)
    return tuple(
        replace(statement, proof_candidate_ids=tuple(by_owner[statement.tex_id]))
        for statement in statements
    )


def _mention_span(
    *,
    source_text: str,
    owner_span: TexSourceSpan,
    raw_text: str,
    search_start: int,
) -> tuple[TexSourceSpan, int]:
    start = source_text.find(
        raw_text, max(owner_span.char_start, search_start), owner_span.char_end
    )
    if start < 0:
        raise ValueError("reference mention text does not match its raw source span")
    end = start + len(raw_text)
    return _source_span(owner_span.source_file, source_text, start, end), end


def _mention_document_position(
    graph: SourceGraph,
    span: TexSourceSpan,
    owner_position: TexDocumentPosition,
) -> TexDocumentPosition:
    candidates = _positions_for_raw_offset(graph, span.source_file, span.char_start)
    return next(
        (
            position
            for position in candidates
            if position.source_occurrence == owner_position.source_occurrence
        ),
        owner_position,
    )


def _typed_targets(
    *,
    statements: tuple[TexStatement, ...],
    ref_objects: list[dict[str, Any]],
    linked_targets: list[LinkingReferenceTarget],
    source_texts: Mapping[str, str],
    graph: SourceGraph,
) -> tuple[TexReferenceTarget, ...]:
    statement_id_by_index = {
        index: statement.tex_id for index, statement in enumerate(statements)
    }
    targets: list[TexReferenceTarget] = [
        TexReferenceTarget(
            target_id=f"tex-target-statement-{index}",
            target_kind="statement",
            latex_label=statement.latex_label,
            display_number=statement.display_number,
            statement_id=statement.tex_id,
            span=statement.span,
            raw_tex=statement.raw_tex,
            document_position=statement.document_position,
        )
        for index, statement in enumerate(statements)
    ]
    for index, payload in enumerate(ref_objects):
        linked_target = linked_targets[index] if index < len(linked_targets) else None
        candidate = (
            linked_target.payload.get("candidate")
            if linked_target is not None
            else None
        )
        candidate = candidate if isinstance(candidate, Mapping) else {}
        raw_kind = str(payload.get("object_type") or "label")
        kind = (
            raw_kind
            if raw_kind
            in {
                "equation",
                "bibliography",
                "non_math",
                "label",
                "figure",
                "table",
                "section",
                "item",
            }
            else "non_math"
        )
        source_file_rel = (
            str(payload["source_file_rel"]) if payload.get("source_file_rel") else None
        )
        span: TexSourceSpan | None = None
        document_position: TexDocumentPosition | None = None
        if (
            source_file_rel is not None
            and source_file_rel in source_texts
            and isinstance(candidate.get("char_start"), int)
            and isinstance(candidate.get("char_end"), int)
        ):
            span = _source_span(
                source_file_rel,
                source_texts[source_file_rel],
                int(candidate["char_start"]),
                int(candidate["char_end"]),
            )
            positions = _positions_for_raw_offset(
                graph, source_file_rel, span.char_start
            )
            document_position = positions[0] if positions else None
        targets.append(
            TexReferenceTarget(
                target_id=f"tex-target-object-{index}",
                target_kind=kind,  # type: ignore[arg-type]
                latex_label=(
                    str(payload["latex_label"]) if payload.get("latex_label") else None
                ),
                display_number=(
                    str(payload["display_number"])
                    if payload.get("display_number")
                    else None
                ),
                statement_id=(
                    statement_id_by_index.get(linked_target.statement_index)
                    if linked_target is not None
                    and linked_target.statement_index is not None
                    else None
                ),
                bibliography_key=(
                    str(payload["bib_key"]) if payload.get("bib_key") else None
                ),
                citation_marker=(
                    str(payload["citation_marker"])
                    if payload.get("citation_marker")
                    else None
                ),
                raw_tex=(
                    source_texts[source_file_rel][span.char_start : span.char_end]
                    if span is not None and source_file_rel is not None
                    else str(payload["entry_text"])
                    if payload.get("entry_text")
                    else None
                ),
                span=span,
                document_position=document_position,
                provenance=(
                    str(payload["provenance"]) if payload.get("provenance") else None
                ),
                source_file_rel=source_file_rel,
                line_number=(
                    int(payload["line_number"])
                    if isinstance(payload.get("line_number"), int)
                    else None
                ),
                line_context=(
                    dict(payload["line_context"])
                    if isinstance(payload.get("line_context"), Mapping)
                    else None
                ),
                content_excerpt=(
                    str(payload["content_excerpt"])
                    if payload.get("content_excerpt") is not None
                    else None
                ),
                legacy_payload=dict(payload),
            )
        )
    return tuple(targets)


def _reference_contracts(
    *,
    rows: list[dict[str, Any]],
    statements: tuple[TexStatement, ...],
    proofs: tuple[TexProofCandidate, ...],
    targets: tuple[TexReferenceTarget, ...],
    source_texts: Mapping[str, str],
    reference_policy: ReferencePolicy,
    graph: SourceGraph,
) -> tuple[tuple[TexReferenceMention, ...], tuple[TexStatement, ...]]:
    proof_by_id = {proof.proof_id: proof for proof in proofs}
    proof_owner_statement_id = {
        proof.proof_id: proof.ownership.owner_statement_id
        for proof in proofs
        if proof.ownership.association_status == "associated"
        and proof.ownership.owner_statement_id is not None
    }
    target_by_statement_index = {
        index: target.target_id
        for index, target in enumerate(targets[: len(statements)])
    }
    object_target_offset = len(statements)
    mentions: list[TexReferenceMention] = []
    by_statement: dict[str, list[str]] = defaultdict(list)
    processed_proof_ids: set[str] = set()

    for row, statement in zip(rows, statements, strict=True):
        statement_reference_count = len(
            extract_references_from_text(
                str(row["statement"]), reference_policy=reference_policy
            )
        )
        row_proof_id: str | None = None
        row_proof_span = row.get("_proof_span")
        if isinstance(row_proof_span, tuple) and len(row_proof_span) == 2:
            for proof in proofs:
                if (
                    proof.span.source_file == statement.span.source_file
                    and proof.span.char_start == int(row_proof_span[0])
                    and (
                        proof.document_position.source_occurrence
                        if proof.document_position is not None
                        else 0
                    )
                    == (
                        statement.document_position.source_occurrence
                        if statement.document_position is not None
                        else 0
                    )
                ):
                    row_proof_id = proof.proof_id
                    processed_proof_ids.add(proof.proof_id)
                    break
        search_positions: dict[tuple[str, str], int] = {}
        for reference_index, payload in enumerate(row.get("references") or []):
            owner_kind = "statement"
            owner_id = statement.tex_id
            owner_span = statement.span
            if reference_index >= statement_reference_count and row_proof_id:
                owner_kind = "proof"
                owner_id = row_proof_id
                owner_span = proof_by_id[owner_id].span
            raw = str(payload.get("raw") or "")
            cursor_key = (owner_kind, owner_id)
            mention_span, next_cursor = _mention_span(
                source_text=source_texts[owner_span.source_file],
                owner_span=owner_span,
                raw_text=raw,
                search_start=search_positions.get(cursor_key, owner_span.char_start),
            )
            search_positions[cursor_key] = next_cursor
            target_ids: tuple[str, ...] = ()
            if payload.get("resolution_status") == "linked":
                collection = payload.get("target_collection")
                target_index = payload.get("target_index")
                if collection == "statements" and isinstance(target_index, int):
                    target_id = target_by_statement_index.get(target_index)
                    target_ids = (target_id,) if target_id else ()
                elif collection == "ref_objects" and isinstance(target_index, int):
                    absolute = object_target_offset + target_index
                    if 0 <= absolute < len(targets):
                        target_ids = (targets[absolute].target_id,)
            raw_status = str(payload.get("resolution_status") or "unlinked")
            resolution_status = (
                "ambiguous"
                if payload.get("orphan_reason") == "ambiguous"
                else "linked"
                if raw_status == "linked" and target_ids
                else "unlinked"
            )
            labels = tuple(
                str(value)
                for value in (
                    payload.get("labels")
                    or payload.get("_equation_labels")
                    or (
                        [payload.get("label") or payload.get("_ref_label")]
                        if payload.get("label") or payload.get("_ref_label")
                        else []
                    )
                )
            )
            mention_id = f"tex-mention-{len(mentions)}"
            owner_position = (
                proof_by_id[owner_id].document_position
                if owner_kind == "proof"
                else statement.document_position
            ) or TexDocumentPosition(statement.source_order, owner_span.char_start)
            mentions.append(
                TexReferenceMention(
                    mention_id=mention_id,
                    owner_kind=owner_kind,  # type: ignore[arg-type]
                    owner_id=owner_id,
                    raw_tex=raw,
                    command=str(
                        payload.get("command") or payload.get("kind") or "text"
                    ),
                    labels=labels,
                    span=mention_span,
                    resolution_status=resolution_status,
                    target_ids=target_ids,
                    document_position=_mention_document_position(
                        graph,
                        mention_span,
                        owner_position,
                    ),
                    legacy_payload=dict(payload),
                )
            )
            graph_owner_id = (
                proof_owner_statement_id.get(owner_id)
                if owner_kind == "proof"
                else statement.tex_id
            )
            if graph_owner_id is not None:
                by_statement[graph_owner_id].append(mention_id)

    # Delayed/unassociated proof candidates are not part of legacy statement
    # linking. Retain their mentions and resolve only exact singleton labels.
    statement_by_label = _owner_label_index(statements)
    for proof in proofs:
        if proof.proof_id in processed_proof_ids:
            continue
        cursor = proof.span.char_start
        for payload in extract_references_from_text(
            proof.raw_tex, reference_policy=reference_policy
        ):
            raw = str(payload.get("raw") or "")
            span, cursor = _mention_span(
                source_text=source_texts[proof.span.source_file],
                owner_span=proof.span,
                raw_text=raw,
                search_start=cursor,
            )
            raw_label = (
                payload.get("label")
                or payload.get("_label")
                or payload.get("_ref_label")
            )
            label = normalize_reference_label_canonical(
                str(raw_label) if raw_label else None
            )
            candidates = statement_by_label.get(label or "", [])
            target_ids = tuple(
                f"tex-target-statement-{statements.index(candidate)}"
                for candidate in candidates
            )
            status = (
                "linked"
                if len(target_ids) == 1
                else "ambiguous"
                if len(target_ids) > 1
                else "unlinked"
            )
            mentions.append(
                TexReferenceMention(
                    mention_id=f"tex-mention-{len(mentions)}",
                    owner_kind="proof",
                    owner_id=proof.proof_id,
                    raw_tex=raw,
                    command=str(
                        payload.get("command") or payload.get("kind") or "text"
                    ),
                    labels=(str(raw_label),) if raw_label else (),
                    span=span,
                    resolution_status=status,
                    target_ids=target_ids,
                    document_position=_mention_document_position(
                        graph,
                        span,
                        proof.document_position
                        or TexDocumentPosition(
                            proof.source_order, proof.span.char_start
                        ),
                    ),
                    legacy_payload=dict(payload),
                )
            )
            owner_statement_id = proof_owner_statement_id.get(proof.proof_id)
            if owner_statement_id is not None:
                by_statement[owner_statement_id].append(mentions[-1].mention_id)

    enriched_statements = tuple(
        replace(
            statement,
            reference_mention_ids=tuple(by_statement[statement.tex_id]),
        )
        for statement in statements
    )
    mentions.sort(
        key=lambda mention: (
            mention.document_position is None,
            mention.document_position or TexDocumentPosition(0, 0),
            mention.mention_id,
        )
    )
    return tuple(mentions), enriched_statements


def _unavailable_result(
    diagnostics: tuple[TexSourceDiagnostic, ...],
    *,
    status: str = "unavailable",
) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=TEX_EXTRACTION_SCHEMA_VERSION,
        status=status,  # type: ignore[arg-type]
        selected_root=None,
        reachable_files=(),
        alternative_roots=(),
        source_tree_hash=None,
        statements=(),
        proof_candidates=(),
        reference_mentions=(),
        reference_targets=(),
        aux=AuxCompilationResult(),
        diagnostics=diagnostics,
    )


def extract_tex_directory(
    source_root: Path,
    *,
    aux_compiler: AuxCompiler | None = None,
    reference_policy: ReferencePolicy | None = None,
) -> TexExtractionResult:
    """Extract typed statements and reference evidence from one explicit tree."""

    graph = select_source_graph(source_root)
    if graph is None:
        return _unavailable_result(
            (
                TexSourceDiagnostic(
                    code="tex_source_missing",
                    message="source tree contains no readable TeX files",
                ),
            )
        )
    diagnostics = list(graph.diagnostics)
    source_texts: dict[str, str] = {}
    for relative in graph.reachable_files:
        try:
            source_texts[relative] = (source_root / relative).read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError as exc:
            diagnostics.append(
                TexSourceDiagnostic(
                    code="tex_source_read_failed",
                    message=f"reachable TeX source could not be read: {exc.__class__.__name__}",
                    severity="error",
                    source_file=relative,
                )
            )

    statement_env_names, statement_env_to_type = discover_statement_environments(
        source_texts
    )
    normalized_sources: dict[str, NormalizedLatexSource] = {}
    normalized_texts: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for relative in graph.reachable_files:
        raw_text = source_texts.get(relative)
        if raw_text is None:
            continue
        normalized_source = normalize_latex_structure_aliases_with_map(
            raw_text, statement_env_names
        )
        normalized_sources[relative] = normalized_source
        normalized_texts[relative] = normalized_source.text
        rows.extend(
            parse_statements(
                raw_text,
                source_root / relative,
                normalized_content=normalized_source.text,
                normalized_to_raw=normalized_source.raw_boundaries,
                source_file_rel=relative,
                statement_env_names=statement_env_names,
                statement_env_to_type=statement_env_to_type,
            )
        )
    rows = _expand_statement_rows(
        rows,
        graph=graph,
        copied_sources=_copied_source_paths(source_texts, graph.reachable_files),
    )
    for index, row in enumerate(rows):
        row["index"] = index

    aux = AuxCompilationResult()
    root_fallback = any(item.code == "root_fallback" for item in graph.diagnostics)
    if aux_compiler is not None and root_fallback:
        aux = AuxCompilationResult(
            status="unavailable",
            diagnostics=(
                TexSourceDiagnostic(
                    code="aux_compilation_skipped_root_fallback",
                    message=(
                        "AUX compilation was skipped because no document root "
                        "could be identified"
                    ),
                ),
            ),
        )
    elif aux_compiler is not None:
        try:
            aux = aux_compiler(source_root, graph.selected_root)
        except Exception as exc:
            aux = AuxCompilationResult(
                status="failed",
                had_errors=True,
                diagnostics=(
                    TexSourceDiagnostic(
                        code="aux_compiler_contract_failure",
                        message=f"AUX compiler adapter failed: {exc.__class__.__name__}",
                    ),
                ),
            )
    statements, _ = _statement_contracts(rows, source_texts, aux)
    proofs, _ = _proof_contracts(
        rows=rows,
        statements=statements,
        source_texts=source_texts,
        normalized_sources=normalized_sources,
        graph=graph,
        statement_env_names=statement_env_names,
    )
    statements = _apply_proof_ids(statements, proofs)

    blocked_spans = _collect_blocked_spans(rows)
    equation_candidates: list[dict[str, Any]] = []
    for relative, content in normalized_texts.items():
        equation_candidates.extend(
            extract_equation_candidates(
                content,
                source_file=Path(relative).name,
                source_file_rel=relative,
                blocked_spans=blocked_spans.get(relative, []),
                aux_label_to_number=dict(aux.label_to_display_number),
                raw_tex_content=source_texts[relative],
                normalized_to_raw=normalized_sources[relative].raw_boundaries,
            )
        )
    bibliography_registry = extract_bibliography_registry(
        source_root,
        source_texts,
        dict(aux.bibliography_key_to_marker),
    )
    effective_policy = reference_policy or ReferencePolicy()
    linked_targets: list[LinkingReferenceTarget] = []
    ref_objects = link_references(
        rows,
        equation_candidates=equation_candidates,
        bibliography_registry=bibliography_registry,
        non_math_label_scopes=collect_non_math_label_scopes(source_texts),
        non_math_label_objects=collect_non_math_label_objects(source_texts),
        global_label_index=build_global_label_index(source_texts),
        aux_label_to_number=dict(aux.label_to_display_number),
        aux_bib_key_to_marker=dict(aux.bibliography_key_to_marker),
        aux_compile_available=aux.status == "available" or aux.mappings_available,
        reference_policy=effective_policy,
        linked_targets=linked_targets,
    )
    targets = _typed_targets(
        statements=statements,
        ref_objects=ref_objects,
        linked_targets=linked_targets,
        source_texts=source_texts,
        graph=graph,
    )
    mentions, statements = _reference_contracts(
        rows=rows,
        statements=statements,
        proofs=proofs,
        targets=targets,
        source_texts=source_texts,
        reference_policy=effective_policy,
        graph=graph,
    )
    status = (
        "partial"
        if any(item.severity == "error" for item in diagnostics)
        else "available"
    )
    return TexExtractionResult(
        schema_version=TEX_EXTRACTION_SCHEMA_VERSION,
        status=status,
        selected_root=graph.selected_root,
        reachable_files=graph.reachable_files,
        alternative_roots=graph.alternative_roots,
        source_tree_hash=graph.source_tree_hash,
        statements=statements,
        proof_candidates=proofs,
        reference_mentions=mentions,
        reference_targets=targets,
        aux=aux,
        diagnostics=tuple([*diagnostics, *aux.diagnostics]),
    )


def extract_tex_source(
    archive_path: Path,
    workspace: Path,
    *,
    limits: ArchiveLimits | None = None,
    aux_compiler: AuxCompiler | None = None,
    reference_policy: ReferencePolicy | None = None,
) -> TexExtractionResult:
    """Materialize one source payload and extract a typed result."""

    source_root = workspace / "source"
    materialized = materialize_source_archive(
        archive_path,
        source_root,
        limits=limits,
    )
    if not materialized.available or materialized.source_root is None:
        return _unavailable_result(
            materialized.diagnostics,
            status="invalid" if materialized.status == "invalid" else "unavailable",
        )
    return extract_tex_directory(
        materialized.source_root,
        aux_compiler=aux_compiler,
        reference_policy=reference_policy,
    )


def legacy_payload_from_result(
    result: TexExtractionResult,
    *,
    paper_id: str,
) -> dict[str, Any]:
    """Project the typed result into the historical statements.json schema."""

    proof_by_id = {proof.proof_id: proof for proof in result.proof_candidates}
    mention_by_id = {
        mention.mention_id: mention for mention in result.reference_mentions
    }
    statements: list[dict[str, Any]] = []
    statement_position = {
        statement.tex_id: index for index, statement in enumerate(result.statements)
    }
    target_position = {
        target.target_id: index for index, target in enumerate(result.reference_targets)
    }
    for index, statement in enumerate(result.statements):
        references: list[dict[str, Any]] = []
        for mention_id in statement.reference_mention_ids:
            mention = mention_by_id[mention_id]
            payload = dict(mention.legacy_payload)
            if mention.target_ids and mention.resolution_status == "linked":
                target_position_index = target_position[mention.target_ids[0]]
                target = result.reference_targets[target_position_index]
                if target.target_kind == "statement" and target.statement_id:
                    payload["target_collection"] = "statements"
                    payload["target_index"] = statement_position[target.statement_id]
            references.append(payload)
        proof = next(
            (
                proof_by_id[proof_id].raw_tex
                for proof_id in statement.proof_candidate_ids
                if proof_id in proof_by_id
            ),
            None,
        )
        statements.append(
            {
                "index": index,
                "type": statement.canonical_type,
                "label": statement.latex_label,
                "display_number": statement.display_number,
                "statement": statement.raw_tex,
                "proof": proof,
                "source_file": Path(statement.span.source_file).name,
                "source_file_rel": statement.span.source_file,
                "line_number": (
                    statement.environment_span.line_start
                    if statement.environment_span is not None
                    else statement.span.line_start
                ),
                "references": references,
            }
        )
    ref_objects: list[dict[str, Any]] = []
    for target in result.reference_targets[len(result.statements) :]:
        payload = dict(target.legacy_payload)
        payload["index"] = len(ref_objects)
        if not target.legacy_payload:
            payload.update(
                {
                    "object_type": target.target_kind,
                    "latex_label": target.latex_label,
                    "display_number": target.display_number,
                    "bib_key": target.bibliography_key,
                    "citation_marker": target.citation_marker,
                }
            )
        ref_objects.append(payload)
    return {
        "schema_version": result.schema_version,
        "paper_id": paper_id,
        "selected_root": result.selected_root,
        "source_files": [Path(path).name for path in result.reachable_files],
        "source_files_rel": list(result.reachable_files),
        "statements": statements,
        "ref_objects": ref_objects,
        "aux_compile": {
            "available": result.aux.mappings_available,
            "status": result.aux.status,
            "had_errors": result.aux.had_errors,
            **dict(result.aux.metadata),
        },
    }


def cleanup_materialized_source(workspace: Path) -> None:
    """Remove an adapter-owned materialization workspace."""

    if workspace.exists():
        shutil.rmtree(workspace)


__all__ = [
    "TEX_EXTRACTION_SCHEMA_VERSION",
    "cleanup_materialized_source",
    "extract_tex_directory",
    "extract_tex_source",
    "legacy_payload_from_result",
]
