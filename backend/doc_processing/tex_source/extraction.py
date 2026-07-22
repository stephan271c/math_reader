"""Production-neutral orchestration for deterministic TeX statement extraction."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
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
from .latex_parser.reference_linking import build_tex_reference_target_index
from .latex_parser.statement_extraction import _collect_blocked_spans, parse_statements
from .latex_utils.references.bibliography import extract_bibliography_registry
from .latex_utils.references.mentions import extract_reference_mentions_from_text
from .latex_utils.statements.aliases import (
    NormalizedLatexSource,
    normalize_latex_structure_aliases_with_map,
)
from .latex_utils.statements.context import line_number_from_pos, line_positions
from .latex_utils.statements.discovery import discover_statement_environments
from .latex_utils.syntax.environments import scan_latex_document
from .reference_linking.contracts import (
    ReferenceResolutionResult,
    ReferenceTarget as LinkingReferenceTarget,
)
from .reference_linking.mention_contracts import ReferenceMention
from .reference_linking.mention_resolver import (
    ReferenceResolutionPolicy,
    resolve_reference_mention,
)
from .reference_linking.target_index import ReferenceTargetIndex
from .source_graph import select_source_graph


TEX_EXTRACTION_SCHEMA_VERSION = 1
_MAX_DIAGNOSTICS = 100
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


def _bounded_diagnostics(
    diagnostics: tuple[TexSourceDiagnostic, ...] | list[TexSourceDiagnostic],
) -> tuple[TexSourceDiagnostic, ...]:
    if len(diagnostics) <= _MAX_DIAGNOSTICS:
        return tuple(diagnostics)
    omitted = len(diagnostics) - (_MAX_DIAGNOSTICS - 1)
    return (
        *diagnostics[: _MAX_DIAGNOSTICS - 1],
        TexSourceDiagnostic(
            code="diagnostics_truncated",
            message=f"{omitted} additional extraction diagnostics were omitted",
        ),
    )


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
) -> list[dict[str, Any]]:
    expanded: list[dict[str, Any]] = []
    for row in rows:
        source_file = str(row["source_file_rel"])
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


@dataclass(frozen=True, slots=True)
class _ResolvedOwnerMention:
    owner_kind: str
    owner_id: str
    owner_span: TexSourceSpan
    owner_position: TexDocumentPosition
    mention: ReferenceMention
    resolution: ReferenceResolutionResult
    target_key: tuple[Any, ...] | None


def _linking_target_key(target: LinkingReferenceTarget) -> tuple[Any, ...] | None:
    """Return semantic identity without projecting a legacy ref-object."""
    if target.target_kind == "statement":
        return None
    entry = target.payload.get("entry")
    if target.target_kind == "bibliography" and isinstance(entry, Mapping):
        return (
            "bibliography",
            str(entry.get("bib_key") or target.label or ""),
            str(entry.get("source_file_rel") or entry.get("source_file") or ""),
            entry.get("char_start"),
            entry.get("char_end"),
        )
    candidate = target.payload.get("candidate")
    candidate = candidate if isinstance(candidate, Mapping) else {}
    return (
        target.target_kind,
        str(candidate.get("object_type") or ""),
        target.label or str(candidate.get("latex_label") or ""),
        target.locator or "",
        str(candidate.get("source_file_rel") or candidate.get("source_file") or ""),
        candidate.get("line_number"),
        candidate.get("char_start"),
        candidate.get("char_end"),
    )


def _canonical_nonstatement_targets(
    target_index: ReferenceTargetIndex,
) -> dict[tuple[Any, ...], LinkingReferenceTarget]:
    """Collect discovered targets independently of whether a mention links."""
    candidates: list[LinkingReferenceTarget] = []
    for lookup in (
        target_index.by_equation_label,
        target_index.by_equation_number,
        target_index.equation_by_label,
        target_index.equation_by_number,
        target_index.non_math_objects_by_label,
    ):
        for values in lookup.values():
            candidates.extend(values)
    classified_labels = {
        *target_index.by_label,
        *target_index.by_equation_label,
        *target_index.equation_by_label,
        *target_index.non_math_objects_by_label,
    }
    for label, values in target_index.label_objects_by_label.items():
        if label not in classified_labels:
            candidates.extend(values)
    for values in target_index.bibliography_by_key.values():
        candidates.extend(values)
    candidates.extend(target_index.aux_bibliography_by_key.values())
    targets: dict[tuple[Any, ...], LinkingReferenceTarget] = {}
    for target in candidates:
        key = _linking_target_key(target)
        if key is not None:
            targets.setdefault(key, target)
    return targets


def _resolve_owner_mentions(
    *,
    statements: tuple[TexStatement, ...],
    proofs: tuple[TexProofCandidate, ...],
    target_index: ReferenceTargetIndex,
    reference_policy: ReferencePolicy,
    aux_compile_available: bool,
) -> tuple[
    tuple[_ResolvedOwnerMention, ...],
    tuple[LinkingReferenceTarget, ...],
]:
    """Parse and resolve every statement/proof with one target index."""
    resolution_policy = ReferenceResolutionPolicy(
        reference_scope=reference_policy.reference_scope,
        aux_compile_available=aux_compile_available,
        allow_non_math_targets=reference_policy.reference_scope != "math",
    )
    linked_targets = _canonical_nonstatement_targets(target_index)
    owners: list[tuple[str, str, str, TexSourceSpan, TexDocumentPosition]] = []
    owners.extend(
        (
            "statement",
            statement.tex_id,
            statement.raw_tex,
            statement.span,
            statement.document_position
            or TexDocumentPosition(statement.source_order, statement.span.char_start),
        )
        for statement in statements
    )
    owners.extend(
        (
            "proof",
            proof.proof_id,
            proof.raw_tex,
            proof.span,
            proof.document_position
            or TexDocumentPosition(proof.source_order, proof.span.char_start),
        )
        for proof in proofs
    )
    owners.sort(key=lambda item: (item[4], item[0], item[1]))

    resolved: list[_ResolvedOwnerMention] = []
    for owner_kind, owner_id, raw_tex, owner_span, owner_position in owners:
        for mention in extract_reference_mentions_from_text(
            raw_tex,
            reference_policy=reference_policy,
        ):
            if mention.char_start is None or mention.char_end is None:
                raise ValueError("reference parser did not provide a raw source span")
            if raw_tex[mention.char_start : mention.char_end] != mention.raw_text:
                raise ValueError("reference parser emitted an invalid raw source span")
            resolution = resolve_reference_mention(
                mention,
                target_index,
                policy=resolution_policy,
            )
            target_key: tuple[Any, ...] | None = None
            if resolution.status == "linked" and resolution.target is not None:
                target_key = _linking_target_key(resolution.target)
                if target_key is not None:
                    linked_targets.setdefault(target_key, resolution.target)
            if (
                reference_policy.suppress_low_confidence_textual_unlinked
                and mention.metadata.get("_textual_absolute")
                and resolution.status != "linked"
                and mention.confidence_tier == "low"
            ):
                continue
            resolved.append(
                _ResolvedOwnerMention(
                    owner_kind=owner_kind,
                    owner_id=owner_id,
                    owner_span=owner_span,
                    owner_position=owner_position,
                    mention=mention,
                    resolution=resolution,
                    target_key=target_key,
                )
            )
    return tuple(resolved), tuple(linked_targets.values())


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
    linked_targets: tuple[LinkingReferenceTarget, ...],
    source_texts: Mapping[str, str],
    graph: SourceGraph,
) -> tuple[
    tuple[TexReferenceTarget, ...],
    dict[tuple[Any, ...], tuple[str, ...]],
]:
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
    object_target_ids: dict[tuple[Any, ...], tuple[str, ...]] = {}
    for index, linked_target in enumerate(linked_targets):
        target_key = _linking_target_key(linked_target)
        if target_key is None:
            continue
        entry = linked_target.payload.get("entry")
        entry = entry if isinstance(entry, Mapping) else {}
        candidate = linked_target.payload.get("candidate")
        candidate = candidate if isinstance(candidate, Mapping) else {}
        positioned_payload = (
            entry if linked_target.target_kind == "bibliography" else candidate
        )
        raw_kind = (
            "bibliography"
            if linked_target.target_kind == "bibliography"
            else str(candidate.get("object_type") or linked_target.target_kind)
        )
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
            str(entry.get("source_file_rel") or candidate.get("source_file_rel"))
            if entry.get("source_file_rel") or candidate.get("source_file_rel")
            else None
        )
        span: TexSourceSpan | None = None
        positions: list[TexDocumentPosition | None] = [None]
        if (
            source_file_rel is not None
            and source_file_rel in source_texts
            and isinstance(positioned_payload.get("char_start"), int)
            and isinstance(positioned_payload.get("char_end"), int)
        ):
            span = _source_span(
                source_file_rel,
                source_texts[source_file_rel],
                int(positioned_payload["char_start"]),
                int(positioned_payload["char_end"]),
            )
            expanded_positions = _positions_for_raw_offset(
                graph, source_file_rel, span.char_start
            )
            positions = list(expanded_positions) or [None]
        elif linked_target.statement_index is not None:
            containing_statement = statements[linked_target.statement_index]
            positions = [containing_statement.document_position]
        target_ids: list[str] = []
        for occurrence_index, document_position in enumerate(positions):
            target_id = (
                f"tex-target-object-{index}"
                if len(positions) == 1
                else f"tex-target-object-{index}-occurrence-{occurrence_index}"
            )
            target_ids.append(target_id)
            targets.append(
                TexReferenceTarget(
                    target_id=target_id,
                    target_kind=kind,  # type: ignore[arg-type]
                    latex_label=(
                        linked_target.label or str(candidate.get("latex_label"))
                        if linked_target.label or candidate.get("latex_label")
                        else None
                    ),
                    display_number=(
                        linked_target.locator
                        if linked_target.target_kind == "equation"
                        and linked_target.locator
                        else None
                    ),
                    statement_id=(
                        statement_id_by_index.get(linked_target.statement_index)
                        if linked_target.statement_index is not None
                        else None
                    ),
                    bibliography_key=(
                        str(entry["bib_key"]) if entry.get("bib_key") else None
                    ),
                    citation_marker=(
                        str(entry["citation_marker"])
                        if entry.get("citation_marker")
                        else None
                    ),
                    raw_tex=(
                        source_texts[source_file_rel][span.char_start : span.char_end]
                        if span is not None and source_file_rel is not None
                        else str(entry["entry_text"])
                        if entry.get("entry_text")
                        else None
                    ),
                    span=span,
                    document_position=document_position,
                    provenance=(
                        str(
                            entry.get("provenance")
                            or linked_target.payload.get("provenance")
                            or "source_registry"
                        )
                    ),
                    source_file_rel=source_file_rel,
                    line_number=(
                        int(candidate["line_number"])
                        if isinstance(candidate.get("line_number"), int)
                        else None
                    ),
                    line_context=(
                        dict(candidate["line_context"])
                        if isinstance(candidate.get("line_context"), Mapping)
                        else None
                    ),
                    content_excerpt=(
                        str(candidate["content_excerpt"])
                        if candidate.get("content_excerpt") is not None
                        else None
                    ),
                )
            )
        object_target_ids[target_key] = tuple(target_ids)
    targets.sort(
        key=lambda target: (
            target.document_position is None,
            target.document_position or TexDocumentPosition(0, 0),
            target.target_kind != "statement",
            target.target_id,
        )
    )
    return tuple(targets), object_target_ids


def _reference_contracts(
    *,
    statements: tuple[TexStatement, ...],
    proofs: tuple[TexProofCandidate, ...],
    targets: tuple[TexReferenceTarget, ...],
    object_target_ids: Mapping[tuple[Any, ...], tuple[str, ...]],
    resolved_mentions: tuple[_ResolvedOwnerMention, ...],
    source_texts: Mapping[str, str],
    graph: SourceGraph,
) -> tuple[tuple[TexReferenceMention, ...], tuple[TexStatement, ...]]:
    proof_owner_statement_id = {
        proof.proof_id: proof.ownership.owner_statement_id
        for proof in proofs
        if proof.ownership.association_status == "associated"
        and proof.ownership.owner_statement_id is not None
    }
    target_by_statement_index = {
        index: f"tex-target-statement-{index}" for index in range(len(statements))
    }
    target_by_id = {target.target_id: target for target in targets}
    mentions: list[TexReferenceMention] = []
    by_statement: dict[str, list[str]] = defaultdict(list)
    for fact in resolved_mentions:
        parsed = fact.mention
        local_start = parsed.char_start
        local_end = parsed.char_end
        if local_start is None or local_end is None:
            raise ValueError("reference parser did not provide a raw source span")
        span = _source_span(
            fact.owner_span.source_file,
            source_texts[fact.owner_span.source_file],
            fact.owner_span.char_start + local_start,
            fact.owner_span.char_start + local_end,
        )
        target_ids: tuple[str, ...] = ()
        linked_target = fact.resolution.target
        if fact.resolution.status == "linked" and linked_target is not None:
            if linked_target.target_kind == "statement":
                target_id = target_by_statement_index.get(
                    linked_target.statement_index
                    if linked_target.statement_index is not None
                    else -1
                )
                target_ids = (target_id,) if target_id else ()
            else:
                candidate_ids = object_target_ids.get(fact.target_key or (), ())
                matching_occurrence = [
                    target_id
                    for target_id in candidate_ids
                    if (
                        (target := target_by_id[target_id]).span is not None
                        and target.span.source_file == fact.owner_span.source_file
                        and target.document_position is not None
                        and target.document_position.source_occurrence
                        == fact.owner_position.source_occurrence
                    )
                ]
                if matching_occurrence:
                    target_ids = (matching_occurrence[0],)
                elif candidate_ids:
                    positioned = [
                        target_by_id[target_id]
                        for target_id in candidate_ids
                        if target_by_id[target_id].document_position is not None
                    ]
                    preceding = [
                        target
                        for target in positioned
                        if target.document_position <= fact.owner_position  # type: ignore[operator]
                    ]
                    chosen = (
                        preceding[-1]
                        if preceding
                        else positioned[0]
                        if positioned
                        else None
                    )
                    target_ids = (
                        (chosen.target_id,)
                        if chosen is not None
                        else (candidate_ids[0],)
                    )
        status = (
            "ambiguous"
            if fact.resolution.reason == "ambiguous"
            else "linked"
            if fact.resolution.status == "linked" and target_ids
            else "out_of_scope"
            if fact.resolution.status == "out_of_scope"
            else "unlinked"
        )
        labels = (
            (parsed.label,)
            if parsed.label
            else parsed.equation_labels
            or parsed.citation_items
            or ((parsed.locator,) if parsed.locator else ())
        )
        mention_id = f"tex-mention-{len(mentions)}"
        mentions.append(
            TexReferenceMention(
                mention_id=mention_id,
                owner_kind=fact.owner_kind,  # type: ignore[arg-type]
                owner_id=fact.owner_id,
                raw_tex=parsed.raw_text,
                command=parsed.command
                or ("cite" if parsed.citation_items else parsed.kind),
                labels=labels,
                span=span,
                resolution_status=status,
                target_ids=target_ids,
                document_position=_mention_document_position(
                    graph,
                    span,
                    fact.owner_position,
                ),
                kind=parsed.kind,
                ref_type=parsed.ref_type,
                locator=parsed.locator,
                citation=parsed.citation,
                citation_items=parsed.citation_items,
                equation_labels=parsed.equation_labels,
                confidence_tier=parsed.confidence_tier,
                candidate_count=fact.resolution.candidate_count,
                resolution_reason=fact.resolution.reason,
                scope_reason=(
                    str(fact.resolution.metadata["scope_reason"])
                    if fact.resolution.metadata.get("scope_reason") is not None
                    else None
                ),
                citation_statement_name=(
                    str(parsed.metadata["citation_statement_name"])
                    if parsed.metadata.get("citation_statement_name") is not None
                    else None
                ),
            )
        )
        graph_owner_id = (
            proof_owner_statement_id.get(fact.owner_id)
            if fact.owner_kind == "proof"
            else fact.owner_id
        )
        if graph_owner_id is not None:
            by_statement[graph_owner_id].append(mention_id)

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
        diagnostics=_bounded_diagnostics(diagnostics),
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
    target_index = build_tex_reference_target_index(
        rows,
        equation_candidates=equation_candidates,
        bibliography_registry=bibliography_registry,
        non_math_label_scopes=collect_non_math_label_scopes(source_texts),
        non_math_label_objects=collect_non_math_label_objects(source_texts),
        global_label_index=build_global_label_index(source_texts),
        aux_label_to_number=dict(aux.label_to_display_number),
        aux_bib_key_to_marker=dict(aux.bibliography_key_to_marker),
    )
    resolved_mentions, linked_targets = _resolve_owner_mentions(
        statements=statements,
        proofs=proofs,
        target_index=target_index,
        reference_policy=effective_policy,
        aux_compile_available=aux.status == "available" or aux.mappings_available,
    )
    targets, object_target_ids = _typed_targets(
        statements=statements,
        linked_targets=linked_targets,
        source_texts=source_texts,
        graph=graph,
    )
    mentions, statements = _reference_contracts(
        statements=statements,
        proofs=proofs,
        targets=targets,
        object_target_ids=object_target_ids,
        resolved_mentions=resolved_mentions,
        source_texts=source_texts,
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
        diagnostics=_bounded_diagnostics([*diagnostics, *aux.diagnostics]),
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


def cleanup_materialized_source(workspace: Path) -> None:
    """Remove an adapter-owned materialization workspace."""

    if workspace.exists():
        shutil.rmtree(workspace)


__all__ = [
    "TEX_EXTRACTION_SCHEMA_VERSION",
    "cleanup_materialized_source",
    "extract_tex_directory",
    "extract_tex_source",
]
