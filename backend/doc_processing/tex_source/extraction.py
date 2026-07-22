"""Production-neutral orchestration for deterministic TeX statement extraction."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
import re
import shutil
from typing import Any, cast

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)
from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.policy import ReferencePolicy
from .archive import materialize_source_archive
from .contracts import (
    ArchiveLimits,
    AuxCompilationResult,
    AuxCompiler,
    ProofOwnershipEvidence,
    ReferenceOwnerKind,
    ReferenceResolutionStatus,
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
from .latex_parser.statement_extraction import (
    ParsedStatementFact,
    _collect_blocked_spans,
    parse_statement_facts,
)
from .latex_utils.references.bibliography import extract_bibliography_registry
from .latex_utils.references.mentions import extract_reference_mentions_from_text
from .latex_utils.statements.aliases import (
    NormalizedLatexSource,
    normalize_latex_structure_aliases_with_map,
)
from .latex_utils.statements.context import line_number_from_pos, line_positions
from .latex_utils.statements.discovery import discover_statement_environments
from .latex_utils.syntax.environments import scan_latex_document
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
_OWNER_TYPE_PATTERN = (
    r"theorem|lemma|proposition|corollary|definition|notation|assumption|"
    r"algorithm|example|exercise|problem|remark|observation|conjecture|claim"
)
_OWNER_TYPE_REF_RE = re.compile(
    rf"\b(?P<type>{_OWNER_TYPE_PATTERN})\s*[~ ]*"
    r"\\(?:ref|autoref|cref|Cref)\*?\s*\{",
    re.I,
)
_VISIBLE_OWNER_RE = re.compile(
    rf"\b(?P<type>{_OWNER_TYPE_PATTERN})\s*[~ ]+"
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
    facts: list[ParsedStatementFact],
    *,
    graph: SourceGraph,
) -> list[ParsedStatementFact]:
    expanded: list[ParsedStatementFact] = []
    for fact in facts:
        for position in _positions_for_raw_offset(
            graph, fact.source_file_rel, fact.statement_span[0]
        ):
            expanded.append(replace(fact, document_position=position))
    expanded.sort(key=lambda fact: cast(TexDocumentPosition, fact.document_position))
    return expanded


def _display_number(
    latex_label: str | None,
    aux: AuxCompilationResult,
) -> str | None:
    normalized = normalize_reference_label_canonical(latex_label)
    if normalized is None:
        return None
    return aux.label_to_display_number.get(normalized)


def _canonical_statements(
    facts: list[ParsedStatementFact],
    source_texts: Mapping[str, str],
    aux: AuxCompilationResult,
) -> tuple[TexStatement, ...]:
    statements: list[TexStatement] = []
    for index, fact in enumerate(facts):
        source_file = fact.source_file_rel
        raw_span = fact.statement_span
        tex_id = f"tex-statement-{index}"
        span = _source_span(
            source_file,
            source_texts[source_file],
            int(raw_span[0]),
            int(raw_span[1]),
        )
        raw_tex = source_texts[source_file][span.char_start : span.char_end]
        if raw_tex != fact.statement:
            raise ValueError("statement text does not match its raw source span")
        document_position = fact.document_position
        if document_position is None:
            raise ValueError("parsed TeX statement is missing document order")
        statements.append(
            TexStatement(
                tex_id=tex_id,
                canonical_type=fact.canonical_type,
                environment_name=fact.environment_name,
                latex_label=fact.latex_label,
                display_number=_display_number(fact.latex_label, aux),
                raw_tex=raw_tex,
                span=span,
                source_order=index,
                document_position=document_position,
                environment_span=(
                    _source_span(
                        source_file,
                        source_texts[source_file],
                        fact.environment_span[0],
                        fact.environment_span[1],
                    )
                ),
            )
        )
    return tuple(statements)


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
        requested_type_match = _OWNER_TYPE_REF_RE.search(title)
        requested_type = (
            requested_type_match.group("type").casefold()
            if requested_type_match is not None
            else None
        )
        unresolved_label = False
        for raw_label in explicit.group(1).split(","):
            label = normalize_reference_label_canonical(raw_label)
            if label:
                matches = label_index.get(label, ())
                unresolved_label = unresolved_label or not matches
                candidates.extend(matches)
            else:
                unresolved_label = True
        candidates = list(dict.fromkeys(candidates))
        compatible_types = (
            {requested_type, "claim"}
            if requested_type == "theorem"
            else {requested_type}
            if requested_type is not None
            else set()
        )
        if unresolved_label or (
            requested_type is not None
            and any(
                candidate.canonical_type.casefold() not in compatible_types
                for candidate in candidates
            )
        ):
            return ProofOwnershipEvidence(
                association_status="ambiguous",
                association_method="explicit_title_reference",
                raw_owner_reference=raw_reference,
                candidate_owner_ids=tuple(item.tex_id for item in candidates),
            )
    else:
        visible = _VISIBLE_OWNER_RE.search(title)
        if visible is not None:
            raw_reference = visible.group(0)
            number = normalize_reference_label_canonical(visible.group("number"))
            if number:
                owner_type = visible.group("type").casefold()
                candidates.extend(
                    statement
                    for statement in number_index.get(number, ())
                    if statement.canonical_type.casefold() == owner_type
                )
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
    facts: list[ParsedStatementFact],
    statements: tuple[TexStatement, ...],
    source_texts: Mapping[str, str],
    normalized_sources: Mapping[str, NormalizedLatexSource],
    graph: SourceGraph,
    statement_env_names: list[str],
) -> tuple[tuple[TexProofCandidate, ...], dict[tuple[str, int, int], str]]:
    structural_owners: dict[tuple[str, int, int, int], TexStatement] = {}
    for fact, statement in zip(facts, statements, strict=True):
        if fact.proof_span is not None:
            structural_owners[
                (
                    statement.span.source_file,
                    fact.proof_span[0],
                    fact.proof_span[1],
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
    for fact, statement in zip(facts, statements, strict=True):
        if fact.proof_span is not None and fact.proof:
            key = (statement.span.source_file, *fact.proof_span)
            discovered.setdefault(key, (fact.proof, None))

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
        if explicit_ownership.raw_owner_reference is not None:
            ownership = explicit_ownership
        elif structural_owner is not None:
            ownership = ProofOwnershipEvidence(
                association_status="associated",
                association_method="structural_adjacency",
                owner_statement_id=structural_owner.tex_id,
                structural_adjacency=True,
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


def _canonical_parser_targets(
    *,
    statements: tuple[TexStatement, ...],
    equation_candidates: list[dict[str, Any]],
    bibliography_registry: Mapping[str, Mapping[str, Any]],
    non_math_label_objects: Mapping[str, list[dict[str, Any]]],
    global_label_index: Mapping[str, list[dict[str, Any]]],
    aux_label_to_number: Mapping[str, str],
    aux_bib_key_to_marker: Mapping[str, str],
    source_texts: Mapping[str, str],
    graph: SourceGraph,
) -> tuple[
    tuple[TexReferenceTarget, ...],
    tuple[TexReferenceTarget, ...],
    tuple[TexReferenceTarget, ...],
    tuple[TexReferenceTarget, ...],
    tuple[TexReferenceTarget, ...],
]:
    """Cross parser-local candidate dictionaries into canonical targets once."""

    next_object_index = 0

    def targets_from_fact(
        fact: Mapping[str, Any],
        *,
        kind: str,
        latex_label: str | None = None,
        display_number: str | None = None,
        bibliography_key: str | None = None,
        citation_marker: str | None = None,
        provenance: str = "source_registry",
        semantic_id: str | None = None,
    ) -> list[TexReferenceTarget]:
        nonlocal next_object_index
        object_index = next_object_index
        next_object_index += 1
        canonical_semantic_id = semantic_id or f"tex-target-object-{object_index}"
        source_file_rel = (
            str(fact["source_file_rel"])
            if fact.get("source_file_rel") is not None
            else None
        )
        span: TexSourceSpan | None = None
        positions: list[TexDocumentPosition | None] = [None]
        if (
            source_file_rel is not None
            and source_file_rel in source_texts
            and isinstance(fact.get("char_start"), int)
            and not isinstance(fact.get("char_start"), bool)
            and isinstance(fact.get("char_end"), int)
            and not isinstance(fact.get("char_end"), bool)
        ):
            span = _source_span(
                source_file_rel,
                source_texts[source_file_rel],
                int(fact["char_start"]),
                int(fact["char_end"]),
            )
            positions = list(
                _positions_for_raw_offset(graph, source_file_rel, span.char_start)
            ) or [None]
        result: list[TexReferenceTarget] = []
        for occurrence, document_position in enumerate(positions):
            target_id = f"tex-target-object-{object_index}"
            if len(positions) > 1:
                target_id = f"{target_id}-occurrence-{occurrence}"
            result.append(
                TexReferenceTarget(
                    target_id=target_id,
                    target_kind=kind,  # type: ignore[arg-type]
                    semantic_id=canonical_semantic_id,
                    latex_label=latex_label,
                    display_number=display_number,
                    bibliography_key=bibliography_key,
                    citation_marker=citation_marker,
                    span=span,
                    raw_tex=(
                        source_texts[source_file_rel][span.char_start : span.char_end]
                        if span is not None and source_file_rel is not None
                        else str(fact["entry_text"])
                        if fact.get("entry_text") is not None
                        else None
                    ),
                    document_position=document_position,
                    provenance=provenance,
                    source_file_rel=source_file_rel,
                    line_number=(
                        int(fact["line_number"])
                        if isinstance(fact.get("line_number"), int)
                        and not isinstance(fact.get("line_number"), bool)
                        else None
                    ),
                    line_context=(
                        dict(fact["line_context"])
                        if isinstance(fact.get("line_context"), Mapping)
                        else None
                    ),
                    content_excerpt=(
                        str(fact["content_excerpt"])
                        if fact.get("content_excerpt") is not None
                        else None
                    ),
                )
            )
        return result

    equation_targets: list[TexReferenceTarget] = []
    equation_labels: set[str] = set()
    normalized_aux_labels = {
        normalized: str(number)
        for label, number in aux_label_to_number.items()
        if (normalized := normalize_reference_label_canonical(label))
    }
    for candidate_index, candidate in enumerate(equation_candidates):
        labels = [str(label) for label in candidate.get("latex_labels", ())]
        numbers = [str(number) for number in candidate.get("display_numbers", ())]
        semantic_id = f"tex-equation-{candidate_index}"
        claimed_numbers: set[str] = set()
        if labels:
            for label_index, label in enumerate(labels):
                equation_labels.add(label)
                display_number = normalized_aux_labels.get(
                    normalize_reference_label_canonical(label) or ""
                )
                if display_number is None and len(numbers) == len(labels):
                    display_number = numbers[label_index]
                elif display_number is None and len(numbers) == 1:
                    display_number = numbers[0]
                if display_number is not None:
                    claimed_numbers.add(display_number)
                equation_targets.extend(
                    targets_from_fact(
                        candidate,
                        kind="equation",
                        latex_label=label,
                        display_number=display_number,
                        semantic_id=semantic_id,
                    )
                )
        for number in numbers:
            if number in claimed_numbers:
                continue
            equation_targets.extend(
                targets_from_fact(
                    candidate,
                    kind="equation",
                    display_number=number,
                    semantic_id=semantic_id,
                )
            )

    non_math_targets: list[TexReferenceTarget] = []
    non_math_labels = set(non_math_label_objects)
    for label, candidates in non_math_label_objects.items():
        for candidate in candidates:
            raw_kind = str(candidate.get("object_type") or "non_math")
            kind = (
                raw_kind
                if raw_kind in {"figure", "table", "section", "item"}
                else "non_math"
            )
            non_math_targets.extend(
                targets_from_fact(candidate, kind=kind, latex_label=label)
            )

    statement_labels = {
        normalized
        for statement in statements
        if (normalized := normalize_reference_label_canonical(statement.latex_label))
    }
    statement_labels.update(
        normalized
        for statement in statements
        for raw_label in LABEL_RE.findall(statement.raw_tex)
        if (normalized := normalize_reference_label_canonical(raw_label))
    )
    classified_labels = statement_labels | equation_labels | non_math_labels
    label_targets: list[TexReferenceTarget] = []
    for label, candidates in global_label_index.items():
        if label in classified_labels:
            continue
        for candidate in candidates:
            label_targets.extend(
                targets_from_fact(candidate, kind="label", latex_label=label)
            )

    candidate_registry = getattr(bibliography_registry, "candidates_by_key", None)
    if not isinstance(candidate_registry, Mapping):
        candidate_registry = {
            key: [entry] for key, entry in bibliography_registry.items()
        }
    bibliography_targets: list[TexReferenceTarget] = []
    for key, entries in candidate_registry.items():
        for entry in entries:
            bibliography_targets.extend(
                targets_from_fact(
                    entry,
                    kind="bibliography",
                    bibliography_key=str(key),
                    citation_marker=(
                        str(entry["citation_marker"])
                        if entry.get("citation_marker") is not None
                        else None
                    ),
                    provenance=str(entry.get("provenance") or "source_registry"),
                )
            )

    aux_bibliography_targets = tuple(
        TexReferenceTarget(
            target_id=f"tex-target-aux-bibliography-{index}",
            target_kind="bibliography",
            bibliography_key=str(key),
            citation_marker=str(marker),
            raw_tex=f"@aux{{{key}}}",
            provenance="aux_bibcite",
            source_file_rel="_aux",
        )
        for index, (key, marker) in enumerate(aux_bib_key_to_marker.items())
    )
    return (
        tuple(equation_targets),
        tuple(bibliography_targets),
        tuple(non_math_targets),
        tuple(label_targets),
        aux_bibliography_targets,
    )


def _resolve_owner_mentions(
    *,
    statements: tuple[TexStatement, ...],
    proofs: tuple[TexProofCandidate, ...],
    target_index: ReferenceTargetIndex,
    reference_policy: ReferencePolicy,
    aux_compile_available: bool,
    source_texts: Mapping[str, str],
    graph: SourceGraph,
) -> tuple[tuple[TexReferenceMention, ...], tuple[TexReferenceTarget, ...]]:
    """Parse, resolve, and construct canonical mentions in one pass."""
    resolution_policy = ReferenceResolutionPolicy(
        reference_scope=reference_policy.reference_scope,
        aux_compile_available=aux_compile_available,
        allow_non_math_targets=reference_policy.reference_scope != "math",
    )
    owners: list[
        tuple[ReferenceOwnerKind, str, str, TexSourceSpan, TexDocumentPosition]
    ] = []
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

    resolved: list[TexReferenceMention] = []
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
            if (
                reference_policy.suppress_low_confidence_textual_unlinked
                and mention.metadata.get("_textual_absolute")
                and resolution.status != "linked"
                and mention.confidence_tier == "low"
            ):
                continue
            span = _source_span(
                owner_span.source_file,
                source_texts[owner_span.source_file],
                owner_span.char_start + mention.char_start,
                owner_span.char_start + mention.char_end,
            )
            target_ids: tuple[str, ...] = ()
            linked_target = resolution.target
            if resolution.status == "linked" and linked_target is not None:
                semantic_id = linked_target.semantic_id or linked_target.target_id
                candidates = [
                    target
                    for target in target_index.targets
                    if (target.semantic_id or target.target_id) == semantic_id
                    and target.target_kind == linked_target.target_kind
                    and target.latex_label == linked_target.latex_label
                    and target.display_number == linked_target.display_number
                    and target.statement_id == linked_target.statement_id
                    and target.bibliography_key == linked_target.bibliography_key
                ] or [linked_target]
                matching_occurrence = [
                    target
                    for target in candidates
                    if target.span is not None
                    and target.span.source_file == owner_span.source_file
                    and target.document_position is not None
                    and target.document_position.source_occurrence
                    == owner_position.source_occurrence
                ]
                positioned = [
                    target
                    for target in candidates
                    if target.document_position is not None
                ]
                preceding = [
                    target
                    for target in positioned
                    if target.document_position is not None
                    and target.document_position <= owner_position
                ]
                chosen = (
                    matching_occurrence[0]
                    if matching_occurrence
                    else preceding[-1]
                    if preceding
                    else positioned[0]
                    if positioned
                    else candidates[0]
                )
                target_ids = (chosen.target_id,)
            status: ReferenceResolutionStatus = (
                "ambiguous"
                if resolution.reason == "ambiguous"
                else "linked"
                if resolution.status == "linked" and target_ids
                else "out_of_scope"
                if resolution.status == "out_of_scope"
                else "unlinked"
            )
            labels = (
                (mention.label,)
                if mention.label
                else mention.equation_labels
                or mention.citation_items
                or ((mention.locator,) if mention.locator else ())
            )
            resolved.append(
                TexReferenceMention(
                    mention_id=f"tex-mention-{len(resolved)}",
                    owner_kind=owner_kind,
                    owner_id=owner_id,
                    raw_tex=mention.raw_text,
                    command=mention.command
                    or ("cite" if mention.citation_items else mention.kind),
                    labels=labels,
                    span=span,
                    resolution_status=status,
                    target_ids=target_ids,
                    document_position=_mention_document_position(
                        graph, span, owner_position
                    ),
                    kind=mention.kind,
                    ref_type=mention.ref_type,
                    locator=mention.locator,
                    citation=mention.citation,
                    citation_items=mention.citation_items,
                    equation_labels=mention.equation_labels,
                    confidence_tier=mention.confidence_tier,
                    candidate_count=resolution.candidate_count,
                    resolution_reason=resolution.reason,
                    scope_reason=(
                        str(resolution.metadata["scope_reason"])
                        if resolution.metadata.get("scope_reason") is not None
                        else None
                    ),
                    citation_statement_name=(
                        str(mention.metadata["citation_statement_name"])
                        if mention.metadata.get("citation_statement_name") is not None
                        else None
                    ),
                )
            )
    resolved.sort(
        key=lambda mention: (
            mention.document_position is None,
            mention.document_position or TexDocumentPosition(0, 0),
            mention.mention_id,
        )
    )
    targets = tuple(
        sorted(
            target_index.targets,
            key=lambda target: (
                target.document_position is None,
                target.document_position or TexDocumentPosition(0, 0),
                target.target_kind != "statement",
                target.target_id,
            ),
        )
    )
    return tuple(resolved), targets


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
    """Extract typed statements and reference evidence from one explicit tree.

    AUX enrichment, when configured, gets the graph's one selected root exactly
    once.  Its typed failure or partial result never prevents structural TeX
    extraction; source-selection diagnostics are observability, not control
    state for the compiler.
    """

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
    statement_facts: list[ParsedStatementFact] = []
    for relative in graph.reachable_files:
        raw_text = source_texts.get(relative)
        if raw_text is None:
            continue
        normalized_source = normalize_latex_structure_aliases_with_map(
            raw_text, statement_env_names
        )
        normalized_sources[relative] = normalized_source
        normalized_texts[relative] = normalized_source.text
        statement_facts.extend(
            parse_statement_facts(
                raw_text,
                source_root / relative,
                normalized_content=normalized_source.text,
                normalized_to_raw=normalized_source.raw_boundaries,
                source_file_rel=relative,
                statement_env_names=statement_env_names,
                statement_env_to_type=statement_env_to_type,
            )
        )
    statement_facts = _expand_statement_rows(
        statement_facts,
        graph=graph,
    )

    aux = AuxCompilationResult()
    if aux_compiler is not None:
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
    statements = _canonical_statements(statement_facts, source_texts, aux)
    proofs, _ = _proof_contracts(
        facts=statement_facts,
        statements=statements,
        source_texts=source_texts,
        normalized_sources=normalized_sources,
        graph=graph,
        statement_env_names=statement_env_names,
    )
    blocked_spans = _collect_blocked_spans(statement_facts)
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
    non_math_label_scopes = collect_non_math_label_scopes(source_texts)
    non_math_label_objects = collect_non_math_label_objects(source_texts)
    (
        equation_targets,
        bibliography_targets,
        non_math_targets,
        label_targets,
        aux_bibliography_targets,
    ) = _canonical_parser_targets(
        statements=statements,
        equation_candidates=equation_candidates,
        bibliography_registry=bibliography_registry,
        non_math_label_objects=non_math_label_objects,
        global_label_index=build_global_label_index(source_texts),
        aux_label_to_number=aux.label_to_display_number,
        aux_bib_key_to_marker=aux.bibliography_key_to_marker,
        source_texts=source_texts,
        graph=graph,
    )
    target_index = build_tex_reference_target_index(
        statements,
        equation_targets=equation_targets,
        bibliography_targets=bibliography_targets,
        non_math_label_scopes=non_math_label_scopes,
        non_math_targets=non_math_targets,
        label_targets=label_targets,
        aux_label_to_number=aux.label_to_display_number,
        aux_bibliography_targets=aux_bibliography_targets,
        statement_label_aliases={
            index: fact.all_labels for index, fact in enumerate(statement_facts)
        },
        statement_scan_texts={
            index: "\n".join(value for value in (fact.statement, fact.proof) if value)
            for index, fact in enumerate(statement_facts)
        },
    )
    mentions, targets = _resolve_owner_mentions(
        statements=statements,
        proofs=proofs,
        target_index=target_index,
        reference_policy=effective_policy,
        aux_compile_available=aux.status == "available" or aux.mappings_available,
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
