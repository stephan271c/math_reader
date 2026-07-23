"""Production-neutral orchestration for deterministic TeX statement extraction."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
import re
from types import MappingProxyType
from typing import Literal, cast

from doc_processing.latex_utils.references.normalization import (
    SourceLabelKey,
    normalize_label_canonical,
    normalize_reference_label_canonical,
    normalize_source_label_key,
    normalize_type,
)
from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.parsing import TAG_RE
from doc_processing.latex_utils.references.policy import ReferencePolicy
from .archive import materialize_source_archive
from .contracts import (
    ArchiveLimits,
    AuxCompilationResult,
    AuxCompiler,
    ProofOwnershipResolution,
    ReferenceOwnerKind,
    ReferenceResolutionStatus,
    SourceGraph,
    TEX_EXTRACTION_SCHEMA_VERSION,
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
from .latex_parser.reference_object_facts import ParsedReferenceObjectFact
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
from .latex_utils.statements.discovery import discover_statement_environments
from .latex_utils.syntax.environments import LatexDocumentScan, scan_latex_document
from .latex_utils.syntax.math_spans import EQUATION_ENV_NAMES
from .reference_linking.mention_resolver import (
    ReferenceResolutionPolicy,
    resolve_reference_mention,
)
from .reference_linking.mention_contracts import ReferenceMention
from .reference_linking.target_index import (
    ReferenceTargetIndex,
    StatementReferenceFacts,
)
from .source_graph import SourceCoordinateIndex, _analyze_source_tree, _line_starts


_MAX_DIAGNOSTICS = 100
_OWNER_REF_RE = re.compile(
    r"\\(?:ref|autoref|cref|Cref|eqref)\*?\s*\{([^{}]+)\}",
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
_RAW_ENVIRONMENT_TOKEN_RE = re.compile(
    r"\\(?P<kind>begin|end)\{(?P<name>[^{}]+?)\}",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class PreparedTexAnalysis:
    """Path-independent structural facts awaiting volatile AUX enrichment."""

    graph: SourceGraph
    coordinates: SourceCoordinateIndex
    source_texts: Mapping[str, str]
    source_line_starts: Mapping[str, tuple[int, ...]]
    statement_facts: tuple[ParsedStatementFact, ...]
    proof_candidates: tuple[TexProofCandidate, ...]
    statement_reference_facts: tuple[StatementReferenceFacts, ...]
    statement_aux_labels: tuple[tuple[SourceLabelKey, ...], ...]
    reference_facts: tuple[ParsedReferenceObjectFact, ...]
    equation_explicit_numbers: Mapping[str, tuple[str, ...]]
    owner_mentions: Mapping[
        tuple[ReferenceOwnerKind, str], tuple[ReferenceMention, ...]
    ]
    bibliography_source_texts: Mapping[str, str]
    bibliography_source_line_starts: Mapping[str, tuple[int, ...]]
    bibliography_source_keys: frozenset[str]
    bibliography_source_key_by_casefold: Mapping[str, str | None]
    non_math_label_scopes: Mapping[str, str]
    reference_policy: ReferencePolicy
    diagnostics: tuple[TexSourceDiagnostic, ...]

    def __post_init__(self) -> None:
        for field_name in (
            "source_texts",
            "source_line_starts",
            "owner_mentions",
            "equation_explicit_numbers",
            "bibliography_source_texts",
            "bibliography_source_line_starts",
            "bibliography_source_key_by_casefold",
            "non_math_label_scopes",
        ):
            object.__setattr__(
                self,
                field_name,
                MappingProxyType(dict(getattr(self, field_name))),
            )
        if any(
            Path(fact.source_file_path).is_absolute() for fact in self.statement_facts
        ):
            raise ValueError("prepared TeX analysis cannot retain host-absolute paths")


def _line_span(line_starts: tuple[int, ...], start: int, end: int) -> tuple[int, int]:
    return bisect_right(line_starts, start), bisect_right(line_starts, end)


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


def _source_span(
    source_file: str,
    text: str,
    line_starts: tuple[int, ...],
    start: int,
    end: int,
) -> TexSourceSpan:
    if start < 0 or end < start or end > len(text):
        raise ValueError(f"public TeX span is outside raw source {source_file}")
    line_start, line_end = _line_span(line_starts, start, end)
    return TexSourceSpan(
        source_file=source_file,
        char_start=start,
        char_end=end,
        line_start=line_start,
        line_end=line_end,
    )


def _positions_for_raw_offset(
    coordinates: SourceCoordinateIndex,
    source_file: str,
    raw_offset: int,
) -> list[TexDocumentPosition]:
    return coordinates.positions_for_raw_offset(source_file, raw_offset)


def _expand_statement_rows(
    facts: list[ParsedStatementFact],
    *,
    coordinates: SourceCoordinateIndex,
) -> list[ParsedStatementFact]:
    expanded: list[ParsedStatementFact] = []
    for fact in facts:
        for position in _positions_for_raw_offset(
            coordinates, fact.source_file_rel, fact.statement_span[0]
        ):
            expanded.append(replace(fact, document_position=position))
    expanded.sort(key=lambda fact: cast(TexDocumentPosition, fact.document_position))
    return expanded


def _display_number(
    latex_label: str | None,
    aux: AuxCompilationResult,
) -> str | None:
    normalized = normalize_source_label_key(latex_label)
    if normalized is None:
        return None
    return aux.label_to_display_number.get(normalized)


def _canonical_statements(
    facts: list[ParsedStatementFact],
    source_texts: Mapping[str, str],
    source_line_starts: Mapping[str, tuple[int, ...]],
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
            source_line_starts[source_file],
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
                        source_line_starts[source_file],
                        fact.environment_span[0],
                        fact.environment_span[1],
                    )
                ),
                source_labels=tuple(
                    dict.fromkeys(
                        label
                        for raw_label in fact.statement_labels
                        if (label := normalize_source_label_key(raw_label)) is not None
                    )
                ),
            )
        )
    return tuple(statements)


def _statement_reference_facts(
    facts: list[ParsedStatementFact],
    statements: tuple[TexStatement, ...],
    source_texts: Mapping[str, str],
    normalized_sources: Mapping[str, NormalizedLatexSource],
    structural_scans: Mapping[str, LatexDocumentScan],
    aux_label_to_number: Mapping[SourceLabelKey, str],
) -> tuple[StatementReferenceFacts, ...]:
    result: list[StatementReferenceFacts] = []
    for index, (fact, statement) in enumerate(zip(facts, statements, strict=True)):
        ranges = [fact.normalized_statement_span]
        if fact.normalized_proof_span is not None:
            ranges.append(fact.normalized_proof_span)

        source_file = fact.source_file_rel
        raw_text = source_texts[source_file]
        normalized_source = normalized_sources[source_file]
        labels: list[str] = []
        for environment in structural_scans[source_file].environments:
            if environment.base_name not in EQUATION_ENV_NAMES or not any(
                start <= environment.start and environment.end <= end
                for start, end in ranges
            ):
                continue
            raw_environment_start = normalized_source.raw_boundaries[environment.start]
            raw_environment_end_start = normalized_source.raw_boundaries[
                environment.body_end
            ]
            canonical_begin = re.escape(rf"\begin{{{environment.name}}}")
            raw_end = _RAW_ENVIRONMENT_TOKEN_RE.match(
                raw_text, raw_environment_end_start
            )
            if (
                re.match(
                    canonical_begin,
                    raw_text[raw_environment_start:],
                    flags=re.IGNORECASE,
                )
                is None
                or raw_end is None
                or raw_end.group("kind").casefold() != "end"
                or raw_end.group("name").strip().casefold()
                != environment.name.casefold()
            ):
                continue
            raw_body_start, raw_body_end = normalized_source.raw_span(
                environment.body_start, environment.body_end
            )
            for label in LABEL_RE.findall(raw_text[raw_body_start:raw_body_end]):
                if label and label not in labels:
                    labels.append(label)

        scan_text = "\n".join(value for value in (fact.statement, fact.proof) if value)
        equation_numbers: list[str] = []
        for raw_tag in TAG_RE.findall(scan_text):
            normalized = normalize_reference_label_canonical(raw_tag)
            if normalized and normalized not in equation_numbers:
                equation_numbers.append(normalized)
        for raw_label in LABEL_RE.findall(scan_text):
            normalized_label = normalize_source_label_key(raw_label)
            if normalized_label is None:
                continue
            mapped = aux_label_to_number.get(normalized_label)
            if mapped and mapped not in equation_numbers:
                equation_numbers.append(mapped)

        result.append(
            StatementReferenceFacts(
                statement_index=index,
                statement_type=statement.canonical_type,
                locator=statement.display_number,
                labels=fact.all_labels,
                equation_labels=tuple(labels),
                equation_numbers=tuple(equation_numbers),
            )
        )
    return tuple(result)


def _owner_label_index(
    statements: tuple[TexStatement, ...],
) -> dict[SourceLabelKey, list[TexStatement]]:
    index: dict[SourceLabelKey, list[TexStatement]] = defaultdict(list)
    for statement in statements:
        for label in statement.source_labels:
            if statement not in index[label]:
                index[label].append(statement)
    return index


def _owner_number_index(
    statements: tuple[TexStatement, ...],
) -> dict[str, list[TexStatement]]:
    index: dict[str, list[TexStatement]] = defaultdict(list)
    for statement in statements:
        normalized = normalize_label_canonical(statement.display_number)
        if normalized:
            index[normalized].append(statement)
    return index


def _ownership_from_title(
    *,
    title: str | None,
    proof_position: TexDocumentPosition,
    label_index: Mapping[SourceLabelKey, list[TexStatement]],
    number_index: Mapping[str, list[TexStatement]],
) -> ProofOwnershipResolution:
    if not title:
        return ProofOwnershipResolution(status="none", claim_kind="none")
    explicit_matches = list(_OWNER_REF_RE.finditer(title))
    explicit = explicit_matches[0] if explicit_matches else None
    if explicit is not None:
        raw_reference = (
            explicit.group(0) if len(explicit_matches) == 1 else title.strip()
        )
        requested_type_match = _OWNER_TYPE_REF_RE.search(title)
        requested_type = (
            normalize_type(requested_type_match.group("type"))
            if requested_type_match is not None
            else None
        )
        requested_labels: list[SourceLabelKey] = []
        for match in explicit_matches:
            for raw_label in match.group(1).split(","):
                label = normalize_source_label_key(raw_label)
                if label:
                    requested_labels.append(label)
        if not requested_labels:
            return ProofOwnershipResolution(status="none", claim_kind="none")
        if len(requested_labels) != 1:
            return ProofOwnershipResolution(
                status="failed",
                claim_kind="source_label",
                failure="conflicting",
                raw_claim=raw_reference,
                claim_labels=tuple(requested_labels),
                claim_type=requested_type,
            )
        claim_label = requested_labels[0]
        candidates = list(dict.fromkeys(label_index.get(claim_label, ())))
        if not candidates:
            return ProofOwnershipResolution(
                status="failed",
                claim_kind="source_label",
                failure="unresolved",
                raw_claim=raw_reference,
                claim_labels=(claim_label,),
                claim_type=requested_type,
            )
        if len(candidates) > 1:
            return ProofOwnershipResolution(
                status="failed",
                claim_kind="source_label",
                failure="duplicate",
                raw_claim=raw_reference,
                claim_labels=(claim_label,),
                claim_type=requested_type,
            )
        compatible_types = (
            {requested_type, "claim"}
            if requested_type == "theorem"
            else {requested_type}
            if requested_type is not None
            else set()
        )
        owner = candidates[0]
        if (
            requested_type is not None
            and normalize_type(owner.canonical_type) not in compatible_types
        ):
            return ProofOwnershipResolution(
                status="failed",
                claim_kind="source_label",
                failure="wrong_type",
                raw_claim=raw_reference,
                claim_labels=(claim_label,),
                claim_type=requested_type,
            )
    else:
        visible = _VISIBLE_OWNER_RE.search(title)
        if visible is None:
            return ProofOwnershipResolution(status="none", claim_kind="none")
        raw_reference = visible.group(0)
        number = normalize_label_canonical(visible.group("number"))
        owner_type = normalize_type(visible.group("type"))
        if number is None or owner_type is None:
            return ProofOwnershipResolution(status="none", claim_kind="none")
        number_candidates = list(dict.fromkeys(number_index.get(number, ())))
        visible_types = (
            {"theorem", "claim"} if owner_type == "theorem" else {owner_type}
        )
        candidates = [
            statement
            for statement in number_candidates
            if normalize_type(statement.canonical_type) in visible_types
        ]
        if not candidates:
            return ProofOwnershipResolution(
                status="failed",
                claim_kind="visible",
                failure="wrong_type" if number_candidates else "unresolved",
                raw_claim=raw_reference,
                claim_type=owner_type,
                claim_number=number,
            )
        if len(candidates) > 1:
            return ProofOwnershipResolution(
                status="failed",
                claim_kind="visible",
                failure="ambiguous",
                raw_claim=raw_reference,
                claim_type=owner_type,
                claim_number=number,
            )
        owner = candidates[0]
    owner_position = owner.document_position or TexDocumentPosition(
        owner.source_order, owner.span.char_start
    )
    if proof_position <= owner_position:
        return ProofOwnershipResolution(
            status="failed",
            claim_kind="source_label" if explicit is not None else "visible",
            failure="forward_owner",
            raw_claim=raw_reference,
            claim_labels=(claim_label,) if explicit is not None else (),
            claim_type=requested_type if explicit is not None else owner_type,
            claim_number=None if explicit is not None else number,
        )
    if explicit is not None:
        return ProofOwnershipResolution(
            status="resolved",
            claim_kind="source_label",
            owner_statement_id=owner.tex_id,
            method="exact_source_label",
            raw_claim=raw_reference,
            claim_labels=(claim_label,),
            claim_type=requested_type,
        )
    return ProofOwnershipResolution(
        status="resolved",
        claim_kind="visible",
        owner_statement_id=owner.tex_id,
        method="tex_visible",
        raw_claim=raw_reference,
        claim_type=owner_type,
        claim_number=number,
    )


def _proof_contracts(
    *,
    facts: list[ParsedStatementFact],
    statements: tuple[TexStatement, ...],
    source_texts: Mapping[str, str],
    source_line_starts: Mapping[str, tuple[int, ...]],
    normalized_sources: Mapping[str, NormalizedLatexSource],
    structural_scans: Mapping[str, LatexDocumentScan],
    graph: SourceGraph,
    coordinates: SourceCoordinateIndex,
) -> tuple[TexProofCandidate, ...]:
    label_index = _owner_label_index(statements)
    number_index = _owner_number_index(statements)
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
        scan = structural_scans[source_file]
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
        for position in _positions_for_raw_offset(coordinates, source_file, start):
            ordered.append((position, key, payload))
    ordered.sort(key=lambda item: (item[0], item[1][2]))
    candidates: list[TexProofCandidate] = []
    for source_order, (position, key, (raw_tex, title)) in enumerate(ordered):
        source_file, start, end = key
        proof_id = f"tex-proof-{source_order}"
        span = _source_span(
            source_file,
            source_texts[source_file],
            source_line_starts[source_file],
            start,
            end,
        )
        if source_texts[source_file][start:end] != raw_tex:
            raise ValueError("proof text does not match its raw source span")
        structural_owner = structural_owners.get((*key, position.source_occurrence))
        explicit_ownership = _ownership_from_title(
            title=title,
            proof_position=position,
            label_index=label_index,
            number_index=number_index,
        )
        if explicit_ownership.status != "none":
            ownership = explicit_ownership
        elif structural_owner is not None:
            ownership = ProofOwnershipResolution(
                status="resolved",
                claim_kind="structural",
                owner_statement_id=structural_owner.tex_id,
                method="structural",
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
    return tuple(candidates)


def _canonical_parser_targets(
    *,
    statements: tuple[TexStatement, ...],
    facts: list[ParsedReferenceObjectFact],
    aux_label_to_number: Mapping[SourceLabelKey, str],
    source_texts: Mapping[str, str],
    graph: SourceGraph,
    source_line_starts: Mapping[str, tuple[int, ...]] | None = None,
    coordinates: SourceCoordinateIndex | None = None,
) -> tuple[TexReferenceTarget, ...]:
    """Expand typed parser facts and construct canonical targets exactly once."""

    effective_line_starts = source_line_starts or {
        source_file: _line_starts(text) for source_file, text in source_texts.items()
    }
    effective_coordinates = coordinates or SourceCoordinateIndex.from_graph(graph)
    targets: list[TexReferenceTarget] = []
    normalized_aux_labels = {
        normalized: str(number)
        for label, number in aux_label_to_number.items()
        if (normalized := normalize_source_label_key(label))
    }
    statement_labels = {
        normalized
        for statement in statements
        if (normalized := normalize_source_label_key(statement.latex_label))
    }
    statement_labels.update(
        normalized
        for statement in statements
        for raw_label in LABEL_RE.findall(statement.raw_tex)
        if (normalized := normalize_source_label_key(raw_label))
    )
    equation_labels = {
        label
        for fact in facts
        if fact.target_kind == "equation"
        for label in fact.latex_labels
    }
    non_math_labels = {
        fact.latex_labels[0]
        for fact in facts
        if fact.target_kind not in {"equation", "bibliography", "label"}
    }
    classified_labels = statement_labels | equation_labels | non_math_labels

    def projections(
        fact: ParsedReferenceObjectFact,
    ) -> list[tuple[str | None, str | None]]:
        if fact.target_kind != "equation":
            return [
                (
                    fact.latex_labels[0] if fact.latex_labels else None,
                    None,
                )
            ]

        labels = fact.latex_labels
        numbers = fact.display_numbers
        result: list[tuple[str | None, str | None]] = []
        claimed_numbers: set[str] = set()
        for label_index, label in enumerate(labels):
            source_label = normalize_source_label_key(label)
            display_number = (
                normalized_aux_labels.get(source_label)
                if source_label is not None
                else None
            )
            if display_number is None and len(numbers) == len(labels):
                display_number = numbers[label_index]
            elif display_number is None and len(numbers) == 1:
                display_number = numbers[0]
            if display_number is not None:
                claimed_numbers.add(display_number)
            result.append((label, display_number))
        result.extend(
            (None, number) for number in numbers if number not in claimed_numbers
        )
        return result

    for fact in facts:
        if fact.target_kind == "label" and fact.latex_labels[0] in classified_labels:
            continue

        span: TexSourceSpan | None = None
        positions: tuple[TexDocumentPosition | None, ...] = (None,)
        if fact.char_span is not None:
            if fact.source_file_rel not in source_texts:
                raise ValueError(
                    "spanned reference-object fact names an unknown source file"
                )
            start, end = fact.char_span
            source_text = source_texts[fact.source_file_rel]
            span = _source_span(
                fact.source_file_rel,
                source_text,
                effective_line_starts[fact.source_file_rel],
                start,
                end,
            )
            if source_text[start:end] != fact.raw_tex:
                raise ValueError("reference-object text does not match its source span")
            if fact.line_span != (span.line_start, span.line_end):
                raise ValueError(
                    "reference-object line span does not match its character span"
                )
            source_positions = _positions_for_raw_offset(
                effective_coordinates, fact.source_file_rel, start
            )
            if source_positions:
                positions = tuple(source_positions)

        fact_projections = projections(fact)
        for projection_index, (latex_label, display_number) in enumerate(
            fact_projections
        ):
            target_id_base = f"tex-target-{fact.semantic_id}"
            if len(fact_projections) > 1:
                target_id_base = f"{target_id_base}-projection-{projection_index}"
            for occurrence, document_position in enumerate(positions):
                target_id = target_id_base
                if len(positions) > 1:
                    target_id = f"{target_id}-occurrence-{occurrence}"
                targets.append(
                    TexReferenceTarget(
                        target_id=target_id,
                        target_kind=fact.target_kind,
                        semantic_id=fact.semantic_id,
                        latex_label=latex_label,
                        display_number=display_number,
                        bibliography_key=fact.bibliography_key,
                        citation_marker=fact.citation_marker,
                        bibliography_resolution_id=(fact.bibliography_resolution_id),
                        span=span,
                        raw_tex=fact.raw_tex,
                        document_position=document_position,
                        provenance=fact.provenance,
                        source_file_rel=fact.source_file_rel,
                        line_number=span.line_start if span is not None else None,
                        line_context=(
                            dict(fact.line_context)
                            if fact.line_context is not None
                            else None
                        ),
                        content_excerpt=fact.content_excerpt,
                    )
                )

    return tuple(targets)


type _ReferenceOwner = tuple[
    ReferenceOwnerKind,
    str,
    str,
    TexSourceSpan,
    TexDocumentPosition,
]


def _reference_owners(
    statements: tuple[TexStatement, ...],
    proofs: tuple[TexProofCandidate, ...],
) -> list[_ReferenceOwner]:
    owners: list[_ReferenceOwner] = []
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
    return owners


def _parse_owner_mentions(
    statements: tuple[TexStatement, ...],
    proofs: tuple[TexProofCandidate, ...],
    reference_policy: ReferencePolicy,
) -> dict[tuple[ReferenceOwnerKind, str], tuple[ReferenceMention, ...]]:
    return {
        (owner_kind, owner_id): tuple(
            replace(mention, metadata=MappingProxyType(dict(mention.metadata)))
            for mention in extract_reference_mentions_from_text(
                raw_tex,
                reference_policy=reference_policy,
            )
        )
        for owner_kind, owner_id, raw_tex, _, _ in _reference_owners(statements, proofs)
    }


def _resolve_owner_mentions(
    *,
    statements: tuple[TexStatement, ...],
    proofs: tuple[TexProofCandidate, ...],
    target_index: ReferenceTargetIndex,
    reference_policy: ReferencePolicy,
    aux_compile_available: bool,
    source_texts: Mapping[str, str],
    source_line_starts: Mapping[str, tuple[int, ...]],
    coordinates: SourceCoordinateIndex,
    owner_mentions: Mapping[
        tuple[ReferenceOwnerKind, str], tuple[ReferenceMention, ...]
    ],
) -> tuple[tuple[TexReferenceMention, ...], tuple[TexReferenceTarget, ...]]:
    """Parse, resolve, and construct canonical mentions in one pass."""
    resolution_policy = ReferenceResolutionPolicy(
        reference_scope=reference_policy.reference_scope,
        aux_compile_available=aux_compile_available,
        allow_non_math_targets=reference_policy.reference_scope != "math",
    )
    resolved: list[TexReferenceMention] = []
    for owner_kind, owner_id, raw_tex, owner_span, owner_position in _reference_owners(
        statements, proofs
    ):
        for mention in owner_mentions[(owner_kind, owner_id)]:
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
                source_line_starts[owner_span.source_file],
                owner_span.char_start + mention.char_start,
                owner_span.char_start + mention.char_end,
            )
            target_ids: tuple[str, ...] = ()
            linked_target = resolution.target
            if resolution.status == "linked" and linked_target is not None:
                chosen = target_index.target_for_occurrence(
                    linked_target,
                    source_file=owner_span.source_file,
                    source_occurrence=owner_position.source_occurrence,
                    owner_position=owner_position,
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
                        coordinates, span, owner_position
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
    coordinates: SourceCoordinateIndex,
    span: TexSourceSpan,
    owner_position: TexDocumentPosition,
) -> TexDocumentPosition:
    candidates = _positions_for_raw_offset(
        coordinates, span.source_file, span.char_start
    )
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
    status: Literal["unavailable", "invalid"] = "unavailable",
) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=TEX_EXTRACTION_SCHEMA_VERSION,
        status=status,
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


def prepare_tex_directory(
    source_root: Path,
    *,
    reference_policy: ReferencePolicy | None = None,
) -> PreparedTexAnalysis | None:
    """Prepare deterministic source facts without retaining ``source_root``."""

    analysis = _analyze_source_tree(source_root)
    if analysis is None:
        return None
    graph = analysis.graph
    coordinates = SourceCoordinateIndex.from_graph(graph)
    source_texts = {
        relative: analysis.files[relative].text for relative in graph.reachable_files
    }
    source_line_starts = {
        relative: analysis.files[relative].line_starts
        for relative in graph.reachable_files
    }
    source_lines = {
        relative: analysis.files[relative].lines for relative in graph.reachable_files
    }
    source_comment_masks = {
        relative: analysis.files[relative].bibliography_comment_mask
        for relative in graph.reachable_files
    }

    statement_env_names, statement_env_to_type = discover_statement_environments(
        source_texts
    )
    normalized_sources: dict[str, NormalizedLatexSource] = {}
    normalized_texts: dict[str, str] = {}
    for relative in graph.reachable_files:
        raw_text = source_texts.get(relative)
        if raw_text is None:
            continue
        # Alias normalization analyzes raw text to create a new coordinate system;
        # that bounded raw-source work cannot reuse the normalized scan below.
        normalized_source = normalize_latex_structure_aliases_with_map(
            raw_text, statement_env_names
        )
        normalized_sources[relative] = normalized_source
        normalized_texts[relative] = normalized_source.text
    structural_environment_names = [
        *statement_env_names,
        "proof",
        *EQUATION_ENV_NAMES,
    ]
    structural_scans = {
        relative: scan_latex_document(content, structural_environment_names)
        for relative, content in normalized_texts.items()
    }
    statement_facts: list[ParsedStatementFact] = []
    for relative in graph.reachable_files:
        raw_text = source_texts.get(relative)
        if raw_text is None:
            continue
        normalized_source = normalized_sources[relative]
        statement_facts.extend(
            parse_statement_facts(
                raw_text,
                Path(relative),
                normalized_content=normalized_source.text,
                normalized_to_raw=normalized_source.raw_boundaries,
                source_file_rel=relative,
                statement_env_names=statement_env_names,
                statement_env_to_type=statement_env_to_type,
                raw_line_starts=source_line_starts[relative],
                structural_scan=structural_scans[relative],
            )
        )
    statement_facts = _expand_statement_rows(
        statement_facts,
        coordinates=coordinates,
    )
    effective_policy = reference_policy or ReferencePolicy()
    structural_aux = AuxCompilationResult()
    structural_statements = _canonical_statements(
        statement_facts,
        source_texts,
        source_line_starts,
        structural_aux,
    )
    proof_candidates = _proof_contracts(
        facts=statement_facts,
        statements=structural_statements,
        source_texts=source_texts,
        source_line_starts=source_line_starts,
        normalized_sources=normalized_sources,
        structural_scans=structural_scans,
        graph=graph,
        coordinates=coordinates,
    )
    statement_reference_facts = _statement_reference_facts(
        statement_facts,
        structural_statements,
        source_texts,
        normalized_sources,
        structural_scans,
        structural_aux.label_to_display_number,
    )
    statement_aux_labels = tuple(
        tuple(
            dict.fromkeys(
                label
                for raw_label in LABEL_RE.findall(
                    "\n".join(value for value in (fact.statement, fact.proof) if value)
                )
                if (label := normalize_source_label_key(raw_label)) is not None
            )
        )
        for fact in statement_facts
    )
    owner_mentions = _parse_owner_mentions(
        structural_statements,
        proof_candidates,
        effective_policy,
    )
    blocked_spans = _collect_blocked_spans(statement_facts)
    reference_facts: list[ParsedReferenceObjectFact] = []
    equation_explicit_numbers: dict[str, tuple[str, ...]] = {}
    for relative, content in normalized_texts.items():
        normalized_source = normalized_sources[relative]
        structural_scan = structural_scans[relative]
        equation_facts = extract_equation_candidates(
            content,
            source_file=Path(relative).name,
            source_file_rel=relative,
            blocked_spans=blocked_spans.get(relative, []),
            aux_label_to_number={},
            raw_tex_content=source_texts[relative],
            normalized_to_raw=normalized_source.raw_boundaries,
            raw_lines=source_lines[relative],
            raw_line_starts=source_line_starts[relative],
            structural_scan=structural_scan,
        )
        equation_environment_by_raw_span = {
            normalized_source.raw_span(environment.start, environment.end): environment
            for environment in structural_scan.environments
            if environment.base_name in EQUATION_ENV_NAMES
        }
        for fact in equation_facts:
            if fact.char_span is None:
                raise ValueError("prepared equation fact has no source coordinates")
            environment = equation_environment_by_raw_span.get(fact.char_span)
            if environment is None:
                raise ValueError("equation fact has no prepared structural environment")
            body_start, body_end = normalized_source.raw_span(
                environment.body_start,
                environment.body_end,
            )
            explicit_numbers: list[str] = []
            for raw_tag in TAG_RE.findall(source_texts[relative][body_start:body_end]):
                normalized = normalize_reference_label_canonical(raw_tag)
                if normalized and normalized not in explicit_numbers:
                    explicit_numbers.append(normalized)
            equation_explicit_numbers[fact.semantic_id] = tuple(explicit_numbers)
        reference_facts.extend(equation_facts)
    bibliography_registry = extract_bibliography_registry(
        source_root,
        source_texts,
        {},
        source_graph=graph,
        source_comment_masks=source_comment_masks,
        source_line_starts=source_line_starts,
    )
    non_math_label_scopes = collect_non_math_label_scopes(source_texts)
    reference_facts.extend(
        collect_non_math_label_objects(
            source_texts,
            source_lines=source_lines,
            source_line_starts=source_line_starts,
        )
    )
    reference_facts.extend(
        build_global_label_index(
            source_texts,
            source_lines=source_lines,
            source_line_starts=source_line_starts,
        )
    )
    reference_facts.extend(
        fact
        for facts in bibliography_registry.candidates_by_key.values()
        for fact in facts
    )

    return PreparedTexAnalysis(
        graph=graph,
        coordinates=coordinates,
        source_texts=source_texts,
        source_line_starts=source_line_starts,
        statement_facts=tuple(statement_facts),
        proof_candidates=proof_candidates,
        statement_reference_facts=statement_reference_facts,
        statement_aux_labels=statement_aux_labels,
        reference_facts=tuple(reference_facts),
        equation_explicit_numbers=equation_explicit_numbers,
        owner_mentions=owner_mentions,
        bibliography_source_texts=bibliography_registry.source_texts,
        bibliography_source_line_starts=bibliography_registry.source_line_starts,
        bibliography_source_keys=frozenset(bibliography_registry.first_by_key),
        bibliography_source_key_by_casefold=(
            bibliography_registry.source_key_by_casefold
        ),
        non_math_label_scopes=non_math_label_scopes,
        reference_policy=effective_policy,
        diagnostics=graph.diagnostics,
    )


def _aux_marker_by_casefold(aux: AuxCompilationResult) -> dict[str, str | None]:
    markers: dict[str, str | None] = {}
    for key, marker in aux.bibliography_key_to_marker.items():
        folded = key.casefold()
        markers[folded] = None if folded in markers else marker
    return markers


def _enriched_reference_facts(
    prepared: PreparedTexAnalysis,
    aux: AuxCompilationResult,
) -> list[ParsedReferenceObjectFact]:
    marker_by_casefold = _aux_marker_by_casefold(aux)
    enriched: list[ParsedReferenceObjectFact] = []
    for fact in prepared.reference_facts:
        if fact.target_kind == "equation":
            display_numbers = list(prepared.equation_explicit_numbers[fact.semantic_id])
            for label in fact.latex_labels:
                source_label = normalize_source_label_key(label)
                if source_label is None:
                    continue
                mapped = normalize_reference_label_canonical(
                    aux.label_to_display_number.get(source_label)
                )
                if mapped and mapped not in display_numbers:
                    display_numbers.append(mapped)
            enriched.append(
                replace(fact, display_numbers=tuple(display_numbers))
                if display_numbers
                else fact
            )
            continue
        if fact.target_kind == "bibliography":
            key = cast(str, fact.bibliography_key)
            marker = aux.bibliography_key_to_marker.get(key)
            if marker is None:
                marker = marker_by_casefold.get(key.casefold())
            enriched.append(replace(fact, citation_marker=marker))
            continue
        enriched.append(fact)

    for key, marker in aux.bibliography_key_to_marker.items():
        compatible_key = (
            key
            if key in prepared.bibliography_source_keys
            else prepared.bibliography_source_key_by_casefold.get(key.casefold())
        )
        if compatible_key is not None:
            continue
        enriched.append(
            ParsedReferenceObjectFact(
                target_kind="bibliography",
                semantic_id=f"aux-bibliography:{key}",
                source_file_rel="_aux",
                raw_tex=f"@aux{{{key}}}",
                bibliography_key=key,
                citation_marker=marker,
                bibliography_resolution_id=f"bibliography-key:{key}",
                provenance="aux_bibcite",
            )
        )
    return enriched


def _finalized_proofs(
    prepared: PreparedTexAnalysis,
    statements: tuple[TexStatement, ...],
) -> tuple[TexProofCandidate, ...]:
    if not any(
        proof.ownership.claim_kind == "visible" for proof in prepared.proof_candidates
    ):
        return prepared.proof_candidates
    number_index = _owner_number_index(statements)
    proofs: list[TexProofCandidate] = []
    for proof in prepared.proof_candidates:
        if proof.ownership.claim_kind != "visible":
            proofs.append(proof)
            continue
        position = proof.document_position or TexDocumentPosition(
            proof.source_order, proof.span.char_start
        )
        ownership = _ownership_from_title(
            title=proof.title,
            proof_position=position,
            label_index={},
            number_index=number_index,
        )
        proofs.append(replace(proof, ownership=ownership))
    return tuple(proofs)


def _finalized_statement_reference_facts(
    prepared: PreparedTexAnalysis,
    statements: tuple[TexStatement, ...],
    aux: AuxCompilationResult,
) -> tuple[StatementReferenceFacts, ...]:
    result: list[StatementReferenceFacts] = []
    for base, statement, aux_labels in zip(
        prepared.statement_reference_facts,
        statements,
        prepared.statement_aux_labels,
        strict=True,
    ):
        equation_numbers = list(base.equation_numbers)
        for label in aux_labels:
            mapped = aux.label_to_display_number.get(label)
            if mapped and mapped not in equation_numbers:
                equation_numbers.append(mapped)
        result.append(
            replace(
                base,
                locator=statement.display_number,
                equation_numbers=tuple(equation_numbers),
            )
        )
    return tuple(result)


def finalize_tex_analysis(
    prepared: PreparedTexAnalysis,
    aux: AuxCompilationResult,
) -> TexExtractionResult:
    """Build one public result from stable facts and one typed AUX outcome."""

    graph = prepared.graph
    coordinates = prepared.coordinates
    statement_facts = list(prepared.statement_facts)
    statements = _canonical_statements(
        statement_facts,
        prepared.source_texts,
        prepared.source_line_starts,
        aux,
    )
    proofs = _finalized_proofs(prepared, statements)
    parser_source_texts = {
        **prepared.source_texts,
        **prepared.bibliography_source_texts,
    }
    parser_line_starts = {
        **prepared.source_line_starts,
        **prepared.bibliography_source_line_starts,
    }
    parser_targets = _canonical_parser_targets(
        statements=statements,
        facts=_enriched_reference_facts(prepared, aux),
        aux_label_to_number=aux.label_to_display_number,
        source_texts=parser_source_texts,
        graph=graph,
        source_line_starts=parser_line_starts,
        coordinates=coordinates,
    )
    target_index = build_tex_reference_target_index(
        statements,
        parser_targets=parser_targets,
        non_math_label_scopes=prepared.non_math_label_scopes,
        aux_label_to_number=aux.label_to_display_number,
        statement_reference_facts=_finalized_statement_reference_facts(
            prepared,
            statements,
            aux,
        ),
    )
    mentions, targets = _resolve_owner_mentions(
        statements=statements,
        proofs=proofs,
        target_index=target_index,
        reference_policy=prepared.reference_policy,
        aux_compile_available=aux.mappings_available,
        source_texts=prepared.source_texts,
        source_line_starts=prepared.source_line_starts,
        coordinates=coordinates,
        owner_mentions=prepared.owner_mentions,
    )
    status = (
        "partial"
        if any(item.severity == "error" for item in prepared.diagnostics)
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
        diagnostics=_bounded_diagnostics([*prepared.diagnostics, *aux.diagnostics]),
    )


def _run_optional_aux_compiler(
    source_root: Path,
    aux_compiler: AuxCompiler | None,
) -> AuxCompilationResult:
    if aux_compiler is None:
        return AuxCompilationResult()
    try:
        return aux_compiler(source_root)
    except Exception as exc:
        # A raised adapter has no typed per-attempt state to preserve.
        return AuxCompilationResult(
            status="failed",
            had_errors=True,
            diagnostics=(
                TexSourceDiagnostic(
                    code="aux_compiler_contract_failure",
                    message=f"AUX compiler adapter failed: {exc.__class__.__name__}",
                ),
            ),
        )


def finalize_tex_directory(
    prepared: PreparedTexAnalysis,
    source_root: Path,
    *,
    aux_compiler: AuxCompiler | None = None,
) -> TexExtractionResult:
    """Finalize prepared facts through the owned optional AUX boundary."""

    return finalize_tex_analysis(
        prepared,
        _run_optional_aux_compiler(source_root, aux_compiler),
    )


def extract_tex_directory(
    source_root: Path,
    *,
    aux_compiler: AuxCompiler | None = None,
    reference_policy: ReferencePolicy | None = None,
) -> TexExtractionResult:
    """Prepare and AUX-enrich one explicit source tree."""

    prepared = prepare_tex_directory(source_root, reference_policy=reference_policy)
    if prepared is None:
        return _unavailable_result(
            (
                TexSourceDiagnostic(
                    code="tex_source_missing",
                    message="source tree contains no readable TeX files",
                ),
            )
        )
    return finalize_tex_directory(
        prepared,
        source_root,
        aux_compiler=aux_compiler,
    )


def prepare_tex_source(
    archive_path: Path,
    workspace: Path,
    *,
    limits: ArchiveLimits | None = None,
    reference_policy: ReferencePolicy | None = None,
    cached_analysis: PreparedTexAnalysis | None = None,
) -> PreparedTexAnalysis | TexExtractionResult:
    """Materialize one payload and return matched cached or freshly prepared facts."""

    source_root = workspace / "source"
    materialized = materialize_source_archive(
        archive_path,
        source_root,
        limits=limits,
    )
    if not materialized.available:
        return _unavailable_result(
            materialized.diagnostics,
            status="invalid" if materialized.status == "invalid" else "unavailable",
        )
    source_root = materialized.source_root
    assert source_root is not None
    if cached_analysis is not None:
        if (
            reference_policy is not None
            and cached_analysis.reference_policy != reference_policy
        ):
            raise ValueError("cached TeX analysis uses a different reference policy")
        return cached_analysis
    prepared = prepare_tex_directory(source_root, reference_policy=reference_policy)
    if prepared is None:
        return _unavailable_result(
            (
                TexSourceDiagnostic(
                    code="tex_source_missing",
                    message="source tree contains no readable TeX files",
                ),
            )
        )
    return prepared


def extract_tex_source(
    archive_path: Path,
    workspace: Path,
    *,
    limits: ArchiveLimits | None = None,
    aux_compiler: AuxCompiler | None = None,
    reference_policy: ReferencePolicy | None = None,
) -> TexExtractionResult:
    """Materialize, prepare, and AUX-enrich one source payload."""

    prepared = prepare_tex_source(
        archive_path,
        workspace,
        limits=limits,
        reference_policy=reference_policy,
    )
    if isinstance(prepared, TexExtractionResult):
        return prepared
    return finalize_tex_directory(
        prepared,
        workspace / "source",
        aux_compiler=aux_compiler,
    )


__all__ = [
    "PreparedTexAnalysis",
    "TEX_EXTRACTION_SCHEMA_VERSION",
    "extract_tex_directory",
    "extract_tex_source",
    "finalize_tex_analysis",
    "finalize_tex_directory",
    "prepare_tex_directory",
    "prepare_tex_source",
]
