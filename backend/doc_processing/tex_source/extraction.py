"""Production-neutral orchestration for deterministic TeX statement extraction."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
import re
from threading import Event
from types import MappingProxyType
from typing import Literal, Protocol, cast

from doc_processing.latex_utils.references.normalization import (
    SourceLabelKey,
    normalize_reference_label_canonical,
    normalize_source_label_key,
    normalize_source_statement_type,
    normalize_type,
)
from doc_processing.latex_utils.references.commands import (
    LABEL_RE,
    scan_reference_commands,
)
from doc_processing.latex_utils.references.parsing import TAG_RE
from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.latex_utils.statements.types import CANONICAL_STATEMENT_TYPES
from .archive import materialize_source_archive
from .compiler_session import open_tex_compiler_session
from .compiler_execution import TexExecutionBackend
from .contracts import (
    ArchiveLimits,
    AuxCompiler,
    ProofOwnershipResolution,
    ReferenceOwnerKind,
    ReferenceResolutionStatus,
    SourceGraph,
    TEX_EXTRACTION_SCHEMA_VERSION,
    TexCompilationArtifacts,
    TexDocumentPosition,
    TexExtractionResult,
    TexProofCandidate,
    TexReferenceMention,
    TexReferenceTarget,
    TexSourceDiagnostic,
    TexSourceSpan,
    TexStatement,
    canonical_display_number,
    proof_owner_type_is_compatible,
)
from .latex_parser.equation_candidates import extract_equation_candidates
from .latex_parser.label_index import build_global_label_index
from .latex_parser.label_occurrences import (
    RawLabelOccurrence,
    collect_raw_label_occurrences,
)
from .latex_parser.non_math_labels import (
    collect_non_math_label_objects,
    collect_non_math_label_scopes,
)
from .latex_parser.reference_linking import build_tex_reference_target_index
from .latex_parser.reference_object_facts import ParsedReferenceObjectFact
from .latex_parser.statement_extraction import (
    ParsedStatementFact,
    _collect_blocked_spans,
    parse_prepared_statement_facts,
    prepare_statement_parse_input,
)
from .latex_utils.references.bibliography import extract_bibliography_registry
from .latex_utils.references.mentions import extract_reference_mentions_from_text
from .latex_utils.statements.aliases import NormalizedLatexSource
from .latex_utils.statements.discovery import discover_statement_environment_types
from .latex_utils.syntax.environments import LatexDocumentScan
from .latex_utils.syntax.math_spans import (
    EQUATION_ENV_NAMES,
    collect_latex_nonexecuted_spans,
)
from .latex_utils.syntax.spans import is_position_in_spans
from .reference_linking.mention_resolver import (
    ReferenceResolutionPolicy,
    resolve_reference_mention,
)
from .reference_linking.contracts import ReferenceResolutionResult
from .reference_linking.mention_contracts import ReferenceMention
from .reference_linking.target_index import (
    ReferenceTargetIndex,
    StatementReferenceFacts,
)
from .source_graph import SourceCoordinateIndex, _analyze_source_tree, _line_starts
from .synctex import SynctexPageHints, SynctexSourceQuery


_MAX_DIAGNOSTICS = 100
_OWNER_TYPE_PATTERN = "|".join(
    re.escape(name) for name in sorted(CANONICAL_STATEMENT_TYPES, key=len, reverse=True)
)
_OWNER_TYPE_SUFFIX_RE = re.compile(
    rf"\b(?P<type>{_OWNER_TYPE_PATTERN})(?!\w)\s*[~ ]*$",
    re.I,
)
# Proof-title ownership is a semantic subset, not the scanner's syntax vocabulary.
_PROOF_OWNER_REFERENCE_COMMANDS = frozenset({"ref", "autoref", "cref", "eqref"})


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
    primary_statement_number_labels: tuple[SourceLabelKey | None, ...]
    uniquely_defined_labels: frozenset[SourceLabelKey]
    reference_policy: ReferencePolicy
    unsupported_statement_declaration_count: int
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
        positions = _positions_for_raw_offset(
            coordinates, fact.source_file_rel, fact.statement_span[0]
        )
        for position in positions:
            expanded.append(replace(fact, document_position=position))
        if not positions:
            expanded.append(replace(fact, document_position=None))
    expanded.sort(
        key=lambda fact: (
            fact.document_position is None,
            fact.document_position or TexDocumentPosition(0, 0),
        )
    )
    return expanded


def _skip_tex_space_and_comments(text: str, cursor: int) -> int:
    while cursor < len(text):
        if text[cursor].isspace():
            cursor += 1
            continue
        if text[cursor] != "%":
            break
        backslashes = 0
        scan = cursor - 1
        while scan >= 0 and text[scan] == "\\":
            backslashes += 1
            scan -= 1
        if backslashes % 2:
            break
        newline = text.find("\n", cursor)
        cursor = len(text) if newline < 0 else newline + 1
    return cursor


def _skip_optional_statement_title(text: str, cursor: int) -> int:
    cursor = _skip_tex_space_and_comments(text, cursor)
    if cursor >= len(text) or text[cursor] != "[":
        return cursor
    depth = 1
    cursor += 1
    while cursor < len(text) and depth:
        if text[cursor] == "\\":
            cursor += 2
            continue
        if text[cursor] == "[":
            depth += 1
        elif text[cursor] == "]":
            depth -= 1
        cursor += 1
    return cursor if depth == 0 else 0


def _primary_statement_number_label(
    fact: ParsedStatementFact,
    source_text: str,
) -> SourceLabelKey | None:
    if fact.source_numbering == "unnumbered":
        return None
    statement_text = source_text[fact.statement_span[0] : fact.statement_span[1]]
    cursor = _skip_optional_statement_title(statement_text, 0)
    leading: list[SourceLabelKey] = []
    while True:
        cursor = _skip_tex_space_and_comments(statement_text, cursor)
        match = LABEL_RE.match(statement_text, cursor)
        if match is None:
            break
        label = normalize_source_label_key(match.group(1))
        if label is None:
            return None
        leading.append(label)
        cursor = match.end()
    return leading[0] if len(leading) == 1 else None


def _uniquely_defined_labels(
    *,
    graph: SourceGraph,
    label_occurrences: tuple[RawLabelOccurrence, ...],
    nonexecuted_spans: Mapping[str, list[tuple[int, int]]],
) -> frozenset[SourceLabelKey]:
    """Return labels defined once in include-expanded executable source."""

    seen_once: set[SourceLabelKey] = set()
    duplicated: set[SourceLabelKey] = set()
    for occurrence in label_occurrences:
        raw_offset = occurrence.char_span[0]
        if is_position_in_spans(
            nonexecuted_spans.get(occurrence.source_file_rel, ()),
            raw_offset,
        ):
            continue
        occurrence_count = sum(
            segment.source_file == occurrence.source_file_rel
            and segment.char_start <= raw_offset < segment.char_end
            for segment in graph.source_segments
        )
        if occurrence_count == 1 and occurrence.source_label not in seen_once:
            seen_once.add(occurrence.source_label)
        elif occurrence_count > 0:
            duplicated.add(occurrence.source_label)
    return frozenset(seen_once - duplicated)


def _canonical_statements(
    facts: list[ParsedStatementFact],
    source_texts: Mapping[str, str],
    source_line_starts: Mapping[str, tuple[int, ...]],
    compilation: TexCompilationArtifacts,
    coordinates: SourceCoordinateIndex,
    number_labels: tuple[SourceLabelKey | None, ...] | None = None,
    uniquely_defined_labels: frozenset[SourceLabelKey] = frozenset(),
) -> tuple[TexStatement, ...]:
    statements: list[TexStatement] = []
    for index, fact in enumerate(facts):
        display_number = None
        if number_labels is not None:
            number_label = number_labels[index]
            if number_label is not None and number_label in uniquely_defined_labels:
                display_number = compilation.label_to_display_number.get(number_label)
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
        declaration_span: TexSourceSpan | None = None
        declaration_position: TexDocumentPosition | None = None
        if (
            fact.declaration_source_file is not None
            and fact.declaration_char_start is not None
            and fact.declaration_char_end is not None
        ):
            declaration_source = fact.declaration_source_file
            declaration_span = _source_span(
                declaration_source,
                source_texts[declaration_source],
                source_line_starts[declaration_source],
                fact.declaration_char_start,
                fact.declaration_char_end,
            )
            declaration_positions = coordinates.positions_for_raw_offset(
                declaration_source, fact.declaration_char_start
            )
            preceding_positions = [
                position
                for position in declaration_positions
                if document_position is not None and position < document_position
            ]
            if len(preceding_positions) == 1:
                declaration_position = preceding_positions[0]
            elif len(declaration_positions) == 1:
                declaration_position = declaration_positions[0]
        statements.append(
            TexStatement(
                tex_id=tex_id,
                canonical_type=fact.canonical_type,
                environment_name=fact.environment_name,
                latex_label=fact.latex_label,
                display_number=display_number,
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
                source_environment=fact.source_environment,
                source_title=fact.source_title,
                occurrence_title=fact.occurrence_title,
                type_declaration_span=declaration_span,
                type_declaration_position=declaration_position,
                type_declaration_origin=(
                    "explicit" if declaration_span is not None else "registry"
                ),
                display_type=fact.display_type,
                type_mapping=fact.type_mapping,
                source_numbering=fact.source_numbering,
            )
        )
    return tuple(statements)


def _statement_reference_facts(
    facts: list[ParsedStatementFact],
    statements: tuple[TexStatement, ...],
    aux_label_to_number: Mapping[SourceLabelKey, str],
) -> tuple[StatementReferenceFacts, ...]:
    result: list[StatementReferenceFacts] = []
    for index, (fact, statement) in enumerate(zip(facts, statements, strict=True)):
        labels: list[str] = []
        for equation in fact.contained_equations:
            for label in equation.labels:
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
                source_type=(
                    statement.display_type
                    if statement.type_mapping == "neutral"
                    else None
                ),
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


def _ownership_from_title(
    *,
    title: str | None,
    proof_position: TexDocumentPosition | None,
    label_index: Mapping[SourceLabelKey, list[TexStatement]],
) -> ProofOwnershipResolution:
    del proof_position  # Exact title claims are authoritative in either orientation.
    if not title:
        return ProofOwnershipResolution(status="none", claim_kind="none")
    explicit_commands = [
        command
        for command in scan_reference_commands(title)
        if command.kind == "label"
        and command.complete
        and command.command in _PROOF_OWNER_REFERENCE_COMMANDS
    ]
    explicit = explicit_commands[0] if explicit_commands else None
    claim_label: SourceLabelKey | None = None
    requested_type: str | None = None
    if explicit is not None:
        raw_reference = (
            title[explicit.start : explicit.end]
            if len(explicit_commands) == 1
            else title.strip()
        )
        requested_type_match = _OWNER_TYPE_SUFFIX_RE.search(title[: explicit.start])
        requested_type = (
            normalize_type(requested_type_match.group("type"))
            if requested_type_match is not None
            else None
        )
        requested_labels: list[SourceLabelKey] = []
        for command in explicit_commands:
            for raw_label in command.arguments[0].split(","):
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
        owner = candidates[0]
        owner_type = normalize_type(owner.canonical_type)
        if requested_type is not None and (
            owner_type is None
            or not proof_owner_type_is_compatible(
                claim_type=requested_type,
                owner_type=owner_type,
            )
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
        return ProofOwnershipResolution(status="none", claim_kind="none")
    assert claim_label is not None
    return ProofOwnershipResolution(
        status="resolved",
        claim_kind="source_label",
        owner_statement_id=owner.tex_id,
        method="exact_source_label",
        raw_claim=raw_reference,
        claim_labels=(claim_label,),
        claim_type=requested_type,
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
        tuple[
            TexDocumentPosition | None,
            tuple[str, int, int],
            tuple[str, str | None],
        ]
    ] = []
    for key, payload in discovered.items():
        source_file, start, _ = key
        positions = _positions_for_raw_offset(coordinates, source_file, start)
        for position in positions:
            ordered.append((position, key, payload))
        if not positions:
            ordered.append((None, key, payload))
    ordered.sort(
        key=lambda item: (
            item[0] is None,
            item[0] or TexDocumentPosition(0, 0),
            item[1][2],
        )
    )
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
        structural_owner = structural_owners.get(
            (*key, position.source_occurrence if position is not None else 0)
        )
        explicit_ownership = _ownership_from_title(
            title=title,
            proof_position=position,
            label_index=label_index,
        )
        if (
            structural_owner is not None
            and explicit_ownership.status == "resolved"
            and explicit_ownership.owner_statement_id != structural_owner.tex_id
        ):
            ownership = replace(
                explicit_ownership,
                status="failed",
                owner_statement_id=None,
                method=None,
                failure="conflicting",
            )
        elif explicit_ownership.status != "none":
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
    TexDocumentPosition | None,
]


@dataclass(frozen=True, slots=True)
class _PreparedMentionResolution:
    mention: ReferenceMention
    resolution: ReferenceResolutionResult
    span: TexSourceSpan
    chosen_target: TexReferenceTarget | None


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
            statement.document_position,
        )
        for statement in statements
    )
    owners.extend(
        (
            "proof",
            proof.proof_id,
            proof.raw_tex,
            proof.span,
            proof.document_position,
        )
        for proof in proofs
    )
    owners.sort(
        key=lambda item: (
            item[4] is None,
            item[4] or TexDocumentPosition(0, 0),
            item[0],
            item[1],
        )
    )
    return owners


def _parse_owner_mentions(
    statements: tuple[TexStatement, ...],
    proofs: tuple[TexProofCandidate, ...],
    reference_policy: ReferencePolicy,
    nonexecuted_spans: Mapping[str, list[tuple[int, int]]],
) -> dict[tuple[ReferenceOwnerKind, str], tuple[ReferenceMention, ...]]:
    source_type_names: dict[str, str] = {}
    for statement in statements:
        if statement.type_mapping != "neutral":
            continue
        discriminator = normalize_source_statement_type(statement.display_type)
        if discriminator is None:
            continue
        for surface in (statement.display_type, statement.source_environment):
            if surface:
                source_type_names[surface] = discriminator
    parsed: dict[tuple[ReferenceOwnerKind, str], tuple[ReferenceMention, ...]] = {}
    for owner_kind, owner_id, raw_tex, owner_span, _ in _reference_owners(
        statements, proofs
    ):
        relative_ignored_spans = [
            (
                max(start, owner_span.char_start) - owner_span.char_start,
                min(end, owner_span.char_end) - owner_span.char_start,
            )
            for start, end in nonexecuted_spans.get(owner_span.source_file, ())
            if start < owner_span.char_end and owner_span.char_start < end
        ]
        parsed[(owner_kind, owner_id)] = tuple(
            replace(mention, metadata=MappingProxyType(dict(mention.metadata)))
            for mention in extract_reference_mentions_from_text(
                raw_tex,
                reference_policy=reference_policy,
                source_type_names=source_type_names,
                ignored_spans=relative_ignored_spans,
            )
        )
    return parsed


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
        prepared_rows: list[_PreparedMentionResolution] = []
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
            chosen_target: TexReferenceTarget | None = None
            linked_target = resolution.target
            if resolution.status == "linked" and linked_target is not None:
                chosen_target = (
                    target_index.target_for_occurrence(
                        linked_target,
                        source_file=owner_span.source_file,
                        source_occurrence=owner_position.source_occurrence,
                        owner_position=owner_position,
                    )
                    if owner_position is not None
                    else linked_target
                )
            prepared_rows.append(
                _PreparedMentionResolution(mention, resolution, span, chosen_target)
            )

        range_groups: defaultdict[
            tuple[int, int, str], list[_PreparedMentionResolution]
        ] = defaultdict(list)
        for row in prepared_rows:
            mention = row.mention
            if mention.metadata.get("range_endpoint") is not True:
                continue
            assert mention.char_start is not None and mention.char_end is not None
            range_groups[
                (mention.char_start, mention.char_end, mention.command or "")
            ].append(row)

        range_dispositions: dict[
            tuple[int, int, str], tuple[bool, ReferenceResolutionStatus, str | None]
        ] = {}
        for key, rows in range_groups.items():
            endpoint_indices = {
                row.mention.metadata.get("range_endpoint_index") for row in rows
            }
            complete_pair = len(rows) == 2 and endpoint_indices == {0, 1}
            linked_pair = complete_pair and all(
                row.resolution.status == "linked" and row.chosen_target is not None
                for row in rows
            )
            displayable_pair = linked_pair and all(
                canonical_display_number(row.chosen_target.display_number) is not None
                for row in rows
                if row.chosen_target is not None
            )
            if displayable_pair:
                range_dispositions[key] = (True, "linked", None)
            elif any(row.resolution.reason == "ambiguous" for row in rows):
                range_dispositions[key] = (
                    False,
                    "ambiguous",
                    "range_endpoint_ambiguous",
                )
            elif any(row.resolution.status == "out_of_scope" for row in rows):
                range_dispositions[key] = (
                    False,
                    "out_of_scope",
                    "range_endpoint_out_of_scope",
                )
            elif linked_pair:
                range_dispositions[key] = (
                    False,
                    "unlinked",
                    "range_endpoint_not_displayable",
                )
            else:
                range_dispositions[key] = (
                    False,
                    "unlinked",
                    "range_endpoint_unresolved",
                )

        for row in prepared_rows:
            mention = row.mention
            resolution = row.resolution
            span = row.span
            target_ids = (
                (row.chosen_target.target_id,) if row.chosen_target is not None else ()
            )
            range_reason: str | None = None
            if mention.metadata.get("range_endpoint") is True:
                assert mention.char_start is not None and mention.char_end is not None
                range_safe, status, range_reason = range_dispositions[
                    (mention.char_start, mention.char_end, mention.command or "")
                ]
                if not range_safe:
                    target_ids = ()
            else:
                status = (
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
                    resolution_reason=range_reason or resolution.reason,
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
    owner_position: TexDocumentPosition | None,
) -> TexDocumentPosition | None:
    if owner_position is None:
        return None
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
        compilation=TexCompilationArtifacts(),
        diagnostics=_bounded_diagnostics(diagnostics),
    )


def prepare_tex_directory(
    source_root: Path,
    *,
    reference_policy: ReferencePolicy | None = None,
    compilation: TexCompilationArtifacts | None = None,
) -> PreparedTexAnalysis | None:
    """Prepare deterministic source facts without retaining ``source_root``."""

    analysis = _analyze_source_tree(source_root, compilation)
    if analysis is None:
        return None
    graph = analysis.graph
    coordinates = SourceCoordinateIndex.from_graph(graph)
    source_texts = {
        relative: analysis.files[relative].text for relative in graph.reachable_files
    }
    source_line_starts: dict[str, tuple[int, ...]] = {}
    source_lines = {
        relative: analysis.files[relative].lines for relative in graph.reachable_files
    }
    source_comment_masks = {
        relative: analysis.files[relative].bibliography_comment_mask
        for relative in graph.reachable_files
    }
    source_label_comment_masks = {
        relative: analysis.files[relative].graph_comment_mask
        for relative in graph.reachable_files
    }
    nonexecuted_spans = {
        relative: collect_latex_nonexecuted_spans(text)
        for relative, text in source_texts.items()
    }

    statement_type_discovery = discover_statement_environment_types(source_texts)
    normalized_sources: dict[str, NormalizedLatexSource] = {}
    normalized_texts: dict[str, str] = {}
    structural_scans: dict[str, LatexDocumentScan] = {}
    statement_facts: list[ParsedStatementFact] = []
    for relative in graph.reachable_files:
        raw_text = source_texts.get(relative)
        if raw_text is None:
            continue
        prepared_parse = prepare_statement_parse_input(
            raw_text,
            Path(relative),
            source_file_rel=relative,
            environment_discovery=statement_type_discovery,
        )
        normalized_source = prepared_parse.normalized_source
        structural_scan = prepared_parse.structural_scan
        normalized_sources[relative] = normalized_source
        normalized_texts[relative] = normalized_source.text
        structural_scans[relative] = structural_scan
        source_line_starts[relative] = prepared_parse.raw_line_starts
        statement_facts.extend(parse_prepared_statement_facts(prepared_parse))
    statement_facts = _expand_statement_rows(
        statement_facts,
        coordinates=coordinates,
    )
    primary_statement_number_labels = tuple(
        _primary_statement_number_label(fact, source_texts[fact.source_file_rel])
        for fact in statement_facts
    )
    effective_policy = reference_policy or ReferencePolicy()
    structural_aux = TexCompilationArtifacts()
    structural_statements = _canonical_statements(
        statement_facts,
        source_texts,
        source_line_starts,
        structural_aux,
        coordinates,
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
        nonexecuted_spans,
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
    label_occurrences = collect_raw_label_occurrences(
        source_texts,
        source_lines=source_lines,
        source_line_starts=source_line_starts,
        source_comment_masks=source_label_comment_masks,
    )
    uniquely_defined_labels = _uniquely_defined_labels(
        graph=graph,
        label_occurrences=label_occurrences,
        nonexecuted_spans=nonexecuted_spans,
    )
    non_math_label_scopes = collect_non_math_label_scopes(label_occurrences)
    reference_facts.extend(collect_non_math_label_objects(label_occurrences))
    reference_facts.extend(build_global_label_index(label_occurrences))
    reference_facts.extend(
        fact
        for facts in bibliography_registry.candidates_by_key.values()
        for fact in facts
    )
    unsupported_statement_declaration_count = (
        statement_type_discovery.unsupported_syntax_count
    )
    unsupported_diagnostic_capacity = max(0, _MAX_DIAGNOSTICS - len(graph.diagnostics))
    unsupported_diagnostic_count = min(
        unsupported_statement_declaration_count,
        unsupported_diagnostic_capacity,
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
        primary_statement_number_labels=primary_statement_number_labels,
        uniquely_defined_labels=uniquely_defined_labels,
        reference_policy=effective_policy,
        unsupported_statement_declaration_count=(
            unsupported_statement_declaration_count
        ),
        diagnostics=(
            *graph.diagnostics,
            *tuple(
                TexSourceDiagnostic(
                    code="unsupported_statement_declaration_syntax",
                    message="statement declaration used unsupported literal syntax",
                )
                for _ in range(unsupported_diagnostic_count)
            ),
        ),
    )


def _aux_marker_by_casefold(aux: TexCompilationArtifacts) -> dict[str, str | None]:
    markers: dict[str, str | None] = {}
    for key, marker in aux.bibliography_key_to_marker.items():
        folded = key.casefold()
        markers[folded] = None if folded in markers else marker
    return markers


def _enriched_reference_facts(
    prepared: PreparedTexAnalysis,
    aux: TexCompilationArtifacts,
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


def _finalized_statement_reference_facts(
    prepared: PreparedTexAnalysis,
    statements: tuple[TexStatement, ...],
    aux: TexCompilationArtifacts,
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
    aux: TexCompilationArtifacts,
    *,
    page_hints: SynctexPageHints | None = None,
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
        coordinates,
        number_labels=prepared.primary_statement_number_labels,
        uniquely_defined_labels=prepared.uniquely_defined_labels,
    )
    if page_hints is not None:
        statements = tuple(
            replace(
                statement,
                compiled_page_indices=page_hints.statement_page_indices.get(
                    statement.tex_id, ()
                ),
            )
            for statement in statements
        )
    proofs = (
        tuple(
            replace(
                proof,
                compiled_page_indices=page_hints.proof_page_indices.get(
                    proof.proof_id, ()
                ),
            )
            for proof in prepared.proof_candidates
        )
        if page_hints is not None
        else prepared.proof_candidates
    )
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
    result = TexExtractionResult(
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
        compilation=aux,
        unsupported_statement_declaration_count=(
            prepared.unsupported_statement_declaration_count
        ),
        diagnostics=_bounded_diagnostics(
            [
                *prepared.diagnostics,
                *(
                    TexSourceDiagnostic(code=code, message=code)
                    for code in aux.warning_codes
                ),
            ]
        ),
    )
    # Display projection needs finalized graph references and extraction-local
    # source/include context at the same time. Keep the renderer outside the
    # source parser while attaching its immutable result before this context is
    # discarded.
    from doc_processing.tex_source.display_projection import (
        build_tex_display_projections,
    )
    from doc_processing.tex_source.rendered_text import (
        build_rendered_tex_matching_projection,
    )

    matching_projection = build_rendered_tex_matching_projection(result)
    statement_projections, proof_projections = build_tex_display_projections(
        result,
        source_texts=prepared.source_texts,
        source_graph=prepared.graph,
        matching_projection=matching_projection,
    )

    return replace(
        result,
        rendered_matching_projection=matching_projection,
        statement_display_projections=statement_projections,
        proof_display_projections=proof_projections,
    )


def _run_optional_aux_compiler(
    source_root: Path,
    aux_compiler: AuxCompiler | None,
) -> TexCompilationArtifacts:
    if aux_compiler is None:
        return TexCompilationArtifacts()
    return aux_compiler(source_root)


class SynctexPageHintProvider(Protocol):
    """Legacy direct-test seam for supplying already computed page hints."""

    def __call__(
        self,
        *,
        source_root: Path,
        selected_root: str,
        statement_queries: tuple[SynctexSourceQuery, ...],
        proof_queries: tuple[SynctexSourceQuery, ...],
    ) -> SynctexPageHints: ...


def _run_optional_page_hint_provider(
    source_root: Path,
    prepared: PreparedTexAnalysis,
    compilation: TexCompilationArtifacts,
    provider: SynctexPageHintProvider | None,
) -> SynctexPageHints | None:
    if provider is None:
        return None
    statements = _canonical_statements(
        list(prepared.statement_facts),
        prepared.source_texts,
        prepared.source_line_starts,
        compilation,
        prepared.coordinates,
        number_labels=prepared.primary_statement_number_labels,
        uniquely_defined_labels=prepared.uniquely_defined_labels,
    )
    return provider(
        source_root=source_root,
        selected_root=prepared.graph.selected_root,
        statement_queries=tuple(
            SynctexSourceQuery(statement.tex_id, statement.span)
            for statement in statements
        ),
        proof_queries=tuple(
            SynctexSourceQuery(proof.proof_id, proof.span)
            for proof in prepared.proof_candidates
        ),
    )


def _extract_with_compiler_session(
    source_root: Path,
    *,
    timeout_seconds: float,
    cancellation_event: Event | None,
    reference_policy: ReferencePolicy | None,
    execution_backend: TexExecutionBackend | None,
) -> TexExtractionResult:
    """Run one structural extraction inside the private compiler lifetime."""

    with open_tex_compiler_session(
        source_root,
        timeout_seconds=timeout_seconds,
        cancellation_event=cancellation_event,
        execution_backend=execution_backend,
    ) as compiled:
        compilation = compiled.compilation_artifacts
        prepared = prepare_tex_directory(
            source_root,
            reference_policy=reference_policy,
            compilation=compilation,
        )
        compiled._raise_if_cancelled()
        if prepared is None:
            return _unavailable_result(
                (
                    TexSourceDiagnostic(
                        code="tex_source_missing",
                        message="source tree contains no readable TeX files",
                    ),
                )
            )
        statements = _canonical_statements(
            list(prepared.statement_facts),
            prepared.source_texts,
            prepared.source_line_starts,
            compilation,
            prepared.coordinates,
            number_labels=prepared.primary_statement_number_labels,
            uniquely_defined_labels=prepared.uniquely_defined_labels,
        )
        page_hints = compiled.query_page_hints(
            selected_root=prepared.graph.selected_root,
            statement_queries=tuple(
                SynctexSourceQuery(statement.tex_id, statement.span)
                for statement in statements
            ),
            proof_queries=tuple(
                SynctexSourceQuery(proof.proof_id, proof.span)
                for proof in prepared.proof_candidates
            ),
        )
        compiled._raise_if_cancelled()
        return finalize_tex_analysis(prepared, compilation, page_hints=page_hints)


def extract_tex_directory(
    source_root: Path,
    *,
    aux_compiler: AuxCompiler | None = None,
    page_hint_provider: SynctexPageHintProvider | None = None,
    reference_policy: ReferencePolicy | None = None,
    compiler_session_enabled: bool = False,
    compiler_timeout_seconds: float = 45.0,
    cancellation_event: Event | None = None,
    execution_backend: TexExecutionBackend | None = None,
) -> TexExtractionResult:
    """Prepare and AUX-enrich one explicit source tree."""

    if compiler_session_enabled:
        return _extract_with_compiler_session(
            source_root,
            timeout_seconds=compiler_timeout_seconds,
            cancellation_event=cancellation_event,
            reference_policy=reference_policy,
            execution_backend=execution_backend,
        )

    compilation = _run_optional_aux_compiler(source_root, aux_compiler)
    prepared = prepare_tex_directory(
        source_root,
        reference_policy=reference_policy,
        compilation=compilation,
    )
    if prepared is None:
        return _unavailable_result(
            (
                TexSourceDiagnostic(
                    code="tex_source_missing",
                    message="source tree contains no readable TeX files",
                ),
            )
        )
    page_hints = _run_optional_page_hint_provider(
        source_root,
        prepared,
        compilation,
        page_hint_provider,
    )
    return finalize_tex_analysis(prepared, compilation, page_hints=page_hints)


def extract_tex_source(
    archive_path: Path,
    workspace: Path,
    *,
    limits: ArchiveLimits | None = None,
    aux_compiler: AuxCompiler | None = None,
    page_hint_provider: SynctexPageHintProvider | None = None,
    reference_policy: ReferencePolicy | None = None,
    compiler_session_enabled: bool = False,
    compiler_timeout_seconds: float = 45.0,
    cancellation_event: Event | None = None,
    execution_backend: TexExecutionBackend | None = None,
) -> TexExtractionResult:
    """Materialize, prepare, and AUX-enrich one source payload."""

    source_root = workspace / "source"
    materialized = materialize_source_archive(archive_path, source_root, limits=limits)
    if not materialized.available:
        return _unavailable_result(
            materialized.diagnostics,
            status="invalid" if materialized.status == "invalid" else "unavailable",
        )
    assert materialized.source_root is not None
    if compiler_session_enabled:
        return _extract_with_compiler_session(
            materialized.source_root,
            timeout_seconds=compiler_timeout_seconds,
            cancellation_event=cancellation_event,
            reference_policy=reference_policy,
            execution_backend=execution_backend,
        )
    compilation = _run_optional_aux_compiler(
        materialized.source_root,
        aux_compiler,
    )
    prepared = prepare_tex_directory(
        materialized.source_root,
        reference_policy=reference_policy,
        compilation=compilation,
    )
    if prepared is None:
        return _unavailable_result(
            (
                TexSourceDiagnostic(
                    code="tex_source_missing",
                    message="source tree contains no readable TeX files",
                ),
            )
        )
    page_hints = _run_optional_page_hint_provider(
        materialized.source_root,
        prepared,
        compilation,
        page_hint_provider,
    )
    return finalize_tex_analysis(prepared, compilation, page_hints=page_hints)


__all__ = [
    "PreparedTexAnalysis",
    "TEX_EXTRACTION_SCHEMA_VERSION",
    "extract_tex_directory",
    "extract_tex_source",
    "finalize_tex_analysis",
    "prepare_tex_directory",
]
