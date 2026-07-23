"""Indexes over the canonical typed TeX reference targets."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from doc_processing.latex_utils.references.labels import parse_typed_label_suffix
from doc_processing.latex_utils.references.normalization import (
    SourceLabelKey,
    normalize_reference_label_canonical,
    normalize_source_label_key,
    normalize_type,
)

from ..contracts import TexReferenceTarget, TexStatement


StatementEquationFactProvider = Callable[
    [str, Mapping[SourceLabelKey, str]], tuple[Sequence[str], Sequence[str]]
]


@dataclass(frozen=True, slots=True)
class StatementReferenceFacts:
    """Extra lookup aliases which are not fields of a statement target."""

    statement_index: int
    statement_type: str | None = None
    locator: str | None = None
    labels: tuple[str, ...] = ()
    equation_labels: tuple[str, ...] = ()
    equation_numbers: tuple[str, ...] = ()


@dataclass(slots=True)
class ReferenceTargetIndex:
    """Resolver lookups containing only canonical target objects."""

    statements: tuple[TexStatement, ...]
    targets: list[TexReferenceTarget]
    by_label: dict[SourceLabelKey, list[TexReferenceTarget]]
    by_type_number: dict[tuple[str, str], list[TexReferenceTarget]]
    by_type_label_suffix: dict[tuple[str, str], list[TexReferenceTarget]]
    by_equation_number: dict[str, list[TexReferenceTarget]]
    by_equation_label: dict[SourceLabelKey, list[TexReferenceTarget]]
    equation_by_label: dict[SourceLabelKey, list[TexReferenceTarget]] = field(
        default_factory=dict
    )
    equation_by_number: dict[str, list[TexReferenceTarget]] = field(
        default_factory=dict
    )
    label_objects_by_label: dict[SourceLabelKey, list[TexReferenceTarget]] = field(
        default_factory=dict
    )
    non_math_objects_by_label: dict[SourceLabelKey, list[TexReferenceTarget]] = field(
        default_factory=dict
    )
    non_math_label_scopes: dict[SourceLabelKey, str] = field(default_factory=dict)
    bibliography_by_key: dict[str, list[TexReferenceTarget]] = field(
        default_factory=dict
    )
    aux_bibliography_by_key: dict[str, TexReferenceTarget] = field(default_factory=dict)
    marker_to_bib_keys: dict[str, list[str]] = field(default_factory=dict)
    aux_label_to_number: dict[SourceLabelKey, str] = field(default_factory=dict)
    aux_number_to_labels: dict[str, list[SourceLabelKey]] = field(default_factory=dict)


def _source_aux_label_map(
    aux_label_to_number: Mapping[SourceLabelKey, str],
) -> dict[SourceLabelKey, str]:
    return {
        key: value
        for raw_key, raw_value in aux_label_to_number.items()
        if (key := normalize_source_label_key(raw_key))
        and (value := normalize_reference_label_canonical(raw_value))
    }


def _aux_number_to_labels(
    aux_map: Mapping[SourceLabelKey, str],
) -> dict[str, list[SourceLabelKey]]:
    result: dict[str, list[SourceLabelKey]] = defaultdict(list)
    for label, number in aux_map.items():
        if label not in result[number]:
            result[number].append(label)
    return dict(result)


def _dedupe_normalized(values: Sequence[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        normalized = normalize_reference_label_canonical(value)
        if normalized and normalized not in result:
            result.append(normalized)
    return result


def _dedupe_source_labels(values: Sequence[str]) -> list[SourceLabelKey]:
    result: list[SourceLabelKey] = []
    for value in values:
        key = normalize_source_label_key(value)
        if key is not None and key not in result:
            result.append(key)
    return result


def build_statement_reference_target_index_from_facts(
    statements: Sequence[TexStatement],
    statement_facts: Sequence[StatementReferenceFacts],
    *,
    aux_label_to_number: Mapping[SourceLabelKey, str] | None = None,
) -> ReferenceTargetIndex:
    """Create statement and statement-local equation targets once."""

    canonical_statements = tuple(statements)
    aux_map = _source_aux_label_map(aux_label_to_number or {})
    facts_by_index: dict[int, StatementReferenceFacts] = {}
    for facts in statement_facts:
        if isinstance(facts.statement_index, bool) or not isinstance(
            facts.statement_index, int
        ):
            raise ValueError("statement reference facts require an integer index")
        if facts.statement_index in facts_by_index:
            raise ValueError(
                f"duplicate statement reference facts for index {facts.statement_index}"
            )
        if not 0 <= facts.statement_index < len(canonical_statements):
            raise ValueError(
                "statement reference facts refer to unknown statement index "
                f"{facts.statement_index}"
            )
        facts_by_index[facts.statement_index] = facts

    targets: list[TexReferenceTarget] = []
    by_label: dict[SourceLabelKey, list[TexReferenceTarget]] = defaultdict(list)
    by_type_number: dict[tuple[str, str], list[TexReferenceTarget]] = defaultdict(list)
    by_type_label_suffix: dict[tuple[str, str], list[TexReferenceTarget]] = defaultdict(
        list
    )
    by_equation_number: dict[str, list[TexReferenceTarget]] = defaultdict(list)
    by_equation_label: dict[SourceLabelKey, list[TexReferenceTarget]] = defaultdict(
        list
    )

    for index, statement in enumerate(canonical_statements):
        facts = facts_by_index.get(
            index,
            StatementReferenceFacts(
                statement_index=index,
                statement_type=statement.canonical_type,
                locator=statement.display_number,
                labels=(statement.latex_label,) if statement.latex_label else (),
            ),
        )
        equation_labels = _dedupe_source_labels(facts.equation_labels)
        equation_label_set = set(equation_labels)
        labels = [
            label
            for label in _dedupe_source_labels(facts.labels)
            if label not in equation_label_set
        ]
        locator = normalize_reference_label_canonical(
            facts.locator or statement.display_number
        )
        normalized_type = normalize_type(
            facts.statement_type or statement.canonical_type
        )
        statement_target = TexReferenceTarget(
            target_id=f"tex-target-statement-{index}",
            target_kind="statement",
            latex_label=statement.latex_label,
            display_number=statement.display_number or locator,
            statement_id=statement.tex_id,
            span=statement.span,
            raw_tex=statement.raw_tex,
            document_position=statement.document_position,
            source_file_rel=statement.span.source_file,
            line_number=statement.span.line_start,
        )
        targets.append(statement_target)
        for label in labels:
            by_label[label].append(statement_target)
            resolved_number = aux_map.get(label)
            if normalized_type and resolved_number:
                by_type_number[(normalized_type, resolved_number)].append(
                    statement_target
                )
            typed_suffix = parse_typed_label_suffix(str(label))
            if normalized_type and typed_suffix and typed_suffix[0] == normalized_type:
                by_type_label_suffix[typed_suffix].append(statement_target)
        if normalized_type and locator:
            key = (normalized_type, locator)
            if statement_target not in by_type_number[key]:
                by_type_number[key].append(statement_target)

        equation_numbers = _dedupe_normalized(facts.equation_numbers)
        claimed_numbers: set[str] = set()
        for ordinal, label in enumerate(equation_labels):
            number = aux_map.get(label)
            if number:
                claimed_numbers.add(number)
            target = TexReferenceTarget(
                target_id=f"tex-target-statement-equation-{index}-label-{ordinal}",
                target_kind="equation",
                latex_label=label,
                display_number=number,
                statement_id=statement.tex_id,
                document_position=statement.document_position,
                provenance="statement_equation",
                source_file_rel=statement.span.source_file,
                line_number=statement.span.line_start,
                content_excerpt=statement.raw_tex,
            )
            targets.append(target)
            by_equation_label[label].append(target)
            if number:
                by_equation_number[number].append(target)
        for ordinal, number in enumerate(
            item for item in equation_numbers if item not in claimed_numbers
        ):
            target = TexReferenceTarget(
                target_id=f"tex-target-statement-equation-{index}-number-{ordinal}",
                target_kind="equation",
                display_number=number,
                statement_id=statement.tex_id,
                document_position=statement.document_position,
                provenance="statement_equation",
                source_file_rel=statement.span.source_file,
                line_number=statement.span.line_start,
                content_excerpt=statement.raw_tex,
            )
            targets.append(target)
            by_equation_number[number].append(target)

    return ReferenceTargetIndex(
        statements=canonical_statements,
        targets=targets,
        by_label=dict(by_label),
        by_type_number=dict(by_type_number),
        by_type_label_suffix=dict(by_type_label_suffix),
        by_equation_number=dict(by_equation_number),
        by_equation_label=dict(by_equation_label),
        aux_label_to_number=aux_map,
        aux_number_to_labels=_aux_number_to_labels(aux_map),
    )


def build_statement_reference_target_index(
    statements: Sequence[TexStatement],
    *,
    aux_label_to_number: Mapping[SourceLabelKey, str] | None = None,
    equation_fact_provider: StatementEquationFactProvider | None = None,
    statement_label_aliases: Mapping[int, Sequence[str]] | None = None,
    statement_scan_texts: Mapping[int, str] | None = None,
) -> ReferenceTargetIndex:
    aux_map = _source_aux_label_map(aux_label_to_number or {})
    facts: list[StatementReferenceFacts] = []
    for index, statement in enumerate(statements):
        equation_labels: Sequence[str] = ()
        equation_numbers: Sequence[str] = ()
        if equation_fact_provider is not None:
            equation_labels, equation_numbers = equation_fact_provider(
                (statement_scan_texts or {}).get(index, statement.raw_tex), aux_map
            )
        facts.append(
            StatementReferenceFacts(
                statement_index=index,
                statement_type=statement.canonical_type,
                locator=statement.display_number,
                labels=tuple(
                    (statement_label_aliases or {}).get(
                        index,
                        (statement.latex_label,) if statement.latex_label else (),
                    )
                ),
                equation_labels=tuple(equation_labels),
                equation_numbers=tuple(equation_numbers),
            )
        )
    return build_statement_reference_target_index_from_facts(
        statements, facts, aux_label_to_number=aux_map
    )


def enrich_tex_reference_target_index(
    index: ReferenceTargetIndex,
    *,
    parser_targets: Sequence[TexReferenceTarget],
    non_math_label_scopes: Mapping[str, str],
) -> ReferenceTargetIndex:
    """Index canonical source-object targets without rebuilding their fields."""

    equation_targets = [
        target for target in parser_targets if target.target_kind == "equation"
    ]
    label_targets = [
        target for target in parser_targets if target.target_kind == "label"
    ]
    non_math_targets = [
        target
        for target in parser_targets
        if target.target_kind in {"non_math", "figure", "table", "section", "item"}
    ]
    bibliography_targets = [
        target
        for target in parser_targets
        if target.target_kind == "bibliography" and target.provenance != "aux_bibcite"
    ]
    aux_bibliography_targets = [
        target
        for target in parser_targets
        if target.target_kind == "bibliography" and target.provenance == "aux_bibcite"
    ]

    equation_by_label: dict[SourceLabelKey, list[TexReferenceTarget]] = defaultdict(
        list
    )
    equation_by_number: dict[str, list[TexReferenceTarget]] = defaultdict(list)
    for target in equation_targets:
        label = normalize_source_label_key(target.latex_label)
        number = normalize_reference_label_canonical(target.display_number)
        if label:
            equation_by_label[label].append(target)
        if number:
            equation_by_number[number].append(target)

    label_objects: dict[SourceLabelKey, list[TexReferenceTarget]] = defaultdict(list)
    for target in label_targets:
        label = normalize_source_label_key(target.latex_label)
        if label:
            label_objects[label].append(target)
    non_math_objects: dict[SourceLabelKey, list[TexReferenceTarget]] = defaultdict(list)
    for target in non_math_targets:
        label = normalize_source_label_key(target.latex_label)
        if label:
            non_math_objects[label].append(target)

    bibliography: dict[str, list[TexReferenceTarget]] = defaultdict(list)
    bibliography_resolution_ids: dict[str, set[str]] = defaultdict(set)
    for target in bibliography_targets:
        if target.bibliography_key:
            resolution_id = (
                target.bibliography_resolution_id
                or target.semantic_id
                or target.target_id
            )
            if (
                resolution_id
                not in bibliography_resolution_ids[target.bibliography_key]
            ):
                bibliography_resolution_ids[target.bibliography_key].add(resolution_id)
                bibliography[target.bibliography_key].append(target)
    aux_bibliography: dict[str, TexReferenceTarget] = {}
    marker_to_keys: dict[str, list[str]] = defaultdict(list)
    for target in aux_bibliography_targets:
        if not target.bibliography_key:
            continue
        aux_bibliography[target.bibliography_key] = target
        if target.citation_marker:
            marker_to_keys[target.citation_marker].append(target.bibliography_key)

    index.targets.extend(
        [
            *equation_targets,
            *label_targets,
            *non_math_targets,
            *bibliography_targets,
            *aux_bibliography_targets,
        ]
    )
    index.equation_by_label = dict(equation_by_label)
    index.equation_by_number = dict(equation_by_number)
    index.label_objects_by_label = dict(label_objects)
    index.non_math_objects_by_label = dict(non_math_objects)
    index.non_math_label_scopes = {
        normalized: str(reason)
        for label, reason in non_math_label_scopes.items()
        if (normalized := normalize_source_label_key(label))
    }
    index.bibliography_by_key = dict(bibliography)
    index.aux_bibliography_by_key = aux_bibliography
    index.marker_to_bib_keys = dict(marker_to_keys)
    return index


__all__ = [
    "ReferenceTargetIndex",
    "StatementReferenceFacts",
    "build_statement_reference_target_index",
    "build_statement_reference_target_index_from_facts",
    "enrich_tex_reference_target_index",
]
