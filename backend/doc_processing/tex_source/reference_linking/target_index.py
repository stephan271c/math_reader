"""Indexes over the canonical typed TeX reference targets."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import cast

from doc_processing.latex_utils.references.labels import parse_typed_label_suffix
from doc_processing.latex_utils.references.normalization import (
    SourceLabelKey,
    normalize_reference_label_canonical,
    normalize_source_statement_type,
    normalize_source_label_key,
    normalize_type,
)
from doc_processing.references.equation_locator import canonical_equation_label

from ..contracts import TexDocumentPosition, TexReferenceTarget, TexStatement


@dataclass(frozen=True, slots=True)
class StatementReferenceFacts:
    """Complete statement-owned facts used to construct reference targets."""

    statement_index: int
    statement_type: str
    locator: str | None
    source_type: str | None = None
    labels: tuple[str, ...] = ()
    equation_labels: tuple[str, ...] = ()
    equation_numbers: tuple[str, ...] = ()


type _TargetOccurrenceKey = tuple[
    str,
    str,
    str | None,
    str | None,
    str | None,
    str | None,
]


@dataclass(frozen=True, slots=True)
class _TargetOccurrences:
    candidates: tuple[TexReferenceTarget, ...]
    by_source_occurrence: dict[tuple[str, int], tuple[TexReferenceTarget, ...]]
    positioned: tuple[TexReferenceTarget, ...]
    positions: tuple[TexDocumentPosition, ...]


def _target_occurrence_key(target: TexReferenceTarget) -> _TargetOccurrenceKey:
    return (
        target.semantic_id or target.target_id,
        target.target_kind,
        target.latex_label,
        target.display_number,
        target.statement_id,
        target.bibliography_key,
    )


def _build_target_occurrences(
    targets: Sequence[TexReferenceTarget],
) -> dict[_TargetOccurrenceKey, _TargetOccurrences]:
    result: dict[_TargetOccurrenceKey, _TargetOccurrences] = {}
    _extend_target_occurrences(result, targets)
    return result


def _positioned_targets(
    targets: Sequence[TexReferenceTarget],
) -> list[TexReferenceTarget]:
    positioned = [target for target in targets if target.document_position is not None]
    # Canonical extraction emits every semantic occurrence group in document
    # order. Keep that normal build linear; independent callers with an
    # unordered group still receive the sorted predecessor representation.
    if any(
        cast(TexDocumentPosition, first.document_position)
        > cast(TexDocumentPosition, second.document_position)
        for first, second in zip(positioned, positioned[1:], strict=False)
    ):
        positioned.sort(
            key=lambda target: cast(TexDocumentPosition, target.document_position)
        )
    return positioned


def _merge_positioned_targets(
    first: Sequence[TexReferenceTarget],
    second: Sequence[TexReferenceTarget],
) -> tuple[TexReferenceTarget, ...]:
    merged: list[TexReferenceTarget] = []
    first_index = 0
    second_index = 0
    while first_index < len(first) and second_index < len(second):
        first_position = cast(TexDocumentPosition, first[first_index].document_position)
        second_position = cast(
            TexDocumentPosition, second[second_index].document_position
        )
        if first_position <= second_position:
            merged.append(first[first_index])
            first_index += 1
        else:
            merged.append(second[second_index])
            second_index += 1
    merged.extend(first[first_index:])
    merged.extend(second[second_index:])
    return tuple(merged)


def _extend_target_occurrences(
    result: dict[_TargetOccurrenceKey, _TargetOccurrences],
    targets: Sequence[TexReferenceTarget],
) -> None:
    grouped: dict[_TargetOccurrenceKey, list[TexReferenceTarget]] = defaultdict(list)
    for target in targets:
        grouped[_target_occurrence_key(target)].append(target)

    for key, added_candidates in grouped.items():
        existing = result.get(key)
        existing_by_occurrence = (
            existing.by_source_occurrence.items() if existing is not None else ()
        )
        by_source_occurrence: dict[tuple[str, int], list[TexReferenceTarget]] = (
            defaultdict(
                list,
                {
                    occurrence: list(values)
                    for occurrence, values in existing_by_occurrence
                },
            )
        )
        for target in added_candidates:
            if target.span is None or target.document_position is None:
                continue
            by_source_occurrence[
                (target.span.source_file, target.document_position.source_occurrence)
            ].append(target)
        added_positioned = _positioned_targets(added_candidates)
        positioned = (
            _merge_positioned_targets(existing.positioned, added_positioned)
            if existing is not None
            else tuple(added_positioned)
        )
        result[key] = _TargetOccurrences(
            candidates=(
                (*existing.candidates, *added_candidates)
                if existing is not None
                else tuple(added_candidates)
            ),
            by_source_occurrence={
                occurrence: tuple(values)
                for occurrence, values in by_source_occurrence.items()
            },
            positioned=positioned,
            positions=tuple(
                target.document_position
                for target in positioned
                if target.document_position is not None
            ),
        )


@dataclass(slots=True)
class ReferenceTargetIndex:
    """Resolver lookups containing only canonical target objects."""

    statements: tuple[TexStatement, ...]
    _targets: tuple[TexReferenceTarget, ...]
    by_label: dict[SourceLabelKey, list[TexReferenceTarget]]
    by_type_number: dict[tuple[str, str], list[TexReferenceTarget]]
    by_source_type_number: dict[tuple[str, str], list[TexReferenceTarget]]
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
    _targets_by_id: dict[str, TexReferenceTarget] = field(init=False, repr=False)
    _occurrences_by_semantic: dict[_TargetOccurrenceKey, _TargetOccurrences] = field(
        init=False, repr=False
    )

    def __post_init__(self) -> None:
        self._targets_by_id = {target.target_id: target for target in self._targets}
        self._occurrences_by_semantic = _build_target_occurrences(self._targets)

    @property
    def targets(self) -> tuple[TexReferenceTarget, ...]:
        return self._targets

    def add_target(self, target: TexReferenceTarget) -> TexReferenceTarget:
        """Install one target and its derived occurrence state before returning."""

        existing = self._targets_by_id.get(target.target_id)
        if existing is not None:
            return existing

        next_targets = (*self._targets, target)
        next_targets_by_id = {**self._targets_by_id, target.target_id: target}
        next_occurrences = dict(self._occurrences_by_semantic)
        _extend_target_occurrences(next_occurrences, (target,))

        self._targets = next_targets
        self._targets_by_id = next_targets_by_id
        self._occurrences_by_semantic = next_occurrences
        return target

    def _install_enrichment(
        self,
        *,
        added_targets: Sequence[TexReferenceTarget],
        equation_by_label: dict[SourceLabelKey, list[TexReferenceTarget]],
        equation_by_number: dict[str, list[TexReferenceTarget]],
        label_objects_by_label: dict[SourceLabelKey, list[TexReferenceTarget]],
        non_math_objects_by_label: dict[SourceLabelKey, list[TexReferenceTarget]],
        non_math_label_scopes: dict[SourceLabelKey, str],
        bibliography_by_key: dict[str, list[TexReferenceTarget]],
        aux_bibliography_by_key: dict[str, TexReferenceTarget],
        marker_to_bib_keys: dict[str, list[str]],
    ) -> None:
        """Publish one completed parser-target enrichment transition."""

        canonical_added = tuple(added_targets)
        next_targets = (*self._targets, *canonical_added)
        next_targets_by_id = {
            **self._targets_by_id,
            **{target.target_id: target for target in canonical_added},
        }
        next_occurrences = dict(self._occurrences_by_semantic)
        _extend_target_occurrences(next_occurrences, canonical_added)

        self._targets = next_targets
        self._targets_by_id = next_targets_by_id
        self._occurrences_by_semantic = next_occurrences
        self.equation_by_label = equation_by_label
        self.equation_by_number = equation_by_number
        self.label_objects_by_label = label_objects_by_label
        self.non_math_objects_by_label = non_math_objects_by_label
        self.non_math_label_scopes = non_math_label_scopes
        self.bibliography_by_key = bibliography_by_key
        self.aux_bibliography_by_key = aux_bibliography_by_key
        self.marker_to_bib_keys = marker_to_bib_keys

    def target_for_occurrence(
        self,
        linked_target: TexReferenceTarget,
        *,
        source_file: str,
        source_occurrence: int,
        owner_position: TexDocumentPosition,
    ) -> TexReferenceTarget:
        """Choose the concrete occurrence using the established precedence."""

        occurrences = self._occurrences_by_semantic.get(
            _target_occurrence_key(linked_target)
        )
        if occurrences is None:
            return linked_target
        matching = occurrences.by_source_occurrence.get(
            (source_file, source_occurrence)
        )
        if matching:
            return matching[0]
        predecessor = bisect_right(occurrences.positions, owner_position) - 1
        if predecessor >= 0:
            return occurrences.positioned[predecessor]
        if occurrences.positioned:
            return occurrences.positioned[0]
        return occurrences.candidates[0]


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
        normalized = canonical_equation_label(value)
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

    missing_indexes = set(range(len(canonical_statements))) - facts_by_index.keys()
    if missing_indexes:
        missing = ", ".join(str(index) for index in sorted(missing_indexes))
        raise ValueError(f"missing statement reference facts for indexes {missing}")

    targets: list[TexReferenceTarget] = []
    by_label: dict[SourceLabelKey, list[TexReferenceTarget]] = defaultdict(list)
    by_type_number: dict[tuple[str, str], list[TexReferenceTarget]] = defaultdict(list)
    by_source_type_number: dict[tuple[str, str], list[TexReferenceTarget]] = (
        defaultdict(list)
    )
    by_type_label_suffix: dict[tuple[str, str], list[TexReferenceTarget]] = defaultdict(
        list
    )
    by_equation_number: dict[str, list[TexReferenceTarget]] = defaultdict(list)
    by_equation_label: dict[SourceLabelKey, list[TexReferenceTarget]] = defaultdict(
        list
    )

    for index, statement in enumerate(canonical_statements):
        facts = facts_by_index[index]
        equation_labels = _dedupe_source_labels(facts.equation_labels)
        equation_label_set = set(equation_labels)
        labels = [
            label
            for label in _dedupe_source_labels(facts.labels)
            if label not in equation_label_set
        ]
        locator = normalize_reference_label_canonical(facts.locator)
        normalized_type = normalize_type(facts.statement_type)
        source_type = normalize_source_statement_type(facts.source_type)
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
            if source_type and resolved_number:
                by_source_type_number[(source_type, resolved_number)].append(
                    statement_target
                )
            typed_suffix = parse_typed_label_suffix(str(label))
            if normalized_type and typed_suffix and typed_suffix[0] == normalized_type:
                by_type_label_suffix[typed_suffix].append(statement_target)
        if normalized_type and locator:
            key = (normalized_type, locator)
            if statement_target not in by_type_number[key]:
                by_type_number[key].append(statement_target)
        if source_type and locator:
            source_key = (source_type, locator)
            if statement_target not in by_source_type_number[source_key]:
                by_source_type_number[source_key].append(statement_target)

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

    index = ReferenceTargetIndex(
        statements=canonical_statements,
        _targets=tuple(targets),
        by_label=dict(by_label),
        by_type_number=dict(by_type_number),
        by_source_type_number=dict(by_source_type_number),
        by_type_label_suffix=dict(by_type_label_suffix),
        by_equation_number=dict(by_equation_number),
        by_equation_label=dict(by_equation_label),
        aux_label_to_number=aux_map,
        aux_number_to_labels=_aux_number_to_labels(aux_map),
    )
    return index


def build_statement_reference_target_index(
    statements: Sequence[TexStatement],
    *,
    aux_label_to_number: Mapping[SourceLabelKey, str] | None = None,
) -> ReferenceTargetIndex:
    facts = [
        StatementReferenceFacts(
            statement_index=index,
            statement_type=statement.canonical_type,
            source_type=(
                statement.display_type if statement.type_mapping == "neutral" else None
            ),
            locator=statement.display_number,
            labels=(
                statement.source_labels
                or ((statement.latex_label,) if statement.latex_label else ())
            ),
        )
        for index, statement in enumerate(statements)
    ]
    return build_statement_reference_target_index_from_facts(
        statements,
        facts,
        aux_label_to_number=aux_label_to_number,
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

    added_targets = [
        *equation_targets,
        *label_targets,
        *non_math_targets,
        *bibliography_targets,
        *aux_bibliography_targets,
    ]
    index._install_enrichment(
        added_targets=added_targets,
        equation_by_label=dict(equation_by_label),
        equation_by_number=dict(equation_by_number),
        label_objects_by_label=dict(label_objects),
        non_math_objects_by_label=dict(non_math_objects),
        non_math_label_scopes={
            normalized: str(reason)
            for label, reason in non_math_label_scopes.items()
            if (normalized := normalize_source_label_key(label))
        },
        bibliography_by_key=dict(bibliography),
        aux_bibliography_by_key=aux_bibliography,
        marker_to_bib_keys=dict(marker_to_keys),
    )
    return index


__all__ = [
    "ReferenceTargetIndex",
    "StatementReferenceFacts",
    "build_statement_reference_target_index",
    "build_statement_reference_target_index_from_facts",
    "enrich_tex_reference_target_index",
]
