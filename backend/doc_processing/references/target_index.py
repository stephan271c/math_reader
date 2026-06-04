from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.labels import parse_typed_label_suffix
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import TAG_RE
from doc_processing.latex_utils.syntax.environments import scan_latex_document
from doc_processing.latex_utils.syntax.math_spans import EQUATION_ENV_NAMES

from .contracts import ReferenceTarget


@dataclass(slots=True)
class ReferenceTargetIndex:
    statements: list[dict[str, Any]]
    by_label: dict[str, list[ReferenceTarget]]
    by_type_number: dict[tuple[str, str], list[ReferenceTarget]]
    by_type_label_suffix: dict[tuple[str, str], list[ReferenceTarget]]
    by_equation_number: dict[str, list[ReferenceTarget]]
    by_equation_label: dict[str, list[ReferenceTarget]]
    equation_by_label: dict[str, list[ReferenceTarget]] = field(default_factory=dict)
    equation_by_number: dict[str, list[ReferenceTarget]] = field(default_factory=dict)
    label_objects_by_label: dict[str, list[ReferenceTarget]] = field(
        default_factory=dict
    )
    non_math_objects_by_label: dict[str, list[ReferenceTarget]] = field(
        default_factory=dict
    )
    non_math_label_scopes: dict[str, str] = field(default_factory=dict)
    bibliography_by_key: dict[str, ReferenceTarget] = field(default_factory=dict)
    aux_bibliography_by_key: dict[str, ReferenceTarget] = field(default_factory=dict)
    marker_to_bib_keys: dict[str, list[str]] = field(default_factory=dict)
    aux_label_to_number: dict[str, str] = field(default_factory=dict)
    aux_number_to_labels: dict[str, list[str]] = field(default_factory=dict)


def _extract_statement_equation_numbers(
    statement: Mapping[str, Any],
    aux_label_to_number: Mapping[str, str],
) -> list[str]:
    text_parts = [statement.get("statement") or "", statement.get("proof") or ""]
    text = "\n".join(str(part) for part in text_parts if part)

    numbers: list[str] = []
    for raw_tag in TAG_RE.findall(text):
        normalized = normalize_reference_label_canonical(raw_tag)
        if normalized and normalized not in numbers:
            numbers.append(normalized)

    for raw_label in LABEL_RE.findall(text):
        normalized_label = normalize_reference_label_canonical(raw_label)
        if not normalized_label:
            continue
        mapped = normalize_reference_label_canonical(
            aux_label_to_number.get(normalized_label)
        )
        if mapped and mapped not in numbers:
            numbers.append(mapped)

    return numbers


def _extract_statement_equation_labels(statement: Mapping[str, Any]) -> list[str]:
    text_parts = [statement.get("statement") or "", statement.get("proof") or ""]
    text = "\n".join(str(part) for part in text_parts if part)

    labels: list[str] = []
    for env in scan_latex_document(text, EQUATION_ENV_NAMES).environments:
        if env.base_name not in EQUATION_ENV_NAMES:
            continue
        body = env.body(text)
        for raw_label in LABEL_RE.findall(body):
            normalized = normalize_reference_label_canonical(raw_label)
            if normalized and normalized not in labels:
                labels.append(normalized)

    return labels


def _primary_target_value(statement: Mapping[str, Any]) -> str | None:
    if isinstance(statement.get("_resolved_number"), str):
        return str(statement["_resolved_number"])
    if isinstance(statement.get("label"), str) and statement["label"].strip():
        return statement["label"].strip()
    return None


def _statement_target(
    statement: dict[str, Any], label: str | None = None
) -> ReferenceTarget:
    statement_index = int(statement["index"])
    display_text = _primary_target_value(statement)
    return ReferenceTarget(
        target_kind="statement",
        index=statement_index,
        statement_index=statement_index,
        label=label,
        locator=display_text,
        display_text=display_text,
        payload={"statement": statement},
    )


def build_statement_reference_target_index(
    statements: list[dict[str, Any]],
    *,
    aux_label_to_number: Mapping[str, str] | None = None,
) -> ReferenceTargetIndex:
    raw_aux_map = aux_label_to_number or {}
    aux_map = {
        key: value
        for raw_key, raw_value in raw_aux_map.items()
        if (key := normalize_reference_label_canonical(raw_key))
        and (value := normalize_reference_label_canonical(raw_value))
    }
    by_label: dict[str, list[ReferenceTarget]] = defaultdict(list)
    by_type_number: dict[tuple[str, str], list[ReferenceTarget]] = defaultdict(list)
    by_type_label_suffix: dict[tuple[str, str], list[ReferenceTarget]] = defaultdict(
        list
    )
    by_equation_number: dict[str, list[ReferenceTarget]] = defaultdict(list)
    by_equation_label: dict[str, list[ReferenceTarget]] = defaultdict(list)

    for statement in statements:
        normalized_type = normalize_type(statement.get("type"))

        raw_labels: list[str] = []
        if isinstance(statement.get("label"), str):
            raw_labels.append(statement["label"])
        all_labels = statement.get("_all_labels")
        if isinstance(all_labels, list):
            raw_labels.extend(str(raw) for raw in all_labels)

        unique_label_keys: list[str] = []
        seen_label_keys: set[str] = set()
        for raw_label in raw_labels:
            label_key = normalize_reference_label_canonical(raw_label)
            if not label_key or label_key in seen_label_keys:
                continue
            seen_label_keys.add(label_key)
            unique_label_keys.append(label_key)

            by_label[label_key].append(_statement_target(statement, label=label_key))

            if normalized_type:
                typed_suffix = parse_typed_label_suffix(label_key)
                if typed_suffix and typed_suffix[0] == normalized_type:
                    by_type_label_suffix[typed_suffix].append(
                        _statement_target(statement, label=label_key)
                    )

        for label_key in unique_label_keys:
            resolved_number = normalize_reference_label_canonical(
                aux_map.get(label_key)
            )
            if not resolved_number or not normalized_type:
                continue
            statement["_resolved_number"] = resolved_number
            by_type_number[(normalized_type, resolved_number)].append(
                _statement_target(statement, label=label_key)
            )

        equation_numbers = _extract_statement_equation_numbers(statement, aux_map)
        statement["_equation_numbers"] = equation_numbers
        for eq in equation_numbers:
            by_equation_number[eq].append(_statement_target(statement))

        equation_labels = _extract_statement_equation_labels(statement)
        statement["_equation_labels"] = equation_labels
        for eq_label in equation_labels:
            by_equation_label[eq_label].append(_statement_target(statement, eq_label))

    aux_number_to_labels: dict[str, list[str]] = defaultdict(list)
    aux_number_to_label_set: dict[str, set[str]] = defaultdict(set)
    for raw_label, raw_number in aux_map.items():
        label_key = normalize_reference_label_canonical(raw_label)
        number_key = normalize_reference_label_canonical(raw_number)
        if not label_key or not number_key:
            continue
        seen_labels = aux_number_to_label_set[number_key]
        if label_key in seen_labels:
            continue
        seen_labels.add(label_key)
        aux_number_to_labels[number_key].append(label_key)

    return ReferenceTargetIndex(
        statements=statements,
        by_label=dict(by_label),
        by_type_number=dict(by_type_number),
        by_type_label_suffix=dict(by_type_label_suffix),
        by_equation_number=dict(by_equation_number),
        by_equation_label=dict(by_equation_label),
        aux_label_to_number={key: value for key, value in aux_map.items()},
        aux_number_to_labels=dict(aux_number_to_labels),
    )


def _equation_target(
    candidate: Mapping[str, Any],
    index: int,
    *,
    label: str | None = None,
    locator: str | None = None,
    provenance: str = "source_registry",
) -> ReferenceTarget:
    return ReferenceTarget(
        target_kind="equation",
        index=index,
        label=label,
        locator=locator,
        display_text=locator or label,
        payload={"candidate": dict(candidate), "provenance": provenance},
    )


def _object_target(
    kind: str,
    candidate: Mapping[str, Any],
    index: int,
    *,
    label: str | None,
    scope_reason: str | None = None,
) -> ReferenceTarget:
    payload = {"candidate": dict(candidate)}
    if scope_reason:
        payload["scope_reason"] = scope_reason
    return ReferenceTarget(
        target_kind=kind,  # type: ignore[arg-type]
        index=index,
        label=label,
        display_text=label,
        payload=payload,
    )


def enrich_tex_reference_target_index(
    index: ReferenceTargetIndex,
    *,
    equation_candidates: Sequence[Mapping[str, Any]],
    bibliography_registry: Mapping[str, Mapping[str, str]],
    non_math_label_scopes: Mapping[str, str],
    non_math_label_objects: Mapping[str, Sequence[Mapping[str, Any]]],
    global_label_index: Mapping[str, Sequence[Mapping[str, Any]]],
    aux_label_to_number: Mapping[str, str],
    aux_bib_key_to_marker: Mapping[str, str],
) -> ReferenceTargetIndex:
    equation_by_label: dict[str, list[ReferenceTarget]] = defaultdict(list)
    equation_by_number: dict[str, list[ReferenceTarget]] = defaultdict(list)
    for eq_idx, candidate in enumerate(equation_candidates):
        for label in candidate.get("latex_labels", []):
            label_key = normalize_reference_label_canonical(label)
            if label_key:
                equation_by_label[label_key].append(
                    _equation_target(candidate, eq_idx, label=label_key)
                )
        for number in candidate.get("display_numbers", []):
            number_key = normalize_reference_label_canonical(number)
            if number_key:
                equation_by_number[number_key].append(
                    _equation_target(candidate, eq_idx, locator=number_key)
                )

    label_objects_by_label: dict[str, list[ReferenceTarget]] = defaultdict(list)
    for raw_label, candidates in global_label_index.items():
        label_key = normalize_reference_label_canonical(raw_label)
        if not label_key:
            continue
        for candidate_idx, candidate in enumerate(candidates):
            label_objects_by_label[label_key].append(
                _object_target("label", candidate, candidate_idx, label=label_key)
            )

    normalized_non_math_scopes: dict[str, str] = {}
    for raw_label, reason in non_math_label_scopes.items():
        label_key = normalize_reference_label_canonical(raw_label)
        if label_key:
            normalized_non_math_scopes[label_key] = str(reason)

    non_math_objects_by_label: dict[str, list[ReferenceTarget]] = defaultdict(list)
    for raw_label, candidates in non_math_label_objects.items():
        label_key = normalize_reference_label_canonical(raw_label)
        if not label_key:
            continue
        scope_reason = normalized_non_math_scopes.get(label_key)
        for candidate_idx, candidate in enumerate(candidates):
            non_math_objects_by_label[label_key].append(
                _object_target(
                    "non_math",
                    candidate,
                    candidate_idx,
                    label=label_key,
                    scope_reason=scope_reason,
                )
            )

    bibliography_by_key = {
        key: ReferenceTarget(
            target_kind="bibliography",
            index=idx,
            label=key,
            display_text=entry.get("citation_marker") or key,
            payload={"entry": dict(entry), "provenance": "source_registry"},
        )
        for idx, (key, entry) in enumerate(bibliography_registry.items())
    }

    aux_bibliography_by_key: dict[str, ReferenceTarget] = {}
    marker_to_bib_keys: dict[str, list[str]] = defaultdict(list)
    for idx, (key, marker) in enumerate(aux_bib_key_to_marker.items()):
        marker_to_bib_keys[str(marker)].append(key)
        aux_bibliography_by_key[key] = ReferenceTarget(
            target_kind="bibliography",
            index=idx,
            label=key,
            display_text=str(marker),
            payload={
                "entry": {
                    "bib_key": key,
                    "citation_marker": str(marker),
                    "entry_text": f"@aux{{{key}}}",
                    "source_file": "_aux",
                    "source_file_rel": "_aux",
                    "provenance": "aux_bibcite",
                },
                "provenance": "aux_bibcite",
            },
        )

    refreshed = build_statement_reference_target_index(
        index.statements,
        aux_label_to_number=aux_label_to_number,
    )
    refreshed.equation_by_label = dict(equation_by_label)
    refreshed.equation_by_number = dict(equation_by_number)
    refreshed.label_objects_by_label = dict(label_objects_by_label)
    refreshed.non_math_objects_by_label = dict(non_math_objects_by_label)
    refreshed.non_math_label_scopes = normalized_non_math_scopes
    refreshed.bibliography_by_key = bibliography_by_key
    refreshed.aux_bibliography_by_key = aux_bibliography_by_key
    refreshed.marker_to_bib_keys = dict(marker_to_bib_keys)
    return refreshed


__all__ = [
    "ReferenceTargetIndex",
    "build_statement_reference_target_index",
    "enrich_tex_reference_target_index",
]
