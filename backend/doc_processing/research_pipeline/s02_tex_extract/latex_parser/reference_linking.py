"""Reference linking from extracted mention tokens to statements/ref objects."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.labels import parse_typed_label_suffix
from doc_processing.latex_utils.references.mentions import extract_references_from_text
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
    normalize_reference_label_verbatim,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import TAG_RE, parse_equation_labels
from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.latex_utils.syntax.environments import scan_latex_document
from doc_processing.latex_utils.syntax.math_spans import EQUATION_ENV_NAMES


def _extract_statement_equation_numbers(
    statement: dict[str, Any],
    aux_label_to_number: dict[str, str],
) -> list[str]:
    text_parts = [statement.get("statement") or "", statement.get("proof") or ""]
    text = "\n".join(part for part in text_parts if part)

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


def _extract_statement_equation_labels(statement: dict[str, Any]) -> list[str]:
    text_parts = [statement.get("statement") or "", statement.get("proof") or ""]
    text = "\n".join(part for part in text_parts if part)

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


def _typed_label_suffix(label_key: str) -> tuple[str, str] | None:
    return parse_typed_label_suffix(label_key)


def build_statement_registries(
    statements: list[dict[str, Any]],
    aux_label_to_number: dict[str, str],
) -> tuple[
    dict[str, list[int]],
    dict[tuple[str, str], list[int]],
    dict[tuple[str, str], list[int]],
    dict[str, list[int]],
    dict[str, list[int]],
]:
    by_label: dict[str, list[int]] = defaultdict(list)
    by_type_number: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_type_label_suffix: dict[tuple[str, str], list[int]] = defaultdict(list)
    by_equation_number: dict[str, list[int]] = defaultdict(list)
    by_equation_label: dict[str, list[int]] = defaultdict(list)

    for statement in statements:
        index = statement["index"]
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

            by_label[label_key].append(index)

            if normalized_type:
                typed_suffix = _typed_label_suffix(label_key)
                if typed_suffix and typed_suffix[0] == normalized_type:
                    by_type_label_suffix[typed_suffix].append(index)

        for label_key in unique_label_keys:
            resolved_number = normalize_reference_label_canonical(
                aux_label_to_number.get(label_key)
            )
            if not resolved_number or not normalized_type:
                continue
            statement["_resolved_number"] = resolved_number
            by_type_number[(normalized_type, resolved_number)].append(index)

        equation_numbers = _extract_statement_equation_numbers(
            statement, aux_label_to_number
        )
        statement["_equation_numbers"] = equation_numbers
        for eq in equation_numbers:
            by_equation_number[eq].append(index)

        equation_labels = _extract_statement_equation_labels(statement)
        statement["_equation_labels"] = equation_labels
        for eq_label in equation_labels:
            by_equation_label[eq_label].append(index)

    return (
        by_label,
        by_type_number,
        by_type_label_suffix,
        by_equation_number,
        by_equation_label,
    )


def _mark_orphan(ref: dict[str, Any], reason: str, count: int) -> None:
    ref["target_collection"] = None
    ref["target_index"] = None
    ref["orphaned"] = True
    ref["orphan_reason"] = reason
    ref["candidate_count"] = count
    ref["resolution_status"] = "unlinked"
    ref["ref_scope"] = "math"
    ref["out_of_scope_reason"] = None


def _mark_out_of_scope(ref: dict[str, Any], reason: str) -> None:
    ref["target_collection"] = None
    ref["target_index"] = None
    ref["orphaned"] = True
    ref["orphan_reason"] = "out_of_scope"
    ref["candidate_count"] = 0
    ref["resolution_status"] = "out_of_scope"
    ref["ref_scope"] = "non_math"
    ref["out_of_scope_reason"] = reason


def _mark_non_math_orphan(
    ref: dict[str, Any], reason: str, count: int, scope_reason: str
) -> None:
    ref["target_collection"] = None
    ref["target_index"] = None
    ref["orphaned"] = True
    ref["orphan_reason"] = reason
    ref["candidate_count"] = count
    ref["resolution_status"] = "unlinked"
    ref["ref_scope"] = "non_math"
    ref["out_of_scope_reason"] = scope_reason


def _link_statement_ref(
    ref: dict[str, Any], statement_index: int, target_value: str | None
) -> None:
    ref["target_collection"] = "statements"
    ref["target_index"] = statement_index
    ref["target"] = target_value
    ref["orphaned"] = False
    ref["orphan_reason"] = None
    ref["candidate_count"] = 1
    ref["resolution_status"] = "linked"
    ref["ref_scope"] = "math"
    ref["out_of_scope_reason"] = None


def _link_ref_object_ref(ref: dict[str, Any], ref_object_index: int) -> None:
    ref["target_collection"] = "ref_objects"
    ref["target_index"] = ref_object_index
    ref["target"] = None
    ref["orphaned"] = False
    ref["orphan_reason"] = None
    ref["candidate_count"] = 1
    ref["resolution_status"] = "linked"
    ref["ref_scope"] = "math"
    ref["out_of_scope_reason"] = None


def _link_non_math_ref_object_ref(
    ref: dict[str, Any], ref_object_index: int, reason: str
) -> None:
    ref["target_collection"] = "ref_objects"
    ref["target_index"] = ref_object_index
    ref["target"] = None
    ref["orphaned"] = False
    ref["orphan_reason"] = None
    ref["candidate_count"] = 1
    ref["resolution_status"] = "linked"
    ref["ref_scope"] = "non_math"
    ref["out_of_scope_reason"] = reason


def _primary_target_value(statement: dict[str, Any]) -> str | None:
    if isinstance(statement.get("_resolved_number"), str):
        return statement["_resolved_number"]
    if isinstance(statement.get("label"), str) and statement["label"].strip():
        return statement["label"].strip()
    return None


def _create_or_get_equation_ref_object(
    candidate: dict[str, Any],
    *,
    matched_display_number: str | None,
    matched_latex_label: str | None,
    ref_objects: list[dict[str, Any]],
    eq_object_index: dict[tuple[str, int, str, str, str], int],
    provenance: str = "source_registry",
) -> int:
    display_number = matched_display_number or (
        candidate["display_numbers"][0] if candidate["display_numbers"] else None
    )
    latex_label = matched_latex_label or (
        candidate["latex_labels"][0] if candidate["latex_labels"] else None
    )
    source_file_rel = str(candidate.get("source_file_rel") or "")

    key = (
        source_file_rel,
        int(candidate["line_number"]),
        display_number or "",
        latex_label or "",
        str(candidate.get("source_file") or ""),
    )
    existing = eq_object_index.get(key)
    if existing is not None:
        return existing

    obj_index = len(ref_objects)
    ref_objects.append(
        {
            "index": obj_index,
            "object_type": "equation",
            "provenance": provenance,
            "display_number": display_number,
            "latex_label": latex_label,
            "source_file": candidate.get("source_file"),
            "source_file_rel": candidate.get("source_file_rel"),
            "line_number": candidate["line_number"],
            "line_context": candidate["line_context"],
            "content_excerpt": candidate["content_excerpt"],
        }
    )
    eq_object_index[key] = obj_index
    return obj_index


def _create_or_get_bib_ref_object(
    entry: dict[str, str],
    ref_objects: list[dict[str, Any]],
    bib_object_index: dict[str, int],
) -> int:
    key = entry["bib_key"]
    existing = bib_object_index.get(key)
    if existing is not None:
        return existing

    obj_index = len(ref_objects)
    ref_objects.append(
        {
            "index": obj_index,
            "object_type": "bibliography",
            "provenance": str(entry.get("provenance") or "source_registry"),
            "bib_key": entry.get("bib_key"),
            "citation_marker": entry.get("citation_marker"),
            "entry_text": entry.get("entry_text"),
            "source_file": entry.get("source_file"),
            "source_file_rel": entry.get("source_file_rel"),
        }
    )
    bib_object_index[key] = obj_index
    return obj_index


def _create_or_get_non_math_ref_object(
    candidate: dict[str, Any],
    ref_objects: list[dict[str, Any]],
    non_math_object_index: dict[tuple[str, str, str, str, int], int],
) -> int:
    object_type = str(candidate.get("object_type") or "")
    latex_label = str(candidate.get("latex_label") or "")
    source_file = str(candidate.get("source_file") or "")
    source_file_rel = str(candidate.get("source_file_rel") or "")
    line_number = int(candidate.get("line_number") or 0)
    key = (object_type, latex_label, source_file, source_file_rel, line_number)

    existing = non_math_object_index.get(key)
    if existing is not None:
        return existing

    obj_index = len(ref_objects)
    ref_objects.append(
        {
            "index": obj_index,
            "object_type": object_type,
            "provenance": "source_registry",
            "latex_label": latex_label,
            "source_file": source_file,
            "source_file_rel": source_file_rel,
            "line_number": line_number,
            "line_context": candidate.get("line_context"),
            "content_excerpt": candidate.get("content_excerpt"),
        }
    )
    non_math_object_index[key] = obj_index
    return obj_index


def _create_or_get_label_ref_object(
    candidate: dict[str, Any],
    ref_objects: list[dict[str, Any]],
    label_object_index: dict[tuple[str, str, str, int], int],
) -> int:
    latex_label = str(candidate.get("latex_label") or "")
    source_file = str(candidate.get("source_file") or "")
    source_file_rel = str(candidate.get("source_file_rel") or "")
    line_number = int(candidate.get("line_number") or 0)
    key = (latex_label, source_file, source_file_rel, line_number)

    existing = label_object_index.get(key)
    if existing is not None:
        return existing

    obj_index = len(ref_objects)
    ref_objects.append(
        {
            "index": obj_index,
            "object_type": "label",
            "provenance": "source_registry",
            "latex_label": latex_label,
            "source_file": source_file,
            "source_file_rel": source_file_rel,
            "line_number": line_number,
            "line_context": candidate.get("line_context"),
            "content_excerpt": candidate.get("content_excerpt"),
        }
    )
    label_object_index[key] = obj_index
    return obj_index


def _lookup_casefold_unique(value: str, key_map: dict[str, list[str]]) -> list[str]:
    options = key_map.get(value.casefold(), [])
    if len(options) == 1:
        return options
    if len(options) > 1:
        return options
    return []


def _aux_bibliography_entry(aux_key: str, marker: str | None) -> dict[str, str]:
    return {
        "bib_key": aux_key,
        "citation_marker": marker,
        "entry_text": f"@aux{{{aux_key}}}",
        "source_file": "_aux",
        "source_file_rel": "_aux",
        "provenance": "aux_bibcite",
    }


def _aux_equation_candidate(
    *,
    latex_label: str,
    display_number: str | None,
) -> dict[str, Any]:
    return {
        "display_numbers": [display_number] if display_number else [],
        "latex_labels": [latex_label] if latex_label else [],
        "source_file": "_aux",
        "source_file_rel": "_aux",
        "line_number": 0,
        "line_context": {"prev": "", "line": "", "next": ""},
        "content_excerpt": "",
    }


def _dedupe_preserve_order(values: list[int]) -> list[int]:
    seen: set[int] = set()
    deduped: list[int] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduped.append(value)
    return deduped


def _should_suppress_ref(
    ref: dict[str, Any], reference_policy: ReferencePolicy
) -> bool:
    if not reference_policy.suppress_low_confidence_textual_unlinked:
        return False
    if not ref.get("_textual_absolute"):
        return False
    if ref.get("resolution_status") != "unlinked":
        return False
    return ref.get("confidence_tier") == "low"


def link_references(
    statements: list[dict[str, Any]],
    *,
    equation_candidates: list[dict[str, Any]],
    bibliography_registry: dict[str, dict[str, str]],
    non_math_label_scopes: dict[str, str],
    non_math_label_objects: dict[str, list[dict[str, Any]]],
    aux_label_to_number: dict[str, str],
    aux_bib_key_to_marker: dict[str, str],
    aux_compile_available: bool,
    reference_policy: ReferencePolicy,
    global_label_index: dict[str, list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    (
        statement_by_label,
        statement_by_type_number,
        statement_by_type_label_suffix,
        statement_by_equation_number,
        statement_by_equation_label,
    ) = build_statement_registries(statements, aux_label_to_number)

    equation_by_label: dict[str, list[int]] = defaultdict(list)
    equation_by_number: dict[str, list[int]] = defaultdict(list)
    for eq_idx, candidate in enumerate(equation_candidates):
        for label in candidate.get("latex_labels", []):
            label_key = normalize_reference_label_canonical(label)
            if label_key:
                equation_by_label[label_key].append(eq_idx)
        for number in candidate.get("display_numbers", []):
            number_key = normalize_reference_label_canonical(number)
            if number_key:
                equation_by_number[number_key].append(eq_idx)

    marker_to_bib_keys: dict[str, list[str]] = defaultdict(list)
    for key, marker in aux_bib_key_to_marker.items():
        marker_to_bib_keys[marker].append(key)

    aux_number_to_labels: dict[str, list[str]] = defaultdict(list)
    aux_number_to_label_set: dict[str, set[str]] = defaultdict(set)
    for raw_label, raw_number in aux_label_to_number.items():
        label_key = normalize_reference_label_canonical(raw_label)
        number_key = normalize_reference_label_canonical(raw_number)
        if not label_key or not number_key:
            continue
        seen_labels = aux_number_to_label_set[number_key]
        if label_key in seen_labels:
            continue
        seen_labels.add(label_key)
        aux_number_to_labels[number_key].append(label_key)

    bib_keys_by_casefold: dict[str, list[str]] = defaultdict(list)
    for key in bibliography_registry:
        bib_keys_by_casefold[key.casefold()].append(key)
    aux_bib_keys_by_casefold: dict[str, list[str]] = defaultdict(list)
    for key in aux_bib_key_to_marker:
        aux_bib_keys_by_casefold[key.casefold()].append(key)

    label_index = global_label_index or {}

    ref_objects: list[dict[str, Any]] = []
    eq_object_index: dict[tuple[str, int, str, str, str], int] = {}
    bib_object_index: dict[str, int] = {}
    non_math_object_index: dict[tuple[str, str, str, str, int], int] = {}
    label_object_index: dict[tuple[str, str, str, int], int] = {}

    for statement in statements:
        raw_refs: list[dict[str, Any]] = []
        if isinstance(statement.get("statement"), str):
            raw_refs.extend(
                extract_references_from_text(
                    statement["statement"], reference_policy=reference_policy
                )
            )
        if isinstance(statement.get("proof"), str):
            raw_refs.extend(
                extract_references_from_text(
                    statement["proof"], reference_policy=reference_policy
                )
            )

        resolved_refs: list[dict[str, Any]] = []
        for ref in raw_refs:
            ref_copy = dict(ref)

            if isinstance(ref_copy.get("_confidence_tier"), str):
                ref_copy["confidence_tier"] = ref_copy["_confidence_tier"]

            if ref_copy.get("kind") == "absolute":
                parsed_type = ref_copy.get("_parsed_type")
                parsed_label = ref_copy.get("_parsed_label")
                command_label = ref_copy.get("_ref_label")
                parsed_label_key = normalize_reference_label_canonical(parsed_label)
                command_label_key = normalize_reference_label_canonical(command_label)
                is_command_ref = isinstance(
                    ref_copy.get("_command"), str
                ) and isinstance(command_label_key, str)

                if is_command_ref and isinstance(command_label_key, str):
                    statement_candidates = statement_by_label.get(command_label_key, [])
                    if len(statement_candidates) == 1:
                        target_stmt = statements[statement_candidates[0]]
                        _link_statement_ref(
                            ref_copy,
                            statement_candidates[0],
                            _primary_target_value(target_stmt),
                        )
                        resolved_refs.append(ref_copy)
                        continue
                    if len(statement_candidates) > 1:
                        _mark_orphan(ref_copy, "ambiguous", len(statement_candidates))
                        resolved_refs.append(ref_copy)
                        continue

                    statement_eq_candidates = statement_by_equation_label.get(
                        command_label_key, []
                    )
                    if len(statement_eq_candidates) == 1:
                        target_stmt = statements[statement_eq_candidates[0]]
                        _link_statement_ref(
                            ref_copy,
                            statement_eq_candidates[0],
                            _primary_target_value(target_stmt),
                        )
                        resolved_refs.append(ref_copy)
                        continue
                    if len(statement_eq_candidates) > 1:
                        _mark_orphan(
                            ref_copy, "ambiguous", len(statement_eq_candidates)
                        )
                        resolved_refs.append(ref_copy)
                        continue

                    equation_candidates_by_label = equation_by_label.get(
                        command_label_key, []
                    )
                    if len(equation_candidates_by_label) == 1:
                        eq_candidate = equation_candidates[
                            equation_candidates_by_label[0]
                        ]
                        obj_idx = _create_or_get_equation_ref_object(
                            eq_candidate,
                            matched_display_number=None,
                            matched_latex_label=command_label,
                            ref_objects=ref_objects,
                            eq_object_index=eq_object_index,
                        )
                        _link_ref_object_ref(ref_copy, obj_idx)
                        resolved_refs.append(ref_copy)
                        continue
                    if len(equation_candidates_by_label) > 1:
                        _mark_orphan(
                            ref_copy, "ambiguous", len(equation_candidates_by_label)
                        )
                        resolved_refs.append(ref_copy)
                        continue

                    non_math_reason = non_math_label_scopes.get(command_label_key)
                    if non_math_reason is not None:
                        if reference_policy.reference_scope == "math":
                            _mark_out_of_scope(ref_copy, non_math_reason)
                            resolved_refs.append(ref_copy)
                            continue

                        candidates = non_math_label_objects.get(command_label_key, [])
                        if len(candidates) == 1:
                            obj_idx = _create_or_get_non_math_ref_object(
                                candidates[0],
                                ref_objects=ref_objects,
                                non_math_object_index=non_math_object_index,
                            )
                            _link_non_math_ref_object_ref(
                                ref_copy, obj_idx, non_math_reason
                            )
                            resolved_refs.append(ref_copy)
                            continue
                        if len(candidates) > 1:
                            _mark_non_math_orphan(
                                ref_copy, "ambiguous", len(candidates), non_math_reason
                            )
                            resolved_refs.append(ref_copy)
                            continue

                        _mark_out_of_scope(ref_copy, non_math_reason)
                        resolved_refs.append(ref_copy)
                        continue

                    label_candidates = label_index.get(command_label_key, [])
                    if len(label_candidates) == 1:
                        obj_idx = _create_or_get_label_ref_object(
                            label_candidates[0],
                            ref_objects=ref_objects,
                            label_object_index=label_object_index,
                        )
                        _link_ref_object_ref(ref_copy, obj_idx)
                        resolved_refs.append(ref_copy)
                        continue
                    if len(label_candidates) > 1:
                        _mark_orphan(ref_copy, "ambiguous", len(label_candidates))
                        resolved_refs.append(ref_copy)
                        continue

                    if str(ref_copy.get("_command") or "").lower() == "eqref":
                        aux_display_number = normalize_reference_label_canonical(
                            aux_label_to_number.get(command_label_key)
                        )
                        if aux_display_number:
                            aux_candidate = _aux_equation_candidate(
                                latex_label=command_label_key,
                                display_number=aux_display_number,
                            )
                            obj_idx = _create_or_get_equation_ref_object(
                                aux_candidate,
                                matched_display_number=aux_display_number,
                                matched_latex_label=command_label_key,
                                ref_objects=ref_objects,
                                eq_object_index=eq_object_index,
                                provenance="aux_label",
                            )
                            _link_ref_object_ref(ref_copy, obj_idx)
                            resolved_refs.append(ref_copy)
                            continue

                if (
                    not is_command_ref
                    and isinstance(parsed_type, str)
                    and isinstance(parsed_label_key, str)
                ):
                    type_number_candidates = statement_by_type_number.get(
                        (parsed_type, parsed_label_key), []
                    )
                    if len(type_number_candidates) == 1:
                        target_stmt = statements[type_number_candidates[0]]
                        _link_statement_ref(
                            ref_copy,
                            type_number_candidates[0],
                            _primary_target_value(target_stmt),
                        )
                        resolved_refs.append(ref_copy)
                        continue
                    if len(type_number_candidates) > 1:
                        _mark_orphan(ref_copy, "ambiguous", len(type_number_candidates))
                        resolved_refs.append(ref_copy)
                        continue

                    suffix_candidates = statement_by_type_label_suffix.get(
                        (parsed_type, parsed_label_key), []
                    )
                    if len(suffix_candidates) == 1:
                        target_stmt = statements[suffix_candidates[0]]
                        _link_statement_ref(
                            ref_copy,
                            suffix_candidates[0],
                            _primary_target_value(target_stmt),
                        )
                        resolved_refs.append(ref_copy)
                        continue
                    if len(suffix_candidates) > 1:
                        _mark_orphan(ref_copy, "ambiguous", len(suffix_candidates))
                        resolved_refs.append(ref_copy)
                        continue

                equation_labels = ref_copy.get("_equation_labels")
                if not isinstance(equation_labels, list) or not equation_labels:
                    equation_labels = parse_equation_labels(
                        str(ref_copy.get("raw") or ""),
                        normalize_reference_label_fn=normalize_reference_label_verbatim,
                    )

                if equation_labels:
                    eq_label = normalize_reference_label_canonical(equation_labels[0])
                    if eq_label:
                        stmt_candidates = statement_by_equation_number.get(eq_label, [])
                        if len(stmt_candidates) == 1:
                            target_stmt = statements[stmt_candidates[0]]
                            _link_statement_ref(
                                ref_copy,
                                stmt_candidates[0],
                                _primary_target_value(target_stmt),
                            )
                            resolved_refs.append(ref_copy)
                            continue
                        if len(stmt_candidates) > 1:
                            _mark_orphan(ref_copy, "ambiguous", len(stmt_candidates))
                            resolved_refs.append(ref_copy)
                            continue

                        eq_candidates = equation_by_number.get(eq_label, [])
                        if len(eq_candidates) == 1:
                            eq_candidate = equation_candidates[eq_candidates[0]]
                            obj_idx = _create_or_get_equation_ref_object(
                                eq_candidate,
                                matched_display_number=eq_label,
                                matched_latex_label=None,
                                ref_objects=ref_objects,
                                eq_object_index=eq_object_index,
                            )
                            _link_ref_object_ref(ref_copy, obj_idx)
                            resolved_refs.append(ref_copy)
                            continue
                        if len(eq_candidates) > 1:
                            _mark_orphan(ref_copy, "ambiguous", len(eq_candidates))
                            resolved_refs.append(ref_copy)
                            continue

                        aux_label_keys = aux_number_to_labels.get(eq_label, [])
                        if aux_label_keys:
                            aux_statement_candidates: list[int] = []
                            for label_key in aux_label_keys:
                                aux_statement_candidates.extend(
                                    statement_by_label.get(label_key, [])
                                )
                            aux_statement_candidates = _dedupe_preserve_order(
                                aux_statement_candidates
                            )
                            if len(aux_statement_candidates) == 1:
                                target_stmt = statements[aux_statement_candidates[0]]
                                _link_statement_ref(
                                    ref_copy,
                                    aux_statement_candidates[0],
                                    _primary_target_value(target_stmt),
                                )
                                resolved_refs.append(ref_copy)
                                continue
                            if len(aux_statement_candidates) > 1:
                                _mark_orphan(
                                    ref_copy, "ambiguous", len(aux_statement_candidates)
                                )
                                resolved_refs.append(ref_copy)
                                continue

                            aux_statement_eq_candidates: list[int] = []
                            for label_key in aux_label_keys:
                                aux_statement_eq_candidates.extend(
                                    statement_by_equation_label.get(label_key, [])
                                )
                            aux_statement_eq_candidates = _dedupe_preserve_order(
                                aux_statement_eq_candidates
                            )
                            if len(aux_statement_eq_candidates) == 1:
                                target_stmt = statements[aux_statement_eq_candidates[0]]
                                _link_statement_ref(
                                    ref_copy,
                                    aux_statement_eq_candidates[0],
                                    _primary_target_value(target_stmt),
                                )
                                resolved_refs.append(ref_copy)
                                continue
                            if len(aux_statement_eq_candidates) > 1:
                                _mark_orphan(
                                    ref_copy,
                                    "ambiguous",
                                    len(aux_statement_eq_candidates),
                                )
                                resolved_refs.append(ref_copy)
                                continue

                            aux_equation_candidates: list[int] = []
                            equation_label_for_idx: dict[int, str] = {}
                            for label_key in aux_label_keys:
                                for eq_idx in equation_by_label.get(label_key, []):
                                    aux_equation_candidates.append(eq_idx)
                                    if eq_idx not in equation_label_for_idx:
                                        equation_label_for_idx[eq_idx] = label_key
                            aux_equation_candidates = _dedupe_preserve_order(
                                aux_equation_candidates
                            )
                            if len(aux_equation_candidates) == 1:
                                eq_idx = aux_equation_candidates[0]
                                eq_candidate = equation_candidates[eq_idx]
                                obj_idx = _create_or_get_equation_ref_object(
                                    eq_candidate,
                                    matched_display_number=eq_label,
                                    matched_latex_label=equation_label_for_idx.get(
                                        eq_idx
                                    ),
                                    ref_objects=ref_objects,
                                    eq_object_index=eq_object_index,
                                )
                                _link_ref_object_ref(ref_copy, obj_idx)
                                resolved_refs.append(ref_copy)
                                continue
                            if len(aux_equation_candidates) > 1:
                                _mark_orphan(
                                    ref_copy, "ambiguous", len(aux_equation_candidates)
                                )
                                resolved_refs.append(ref_copy)
                                continue

                            aux_label_candidates: list[dict[str, Any]] = []
                            seen_label_candidates: set[tuple[str, str, int]] = set()
                            for label_key in aux_label_keys:
                                for candidate in label_index.get(label_key, []):
                                    dedupe_key = (
                                        str(candidate.get("latex_label") or ""),
                                        str(
                                            candidate.get("source_file_rel")
                                            or candidate.get("source_file")
                                            or ""
                                        ),
                                        int(candidate.get("line_number") or 0),
                                    )
                                    if dedupe_key in seen_label_candidates:
                                        continue
                                    seen_label_candidates.add(dedupe_key)
                                    aux_label_candidates.append(candidate)

                            if len(aux_label_candidates) == 1:
                                obj_idx = _create_or_get_label_ref_object(
                                    aux_label_candidates[0],
                                    ref_objects=ref_objects,
                                    label_object_index=label_object_index,
                                )
                                _link_ref_object_ref(ref_copy, obj_idx)
                                resolved_refs.append(ref_copy)
                                continue
                            if len(aux_label_candidates) > 1:
                                _mark_orphan(
                                    ref_copy, "ambiguous", len(aux_label_candidates)
                                )
                                resolved_refs.append(ref_copy)
                                continue

                        _mark_orphan(ref_copy, "not_found", 0)
                        resolved_refs.append(ref_copy)
                        continue

                if is_command_ref and not aux_compile_available:
                    _mark_orphan(ref_copy, "compile_unavailable", 0)
                else:
                    _mark_orphan(ref_copy, "not_found", 0)

                resolved_refs.append(ref_copy)
                continue

            if ref_copy.get("kind") == "semantic":
                citation_item = ref_copy.get("_citation_item")
                bib_entry: dict[str, str] | None = None
                candidate_keys: list[str] = []
                aux_candidate_keys: list[str] = []

                if isinstance(citation_item, str) and citation_item:
                    if citation_item in bibliography_registry:
                        candidate_keys = [citation_item]
                    else:
                        casefold_candidates = _lookup_casefold_unique(
                            citation_item, bib_keys_by_casefold
                        )
                        if casefold_candidates:
                            candidate_keys = casefold_candidates
                        elif (
                            citation_item.isdigit()
                            and citation_item in marker_to_bib_keys
                        ):
                            candidate_keys = marker_to_bib_keys[citation_item]
                        elif citation_item.startswith("[") and citation_item.endswith(
                            "]"
                        ):
                            token = citation_item.strip("[]")
                            if token in bibliography_registry:
                                candidate_keys = [token]
                            else:
                                candidate_keys = _lookup_casefold_unique(
                                    token, bib_keys_by_casefold
                                )

                    if citation_item in aux_bib_key_to_marker:
                        aux_candidate_keys = [citation_item]
                    else:
                        aux_casefold_candidates = _lookup_casefold_unique(
                            citation_item, aux_bib_keys_by_casefold
                        )
                        if aux_casefold_candidates:
                            aux_candidate_keys = aux_casefold_candidates
                        elif (
                            citation_item.isdigit()
                            and citation_item in marker_to_bib_keys
                        ):
                            aux_candidate_keys = marker_to_bib_keys[citation_item]
                        elif citation_item.startswith("[") and citation_item.endswith(
                            "]"
                        ):
                            token = citation_item.strip("[]")
                            if token in aux_bib_key_to_marker:
                                aux_candidate_keys = [token]
                            else:
                                aux_candidate_keys = _lookup_casefold_unique(
                                    token, aux_bib_keys_by_casefold
                                )

                if len(candidate_keys) == 1:
                    bib_entry = bibliography_registry.get(candidate_keys[0])
                elif len(candidate_keys) > 1:
                    _mark_orphan(ref_copy, "ambiguous", len(candidate_keys))
                    resolved_refs.append(ref_copy)
                    continue

                if bib_entry is not None:
                    obj_idx = _create_or_get_bib_ref_object(
                        bib_entry,
                        ref_objects=ref_objects,
                        bib_object_index=bib_object_index,
                    )
                    _link_ref_object_ref(ref_copy, obj_idx)
                elif len(aux_candidate_keys) == 1:
                    aux_key = aux_candidate_keys[0]
                    aux_entry = _aux_bibliography_entry(
                        aux_key, aux_bib_key_to_marker.get(aux_key)
                    )
                    obj_idx = _create_or_get_bib_ref_object(
                        aux_entry,
                        ref_objects=ref_objects,
                        bib_object_index=bib_object_index,
                    )
                    _link_ref_object_ref(ref_copy, obj_idx)
                elif len(aux_candidate_keys) > 1:
                    _mark_orphan(ref_copy, "ambiguous", len(aux_candidate_keys))
                else:
                    _mark_orphan(ref_copy, "not_found", 0)

                resolved_refs.append(ref_copy)
                continue

            _mark_orphan(ref_copy, "not_found", 0)
            resolved_refs.append(ref_copy)

        cleaned_refs: list[dict[str, Any]] = []
        for ref in resolved_refs:
            if _should_suppress_ref(ref, reference_policy):
                continue
            cleaned = {k: v for k, v in ref.items() if not k.startswith("_")}
            cleaned_refs.append(cleaned)
        statement["references"] = cleaned_refs

    return ref_objects
