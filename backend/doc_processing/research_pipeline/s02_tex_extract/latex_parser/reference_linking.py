"""Reference linking from extracted mention tokens to statements/ref objects."""

from __future__ import annotations

from typing import Any

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.labels import parse_typed_label_suffix
from doc_processing.latex_utils.references.mentions import extract_references_from_text
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)
from doc_processing.latex_utils.references.parsing import TAG_RE
from doc_processing.latex_utils.references.policy import ReferencePolicy
from doc_processing.latex_utils.syntax.environments import scan_latex_document
from doc_processing.latex_utils.syntax.math_spans import EQUATION_ENV_NAMES
from doc_processing.references.contracts import (
    ReferenceResolutionResult,
    reference_mention_from_payload,
)
from doc_processing.references.mention_resolver import (
    ReferenceResolutionPolicy,
    resolve_reference_mention,
)
from doc_processing.references.target_index import (
    build_statement_reference_target_index,
    enrich_tex_reference_target_index,
)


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
    target_index = build_statement_reference_target_index(
        statements,
        aux_label_to_number=aux_label_to_number,
    )
    return (
        {
            key: [target.index for target in targets]
            for key, targets in target_index.by_label.items()
        },
        {
            key: [target.index for target in targets]
            for key, targets in target_index.by_type_number.items()
        },
        {
            key: [target.index for target in targets]
            for key, targets in target_index.by_type_label_suffix.items()
        },
        {
            key: [target.index for target in targets]
            for key, targets in target_index.by_equation_number.items()
        },
        {
            key: [target.index for target in targets]
            for key, targets in target_index.by_equation_label.items()
        },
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


def _apply_canonical_resolution(
    ref: dict[str, Any],
    result: ReferenceResolutionResult,
    *,
    ref_objects: list[dict[str, Any]],
    eq_object_index: dict[tuple[str, int, str, str, str], int],
    bib_object_index: dict[str, int],
    non_math_object_index: dict[tuple[str, str, str, str, int], int],
    label_object_index: dict[tuple[str, str, str, int], int],
) -> None:
    target = result.target
    if result.status == "linked" and target is not None:
        if target.target_kind == "statement":
            _link_statement_ref(
                ref,
                target.statement_index
                if target.statement_index is not None
                else target.index,
                target.display_text or target.locator,
            )
            return

        if target.target_kind == "equation":
            candidate = dict(target.payload.get("candidate") or {})
            obj_idx = _create_or_get_equation_ref_object(
                candidate,
                matched_display_number=target.locator,
                matched_latex_label=target.label,
                ref_objects=ref_objects,
                eq_object_index=eq_object_index,
                provenance=str(target.payload.get("provenance") or "source_registry"),
            )
            _link_ref_object_ref(ref, obj_idx)
            return

        if target.target_kind == "bibliography":
            entry = dict(target.payload.get("entry") or {})
            obj_idx = _create_or_get_bib_ref_object(
                entry,
                ref_objects=ref_objects,
                bib_object_index=bib_object_index,
            )
            _link_ref_object_ref(ref, obj_idx)
            return

        if target.target_kind == "non_math":
            candidate = dict(target.payload.get("candidate") or {})
            scope_reason = str(
                target.payload.get("scope_reason")
                or result.metadata.get("scope_reason")
                or ""
            )
            obj_idx = _create_or_get_non_math_ref_object(
                candidate,
                ref_objects=ref_objects,
                non_math_object_index=non_math_object_index,
            )
            _link_non_math_ref_object_ref(ref, obj_idx, scope_reason)
            return

        if target.target_kind == "label":
            candidate = dict(target.payload.get("candidate") or {})
            obj_idx = _create_or_get_label_ref_object(
                candidate,
                ref_objects=ref_objects,
                label_object_index=label_object_index,
            )
            _link_ref_object_ref(ref, obj_idx)
            return

    reason = result.reason or "not_found"
    count = result.candidate_count
    scope_reason = result.metadata.get("scope_reason")
    if result.status == "out_of_scope":
        _mark_out_of_scope(ref, str(scope_reason or reason))
    elif scope_reason:
        _mark_non_math_orphan(ref, reason, count, str(scope_reason))
    else:
        _mark_orphan(ref, reason, count)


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
    targets = enrich_tex_reference_target_index(
        build_statement_reference_target_index(
            statements,
            aux_label_to_number=aux_label_to_number,
        ),
        equation_candidates=equation_candidates,
        bibliography_registry=bibliography_registry,
        non_math_label_scopes=non_math_label_scopes,
        non_math_label_objects=non_math_label_objects,
        aux_label_to_number=aux_label_to_number,
        aux_bib_key_to_marker=aux_bib_key_to_marker,
        global_label_index=global_label_index or {},
    )
    resolution_policy = ReferenceResolutionPolicy(
        reference_scope=reference_policy.reference_scope,
        aux_compile_available=aux_compile_available,
        allow_non_math_targets=reference_policy.reference_scope != "math",
    )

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

            mention = reference_mention_from_payload(ref_copy)
            if mention is None:
                _mark_orphan(ref_copy, "parse_failure", 0)
                resolved_refs.append(ref_copy)
                continue

            result = resolve_reference_mention(
                mention,
                targets,
                source_statement_index=statement.get("index")
                if isinstance(statement.get("index"), int)
                else None,
                policy=resolution_policy,
            )
            _apply_canonical_resolution(
                ref_copy,
                result,
                ref_objects=ref_objects,
                eq_object_index=eq_object_index,
                bib_object_index=bib_object_index,
                non_math_object_index=non_math_object_index,
                label_object_index=label_object_index,
            )
            resolved_refs.append(ref_copy)

        cleaned_refs: list[dict[str, Any]] = []
        for ref in resolved_refs:
            if _should_suppress_ref(ref, reference_policy):
                continue
            cleaned = {k: v for k, v in ref.items() if not k.startswith("_")}
            cleaned_refs.append(cleaned)
        statement["references"] = cleaned_refs

    return ref_objects
