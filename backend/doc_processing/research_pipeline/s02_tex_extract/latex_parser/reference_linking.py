"""Reference linking from extracted mention tokens to statements/ref objects."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)
from doc_processing.latex_utils.references.parsing import TAG_RE
from doc_processing.latex_utils.references.policy import ReferencePolicy
from ..reference_linking.contracts import (
    ReferenceResolutionResult,
    ReferenceTarget,
)
from ..reference_linking.legacy_payloads import (
    reference_mention_from_payload,
    reference_resolution_to_legacy_payload,
)
from ..reference_linking.mention_resolver import (
    ReferenceResolutionPolicy,
    resolve_reference_mention,
)
from ..reference_linking.target_index import (
    StatementReferenceFacts,
    build_statement_reference_target_index_from_facts,
    enrich_tex_reference_target_index,
)
from ..latex_utils.references.mentions import extract_references_from_text
from ..latex_utils.syntax.environments import scan_latex_document
from ..latex_utils.syntax.math_spans import EQUATION_ENV_NAMES


def _dedupe_normalized(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for raw_value in values:
        normalized = normalize_reference_label_canonical(raw_value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


def _statement_text(statement: dict[str, Any]) -> str:
    text_parts = [statement["statement"], statement.get("proof") or ""]
    return "\n".join(part for part in text_parts if part)


def _statement_row_context(statement: dict[str, Any], position: int) -> str:
    if "index" not in statement:
        return f"statement row at position {position}"
    return f"statement row at position {position} (index={statement['index']!r})"


def _validate_statement_rows(statements: list[dict[str, Any]]) -> None:
    for position, statement in enumerate(statements):
        if not isinstance(statement, dict):
            raise ValueError(f"statement row at position {position} must be a mapping")
        context = _statement_row_context(statement, position)

        raw_index = statement.get("index")
        if isinstance(raw_index, bool) or not isinstance(raw_index, int):
            raise ValueError(f"{context} index must be an int")

        statement_type = statement.get("type")
        if not isinstance(statement_type, str) or not statement_type.strip():
            raise ValueError(f"{context} type must be a non-empty string")

        statement_text = statement.get("statement")
        if not isinstance(statement_text, str):
            raise ValueError(f"{context} statement must be a string")

        proof = statement.get("proof")
        if proof is not None and not isinstance(proof, str):
            raise ValueError(f"{context} proof must be string|null")


def _extract_statement_equation_numbers(
    statement: dict[str, Any],
    aux_label_to_number: dict[str, str],
) -> list[str]:
    text = _statement_text(statement)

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
    text = _statement_text(statement)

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


def build_statement_reference_facts(
    statements: list[dict[str, Any]],
    *,
    aux_label_to_number: dict[str, str],
) -> list[StatementReferenceFacts]:
    normalized_aux_map = {
        label: number
        for raw_label, raw_number in aux_label_to_number.items()
        if (label := normalize_reference_label_canonical(raw_label))
        and (number := normalize_reference_label_canonical(raw_number))
    }
    facts: list[StatementReferenceFacts] = []
    for statement in statements:
        raw_labels: list[str] = []
        if isinstance(statement.get("label"), str):
            raw_labels.append(statement["label"])
        all_labels = statement.get("_all_labels")
        if isinstance(all_labels, list):
            raw_labels.extend(str(raw) for raw in all_labels)

        labels = tuple(_dedupe_normalized(raw_labels))
        locator = None
        for label in labels:
            locator = normalized_aux_map.get(label)
            if locator:
                break
        if locator is None and isinstance(statement.get("label"), str):
            locator = statement["label"].strip() or None

        facts.append(
            StatementReferenceFacts(
                statement_index=int(statement["index"]),
                statement_type=str(statement.get("type"))
                if statement.get("type") is not None
                else None,
                locator=locator,
                labels=labels,
                equation_labels=tuple(_extract_statement_equation_labels(statement)),
                equation_numbers=tuple(
                    _extract_statement_equation_numbers(statement, normalized_aux_map)
                ),
            )
        )
    return facts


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
    facts = build_statement_reference_facts(
        statements,
        aux_label_to_number=aux_label_to_number,
    )
    target_index = build_statement_reference_target_index_from_facts(
        statements,
        facts,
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
    payload: dict[str, Any],
    ref_objects: list[dict[str, Any]],
    non_math_object_index: dict[tuple[str, str, str, str, int], int],
) -> int:
    object_type = payload["object_type"]
    latex_label = payload["latex_label"]
    source_file = payload["source_file"]
    source_file_rel = payload["source_file_rel"]
    line_number = payload["line_number"]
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
            "line_context": payload.get("line_context"),
            "content_excerpt": payload.get("content_excerpt"),
        }
    )
    non_math_object_index[key] = obj_index
    return obj_index


def _create_or_get_label_ref_object(
    payload: dict[str, Any],
    ref_objects: list[dict[str, Any]],
    label_object_index: dict[tuple[str, str, str, int], int],
) -> int:
    latex_label = payload["latex_label"]
    source_file = payload["source_file"]
    source_file_rel = payload["source_file_rel"]
    line_number = payload["line_number"]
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
            "line_context": payload.get("line_context"),
            "content_excerpt": payload.get("content_excerpt"),
        }
    )
    label_object_index[key] = obj_index
    return obj_index


def _ref_object_target(
    target: ReferenceTarget, ref_object_index: int
) -> ReferenceTarget:
    return ReferenceTarget(
        target_kind=target.target_kind,
        index=ref_object_index,
        statement_index=None,
        label=target.label,
        locator=target.locator,
        display_text=target.display_text,
        payload=target.payload,
    )


def _result_with_legacy_target(
    result: ReferenceResolutionResult,
    *,
    ref_objects: list[dict[str, Any]],
    eq_object_index: dict[tuple[str, int, str, str, str], int],
    bib_object_index: dict[str, int],
    non_math_object_index: dict[tuple[str, str, str, str, int], int],
    label_object_index: dict[tuple[str, str, str, int], int],
) -> ReferenceResolutionResult:
    target = result.target
    if result.status != "linked" or target is None or target.target_kind == "statement":
        return result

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
        legacy_target = _ref_object_target(target, obj_idx)
        return replace(
            result,
            target=legacy_target,
            candidate_targets=(legacy_target,),
            candidate_count=1,
        )

    if target.target_kind == "bibliography":
        entry = dict(target.payload.get("entry") or {})
        obj_idx = _create_or_get_bib_ref_object(
            entry,
            ref_objects=ref_objects,
            bib_object_index=bib_object_index,
        )
        legacy_target = _ref_object_target(target, obj_idx)
        return replace(
            result,
            target=legacy_target,
            candidate_targets=(legacy_target,),
            candidate_count=1,
        )

    if target.target_kind == "non_math":
        payload = target.non_math_ref_object_payload()
        obj_idx = _create_or_get_non_math_ref_object(
            payload,
            ref_objects=ref_objects,
            non_math_object_index=non_math_object_index,
        )
        legacy_target = _ref_object_target(target, obj_idx)
        return replace(
            result,
            target=legacy_target,
            candidate_targets=(legacy_target,),
            candidate_count=1,
        )

    if target.target_kind == "label":
        payload = target.label_ref_object_payload()
        obj_idx = _create_or_get_label_ref_object(
            payload,
            ref_objects=ref_objects,
            label_object_index=label_object_index,
        )
        legacy_target = _ref_object_target(target, obj_idx)
        return replace(
            result,
            target=legacy_target,
            candidate_targets=(legacy_target,),
            candidate_count=1,
        )

    return result


def _project_resolution_to_ref(
    ref: dict[str, Any],
    result: ReferenceResolutionResult,
) -> None:
    projected = reference_resolution_to_legacy_payload(result, base_payload=ref)
    ref.clear()
    ref.update(projected)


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
    _project_resolution_to_ref(
        ref,
        _result_with_legacy_target(
            result,
            ref_objects=ref_objects,
            eq_object_index=eq_object_index,
            bib_object_index=bib_object_index,
            non_math_object_index=non_math_object_index,
            label_object_index=label_object_index,
        ),
    )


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
    _validate_statement_rows(statements)
    statement_facts = build_statement_reference_facts(
        statements,
        aux_label_to_number=aux_label_to_number,
    )
    targets = enrich_tex_reference_target_index(
        build_statement_reference_target_index_from_facts(
            statements,
            statement_facts,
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
        raw_refs.extend(
            extract_references_from_text(
                statement["statement"], reference_policy=reference_policy
            )
        )
        proof = statement.get("proof")
        if proof is not None:
            raw_refs.extend(
                extract_references_from_text(proof, reference_policy=reference_policy)
            )

        resolved_refs: list[dict[str, Any]] = []
        for ref in raw_refs:
            ref_copy = dict(ref)

            if isinstance(ref_copy.get("_confidence_tier"), str):
                ref_copy["confidence_tier"] = ref_copy["_confidence_tier"]

            mention = reference_mention_from_payload(ref_copy)
            if mention is None:
                payload_keys = sorted(str(key) for key in ref_copy)
                raise ValueError(
                    "internal reference payload for statement index "
                    f"{statement.get('index')} is missing parseable raw text; "
                    f"payload_keys={payload_keys}"
                )

            result = resolve_reference_mention(
                mention,
                targets,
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
