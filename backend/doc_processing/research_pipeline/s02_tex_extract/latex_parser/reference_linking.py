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
from ..reference_linking.mention_contracts import ReferenceMention
from ..reference_linking.mention_resolver import (
    ReferenceResolutionPolicy,
    resolve_reference_mention,
)
from ..reference_linking.ref_object_registry import ReferenceObjectRegistry
from ..reference_linking.target_index import (
    StatementReferenceFacts,
    _normalized_aux_label_map,
    build_statement_reference_target_index_from_facts,
    enrich_tex_reference_target_index,
)
from ..latex_utils.references.mentions import extract_references_from_text
from ..latex_utils.syntax.environments import scan_latex_document
from ..latex_utils.syntax.math_spans import EQUATION_ENV_NAMES


def _statement_equation_scan_text(statement: dict[str, Any]) -> str:
    text_parts = [statement["statement"], statement.get("proof") or ""]
    return "\n".join(part for part in text_parts if part)


def _extract_statement_equation_numbers(
    statement: dict[str, Any],
    aux_label_to_number: dict[str, str],
) -> list[str]:
    text = _statement_equation_scan_text(statement)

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
    text = _statement_equation_scan_text(statement)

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


def _statement_equation_facts(
    statement: dict[str, Any],
    aux_label_to_number: dict[str, str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return (
        tuple(_extract_statement_equation_labels(statement)),
        tuple(_extract_statement_equation_numbers(statement, aux_label_to_number)),
    )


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
    normalized_aux_label_to_number = _normalized_aux_label_map(aux_label_to_number)
    facts = StatementReferenceFacts.from_payloads(
        statements,
        aux_label_to_number=normalized_aux_label_to_number,
        equation_fact_provider=lambda statement: _statement_equation_facts(
            dict(statement),
            normalized_aux_label_to_number,
        ),
    )
    target_index = build_statement_reference_target_index_from_facts(
        statements,
        facts,
        aux_label_to_number=normalized_aux_label_to_number,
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
    normalized_aux_label_to_number = _normalized_aux_label_map(aux_label_to_number)
    statement_facts = StatementReferenceFacts.from_payloads(
        statements,
        aux_label_to_number=normalized_aux_label_to_number,
        equation_fact_provider=lambda statement: _statement_equation_facts(
            dict(statement),
            normalized_aux_label_to_number,
        ),
    )
    targets = enrich_tex_reference_target_index(
        build_statement_reference_target_index_from_facts(
            statements,
            statement_facts,
            aux_label_to_number=normalized_aux_label_to_number,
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

    registry = ReferenceObjectRegistry()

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

            mention = ReferenceMention.from_legacy_payload(ref_copy)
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
            projected_result = result
            if result.status == "linked" and result.target is not None:
                legacy_target = registry.intern(result.target)
                if legacy_target.target_kind != "statement":
                    projected_result = replace(
                        result,
                        target=legacy_target,
                        candidate_targets=(legacy_target,),
                        candidate_count=1,
                    )
            projected = projected_result.to_legacy_payload(base_payload=ref_copy)
            ref_copy.clear()
            ref_copy.update(projected)
            resolved_refs.append(ref_copy)

        cleaned_refs: list[dict[str, Any]] = []
        for ref in resolved_refs:
            if _should_suppress_ref(ref, reference_policy):
                continue
            cleaned = {k: v for k, v in ref.items() if not k.startswith("_")}
            cleaned_refs.append(cleaned)
        statement["references"] = cleaned_refs

    return registry.ref_objects
