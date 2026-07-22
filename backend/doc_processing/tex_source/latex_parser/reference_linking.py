"""Reference linking from extracted mention tokens to statements/ref objects.

This adapter bridges TeX mention parsing with the reference-linking package. It
builds resolver targets from statement rows, standalone equations, bibliography
markers, and policy-gated non-math labels, then writes legacy JSON references
back onto each statement.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from doc_processing.latex_utils.references.commands import LABEL_RE
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
)
from doc_processing.latex_utils.references.parsing import TAG_RE
from doc_processing.latex_utils.references.policy import ReferencePolicy
from ..reference_linking.mention_contracts import ReferenceMention
from ..reference_linking.contracts import ReferenceTarget
from ..reference_linking.mention_resolver import (
    ReferenceResolutionPolicy,
    resolve_reference_mention,
)
from ..reference_linking.ref_object_registry import ReferenceObjectRegistry
from ..reference_linking.target_index import (
    build_statement_reference_target_index_from_payloads,
    enrich_tex_reference_target_index,
)
from ..latex_utils.references.mentions import extract_references_from_text
from ..latex_utils.syntax.environments import scan_latex_document
from ..latex_utils.syntax.math_spans import EQUATION_ENV_NAMES


def _extract_statement_equation_numbers(
    scan_text: str,
    aux_label_to_number: Mapping[str, str],
) -> list[str]:
    numbers: list[str] = []
    for raw_tag in TAG_RE.findall(scan_text):
        normalized = normalize_reference_label_canonical(raw_tag)
        if normalized and normalized not in numbers:
            numbers.append(normalized)

    for raw_label in LABEL_RE.findall(scan_text):
        normalized_label = normalize_reference_label_canonical(raw_label)
        if not normalized_label:
            continue
        mapped = aux_label_to_number.get(normalized_label)
        if mapped and mapped not in numbers:
            numbers.append(mapped)

    return numbers


def _extract_statement_equation_labels(scan_text: str) -> list[str]:
    labels: list[str] = []
    for env in scan_latex_document(scan_text, EQUATION_ENV_NAMES).environments:
        if env.base_name not in EQUATION_ENV_NAMES:
            continue
        body = env.body(scan_text)
        for raw_label in LABEL_RE.findall(body):
            normalized = normalize_reference_label_canonical(raw_label)
            if normalized and normalized not in labels:
                labels.append(normalized)

    return labels


def _statement_equation_facts(
    scan_text: str,
    aux_label_to_number: Mapping[str, str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    return (
        tuple(_extract_statement_equation_labels(scan_text)),
        tuple(_extract_statement_equation_numbers(scan_text, aux_label_to_number)),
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
    """Return legacy statement lookup registries derived from resolver targets."""
    target_index = build_statement_reference_target_index_from_payloads(
        statements,
        aux_label_to_number=aux_label_to_number,
        equation_fact_provider=_statement_equation_facts,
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
    linked_targets: list[ReferenceTarget] | None = None,
) -> list[dict[str, Any]]:
    """Resolve extracted references and attach public payloads to statements."""
    targets = enrich_tex_reference_target_index(
        build_statement_reference_target_index_from_payloads(
            statements,
            aux_label_to_number=aux_label_to_number,
            equation_fact_provider=_statement_equation_facts,
        ),
        equation_candidates=equation_candidates,
        bibliography_registry=bibliography_registry,
        non_math_label_scopes=non_math_label_scopes,
        non_math_label_objects=non_math_label_objects,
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

        cleaned_refs: list[dict[str, Any]] = []
        for ref in raw_refs:
            base_payload = dict(ref)

            if isinstance(base_payload.get("_confidence_tier"), str):
                base_payload["confidence_tier"] = base_payload["_confidence_tier"]

            mention = ReferenceMention.from_legacy_payload(base_payload)
            if mention is None:
                payload_keys = sorted(str(key) for key in base_payload)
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
                    # Legacy ref_objects represent one concrete non-statement
                    # target; keeping all candidate alternatives here would leak
                    # resolver internals into statements.json.
                    projected_result = replace(
                        result,
                        target=legacy_target,
                        candidate_targets=(legacy_target,),
                        candidate_count=1,
                    )
            projected = projected_result.to_legacy_payload(base_payload=base_payload)
            if _should_suppress_ref(projected, reference_policy):
                continue
            cleaned = {k: v for k, v in projected.items() if not k.startswith("_")}
            cleaned_refs.append(cleaned)
        statement["references"] = cleaned_refs

    if linked_targets is not None:
        linked_targets.extend(registry.reference_targets)
    return registry.ref_objects
