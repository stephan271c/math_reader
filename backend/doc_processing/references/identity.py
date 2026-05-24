from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from doc_processing.latex_utils.references.expansion import expand_grouped_reference
from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical as normalize_reference_label,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import parse_absolute_reference

ReferenceIdentityCategory = Literal["statement", "equation", "semantic_locator"]


@dataclass(frozen=True, slots=True)
class ReferenceIdentity:
    category: ReferenceIdentityCategory
    signature: str
    statement_type: str | None = None
    locator: str | None = None
    citation_items: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AbsoluteReferenceIdentity:
    statement_type: str | None
    parsed_label: str | None
    target_label: str | None


def parsed_statement_identity(ref: dict[str, Any]) -> tuple[str, str] | None:
    parsed_type = normalize_type(ref.get("_parsed_type"))
    parsed_label = normalize_reference_label(ref.get("_parsed_label"))
    if not parsed_type or not parsed_label:
        parsed_type, parsed_label = parse_absolute_reference(
            ref.get("raw"),
            normalize_type_fn=normalize_type,
            normalize_reference_label_fn=normalize_reference_label,
        )
    if not parsed_type or not parsed_label:
        return None
    return parsed_type, parsed_label


def absolute_reference_identity(ref: dict[str, Any]) -> AbsoluteReferenceIdentity:
    parsed = parsed_statement_identity(ref)
    parsed_type, parsed_label = parsed if parsed is not None else (None, None)
    return AbsoluteReferenceIdentity(
        statement_type=parsed_type,
        parsed_label=parsed_label,
        target_label=normalize_reference_label(ref.get("target")),
    )


def semantic_locator_parts(ref: dict[str, Any]) -> tuple[str, str] | None:
    statement_type = normalize_type(ref.get("citation_statement_type"))
    locator = normalize_reference_label(
        ref.get("citation_statement_number") or ref.get("citation_locator")
    )
    if not statement_type or not locator:
        return None
    return statement_type, locator


def _normalized_citation_items(ref: dict[str, Any]) -> tuple[str, ...]:
    citation_items = ref.get("citation_items")
    if not isinstance(citation_items, list):
        return ()
    return tuple(
        sorted({str(item).strip() for item in citation_items if str(item).strip()})
    )


def semantic_locator_identity(ref: dict[str, Any]) -> ReferenceIdentity | None:
    parts = semantic_locator_parts(ref)
    citation_items = _normalized_citation_items(ref)
    if parts is None or not citation_items:
        return None

    statement_type, locator = parts
    citation_joined = ",".join(citation_items)
    return ReferenceIdentity(
        category="semantic_locator",
        signature=f"semantic_locator:{statement_type}|{locator}|{citation_joined}",
        statement_type=statement_type,
        locator=locator,
        citation_items=citation_items,
    )


def equation_identities(ref: dict[str, Any]) -> list[ReferenceIdentity]:
    equation_labels = ref.get("equation_labels")
    if not isinstance(equation_labels, list):
        return []

    identities: list[ReferenceIdentity] = []
    for label in equation_labels:
        normalized = normalize_reference_label(label)
        if normalized:
            identities.append(
                ReferenceIdentity(
                    category="equation",
                    signature=f"equation:{normalized}",
                    locator=normalized,
                )
            )
    return identities


def _statement_identity_from_comparable_ref(
    ref: dict[str, Any],
) -> ReferenceIdentity | None:
    parsed = parsed_statement_identity(ref)
    parsed_type, parsed_label = parsed if parsed is not None else (None, None)
    statement_type = normalize_type(
        ref.get("parsed_statement_type")
        or ref.get("_parsed_type")
        or parsed_type
        or ref.get("citation_statement_type")
    )
    locator = normalize_reference_label(
        ref.get("target")
        or ref.get("parsed_statement_number")
        or ref.get("_parsed_label")
        or parsed_label
    )
    if not statement_type or not locator:
        return None
    return ReferenceIdentity(
        category="statement",
        signature=f"statement:{statement_type}|{locator}",
        statement_type=statement_type,
        locator=locator,
    )


def comparable_reference_identities(ref: dict[str, Any]) -> list[ReferenceIdentity]:
    expanded_refs = expand_grouped_reference(ref)
    if len(expanded_refs) > 1:
        identities: list[ReferenceIdentity] = []
        for atomic_ref in expanded_refs:
            atomic_copy = dict(atomic_ref)
            if atomic_copy.get("equation_reference") and isinstance(
                atomic_copy.get("target"), str
            ):
                atomic_copy["equation_labels"] = [atomic_copy["target"]]
            identities.extend(comparable_reference_identities(atomic_copy))
        return identities

    semantic_identity = semantic_locator_identity(ref)
    if semantic_identity is not None:
        return [semantic_identity]

    equation_refs = equation_identities(ref)
    if equation_refs:
        return equation_refs

    statement_identity = _statement_identity_from_comparable_ref(ref)
    return [statement_identity] if statement_identity is not None else []


def reference_identity_to_dict(identity: ReferenceIdentity) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "category": identity.category,
        "signature": identity.signature,
    }
    if identity.statement_type is not None:
        payload["statement_type"] = identity.statement_type
    if identity.locator is not None:
        payload["locator"] = identity.locator
    if identity.citation_items:
        payload["citation_items"] = list(identity.citation_items)
    return payload


__all__ = [
    "AbsoluteReferenceIdentity",
    "ReferenceIdentity",
    "ReferenceIdentityCategory",
    "absolute_reference_identity",
    "comparable_reference_identities",
    "equation_identities",
    "parsed_statement_identity",
    "reference_identity_to_dict",
    "semantic_locator_identity",
    "semantic_locator_parts",
]
