from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical as normalize_reference_label,
    normalize_type,
)
from doc_processing.latex_utils.references.parsing import parse_absolute_reference

ReferenceIdentityCategory = Literal["statement", "equation", "semantic_locator"]
REFERENCE_IDENTITY_CATEGORIES: set[ReferenceIdentityCategory] = {
    "statement",
    "equation",
    "semantic_locator",
}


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


def statement_reference_identity(
    *, statement_type: str, locator: str
) -> ReferenceIdentity:
    return ReferenceIdentity(
        category="statement",
        signature=f"statement:{statement_type}|{locator}",
        statement_type=statement_type,
        locator=locator,
    )


def equation_reference_identity(*, locator: str) -> ReferenceIdentity:
    return ReferenceIdentity(
        category="equation",
        signature=f"equation:{locator}",
        locator=locator,
    )


def semantic_locator_reference_identity(
    *,
    statement_type: str,
    locator: str,
    citation_items: list[str],
) -> ReferenceIdentity:
    return ReferenceIdentity(
        category="semantic_locator",
        signature=f"semantic_locator:{statement_type}|{locator}|"
        f"{','.join(citation_items)}",
        statement_type=statement_type,
        locator=locator,
        citation_items=tuple(citation_items),
    )


def _required_non_empty_string(
    payload: Mapping[str, Any],
    key: str,
    *,
    context: str,
) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} {key} must be a non-empty string")
    return value.strip()


def _absent(payload: Mapping[str, Any], key: str, *, context: str) -> None:
    if key in payload:
        raise ValueError(f"{context} {key} must be absent")


def _required_non_empty_string_list(
    payload: Mapping[str, Any],
    key: str,
    *,
    context: str,
) -> list[str]:
    value = payload.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context} {key} must be a non-empty string list")

    items: list[str] = []
    for item_index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"{context} {key}[{item_index}] must be a non-empty string"
            )
        items.append(item.strip())
    return items


def reference_identity_from_payload(
    identity: Mapping[str, Any],
    *,
    context: str,
) -> ReferenceIdentity:
    allowed_keys = {
        "category",
        "signature",
        "statement_type",
        "locator",
        "citation_items",
    }
    unexpected_keys = set(identity) - allowed_keys
    if unexpected_keys:
        raise ValueError(
            f"{context} has unexpected identity key(s): {sorted(unexpected_keys)}"
        )

    category = identity.get("category")
    if not isinstance(category, str) or category not in REFERENCE_IDENTITY_CATEGORIES:
        raise ValueError(
            f"{context} category must be one of {sorted(REFERENCE_IDENTITY_CATEGORIES)}"
        )

    signature = identity.get("signature")
    prefix = f"{category}:"
    if (
        not isinstance(signature, str)
        or not signature
        or not signature.startswith(prefix)
        or not signature.removeprefix(prefix)
    ):
        raise ValueError(
            f"{context} signature must be a non-empty string with {prefix!r} prefix"
        )

    if category == "statement":
        canonical = statement_reference_identity(
            statement_type=_required_non_empty_string(
                identity, "statement_type", context=context
            ),
            locator=_required_non_empty_string(identity, "locator", context=context),
        )
        _absent(identity, "citation_items", context=context)
    elif category == "equation":
        canonical = equation_reference_identity(
            locator=_required_non_empty_string(identity, "locator", context=context),
        )
        _absent(identity, "statement_type", context=context)
        _absent(identity, "citation_items", context=context)
    else:
        canonical = semantic_locator_reference_identity(
            statement_type=_required_non_empty_string(
                identity, "statement_type", context=context
            ),
            locator=_required_non_empty_string(identity, "locator", context=context),
            citation_items=_required_non_empty_string_list(
                identity, "citation_items", context=context
            ),
        )

    if signature != canonical.signature:
        raise ValueError(
            f"{context} signature must match canonical identity {canonical.signature!r}"
        )
    return canonical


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
            identities.append(equation_reference_identity(locator=normalized))
    return identities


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
    "REFERENCE_IDENTITY_CATEGORIES",
    "ReferenceIdentity",
    "ReferenceIdentityCategory",
    "absolute_reference_identity",
    "equation_identities",
    "equation_reference_identity",
    "parsed_statement_identity",
    "reference_identity_from_payload",
    "reference_identity_to_dict",
    "semantic_locator_reference_identity",
    "semantic_locator_identity",
    "semantic_locator_parts",
    "statement_reference_identity",
]
