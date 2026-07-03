"""Canonical reference identities used for dedupe and payload validation.

Identity signatures are stable, normalized keys rather than display text. The
parser accepts only signatures it can reconstruct canonically, so serialized
identity payloads cannot drift from their normalized components.
"""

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
    """Canonical target identity independent of the original reference spelling."""

    category: ReferenceIdentityCategory
    signature: str
    statement_type: str | None = None
    locator: str | None = None
    citation_items: tuple[str, ...] = ()

    @classmethod
    def statement(cls, *, statement_type: str, locator: str) -> "ReferenceIdentity":
        return cls(
            category="statement",
            signature=f"statement:{statement_type}|{locator}",
            statement_type=statement_type,
            locator=locator,
        )

    @classmethod
    def equation(cls, *, locator: str) -> "ReferenceIdentity":
        return cls(
            category="equation",
            signature=f"equation:{locator}",
            locator=locator,
        )

    @classmethod
    def semantic_locator(
        cls,
        *,
        statement_type: str,
        locator: str,
        citation_items: list[str] | tuple[str, ...],
    ) -> "ReferenceIdentity":
        normalized_citation_items = _normalize_citation_items(citation_items)
        if not normalized_citation_items:
            raise ValueError(
                "semantic locator identity requires at least one citation item"
            )
        return cls(
            category="semantic_locator",
            signature=f"semantic_locator:{statement_type}|{locator}|"
            f"{','.join(normalized_citation_items)}",
            statement_type=statement_type,
            locator=locator,
            citation_items=normalized_citation_items,
        )

    @classmethod
    def semantic_locator_from_payload(
        cls, ref: Mapping[str, Any]
    ) -> "ReferenceIdentity | None":
        parts = _extract_semantic_locator_payload(ref)
        citation_items = _normalized_citation_items(ref)
        if parts is None or not citation_items:
            return None

        statement_type, locator = parts
        return cls.semantic_locator(
            statement_type=statement_type,
            locator=locator,
            citation_items=citation_items,
        )

    @classmethod
    def equations_from_payload(
        cls, ref: Mapping[str, Any]
    ) -> list["ReferenceIdentity"]:
        equation_labels = ref.get("equation_labels")
        if not isinstance(equation_labels, list):
            return []

        identities: list[ReferenceIdentity] = []
        for label in equation_labels:
            normalized = normalize_reference_label(label)
            if normalized:
                identities.append(cls.equation(locator=normalized))
        return identities

    @classmethod
    def from_payload(
        cls,
        identity: Mapping[str, Any],
        *,
        context: str,
    ) -> "ReferenceIdentity":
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
        if (
            not isinstance(category, str)
            or category not in REFERENCE_IDENTITY_CATEGORIES
        ):
            raise ValueError(
                f"{context} category must be one of "
                f"{sorted(REFERENCE_IDENTITY_CATEGORIES)}"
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
            canonical = cls.statement(
                statement_type=_required_non_empty_string(
                    identity, "statement_type", context=context
                ),
                locator=_required_non_empty_string(
                    identity, "locator", context=context
                ),
            )
            _absent(identity, "citation_items", context=context)
        elif category == "equation":
            canonical = cls.equation(
                locator=_required_non_empty_string(
                    identity, "locator", context=context
                ),
            )
            _absent(identity, "statement_type", context=context)
            _absent(identity, "citation_items", context=context)
        else:
            canonical = cls.semantic_locator(
                statement_type=_required_non_empty_string(
                    identity, "statement_type", context=context
                ),
                locator=_required_non_empty_string(
                    identity, "locator", context=context
                ),
                citation_items=_required_non_empty_string_list(
                    identity, "citation_items", context=context
                ),
            )

        if signature != canonical.signature:
            raise ValueError(
                f"{context} signature must match canonical identity "
                f"{canonical.signature!r}"
            )
        return canonical

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "category": self.category,
            "signature": self.signature,
        }
        if self.statement_type is not None:
            payload["statement_type"] = self.statement_type
        if self.locator is not None:
            payload["locator"] = self.locator
        if self.citation_items:
            payload["citation_items"] = list(self.citation_items)
        return payload


@dataclass(frozen=True, slots=True)
class AbsoluteReferenceIdentity:
    """Normalized absolute-reference parse with target labels taking precedence."""

    statement_type: str | None
    parsed_label: str | None
    target_label: str | None

    @classmethod
    def from_parsed_payload(
        cls, ref: Mapping[str, Any]
    ) -> "AbsoluteReferenceIdentity | None":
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
        return cls(
            statement_type=parsed_type,
            parsed_label=parsed_label,
            target_label=normalize_reference_label(ref.get("target")),
        )

    @classmethod
    def from_reference_payload(
        cls, ref: Mapping[str, Any]
    ) -> "AbsoluteReferenceIdentity":
        parsed = cls.from_parsed_payload(ref)
        if parsed is not None:
            return parsed
        return cls(
            statement_type=None,
            parsed_label=None,
            target_label=normalize_reference_label(ref.get("target")),
        )

    @property
    def preferred_locator(self) -> str | None:
        return self.target_label or self.parsed_label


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


def _extract_semantic_locator_payload(ref: Mapping[str, Any]) -> tuple[str, str] | None:
    statement_type = normalize_type(ref.get("citation_statement_type"))
    locator = normalize_reference_label(
        ref.get("citation_statement_number") or ref.get("citation_locator")
    )
    if not statement_type or not locator:
        return None
    return statement_type, locator


def _normalized_citation_items(ref: Mapping[str, Any]) -> tuple[str, ...]:
    citation_items = ref.get("citation_items")
    if not isinstance(citation_items, list):
        return ()
    return _normalize_citation_items(citation_items)


def _normalize_citation_items(
    citation_items: list[str] | tuple[str, ...],
) -> tuple[str, ...]:
    return tuple(
        sorted({str(item).strip() for item in citation_items if str(item).strip()})
    )


__all__ = [
    "AbsoluteReferenceIdentity",
    "REFERENCE_IDENTITY_CATEGORIES",
    "ReferenceIdentity",
    "ReferenceIdentityCategory",
]
