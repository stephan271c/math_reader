"""Normalized reference mention contract with legacy payload adapters.

The serialized mention shape is still the extractor's legacy dict: public keys
such as ``raw``/``kind`` coexist with private parser fields prefixed by ``_``.
This module keeps those fields round-trippable while exposing typed mentions to
the resolver.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast


ReferenceMentionKind = Literal["absolute", "semantic", "unknown"]


def _string_or_none(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _string_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        stripped = value.strip()
        return (stripped,) if stripped else ()
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(str(item).strip() for item in value if str(item).strip())


@dataclass(frozen=True, slots=True)
class ReferenceMention:
    """Resolver-facing mention parsed from an extracted reference payload."""

    raw_text: str
    kind: ReferenceMentionKind
    ref_type: str | None = None
    locator: str | None = None
    label: str | None = None
    command: str | None = None
    citation: str | None = None
    citation_items: tuple[str, ...] = ()
    equation_labels: tuple[str, ...] = ()
    confidence_tier: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_legacy_payload(
        cls,
        payload: Mapping[str, Any],
    ) -> ReferenceMention | None:
        """Parse one legacy reference dict without repairing malformed mentions."""
        raw_text = _string_or_none(payload.get("raw"))
        if raw_text is None:
            return None

        raw_kind = _string_or_none(payload.get("kind"))
        kind: ReferenceMentionKind
        if raw_kind in {"absolute", "semantic"}:
            kind = cast(ReferenceMentionKind, raw_kind)
        else:
            kind = "unknown"

        citation_items = _string_tuple(
            payload.get("citation_items") or payload.get("_citation_items")
        )
        citation_item = _string_or_none(payload.get("_citation_item"))
        if citation_item and citation_item not in citation_items:
            citation_items = (*citation_items, citation_item)

        metadata: dict[str, Any] = {}
        for key, value in payload.items():
            if key.startswith("_"):
                metadata[key] = value
        for key in (
            "citation_items",
            "citation_statement_type",
            "citation_statement_number",
            "citation_locator",
            "citation_statement_name",
        ):
            if key in payload:
                metadata[key] = payload.get(key)
        if "target" in payload:
            metadata["target"] = payload.get("target")

        return cls(
            raw_text=raw_text,
            kind=kind,
            ref_type=_string_or_none(
                payload.get("_parsed_type") or payload.get("citation_statement_type")
            ),
            locator=_string_or_none(
                payload.get("_parsed_label")
                or payload.get("citation_statement_number")
                or payload.get("citation_locator")
                or payload.get("target")
            ),
            label=_string_or_none(payload.get("_ref_label")),
            command=_string_or_none(payload.get("_command")),
            citation=_string_or_none(payload.get("citation")),
            citation_items=citation_items,
            equation_labels=_string_tuple(
                payload.get("_equation_labels") or payload.get("equation_labels")
            ),
            confidence_tier=_string_or_none(
                payload.get("_confidence_tier") or payload.get("confidence_tier")
            ),
            metadata=metadata,
        )

    def to_legacy_payload(self) -> dict[str, Any]:
        """Serialize to the extractor payload shape consumed by downstream stages."""
        payload: dict[str, Any] = {
            "raw": self.raw_text,
            "kind": self.kind,
            "citation": self.citation,
            "target": self.metadata.get("target"),
        }
        if self.kind == "semantic":
            if self.ref_type is not None:
                payload["citation_statement_type"] = self.metadata.get(
                    "citation_statement_type", self.ref_type
                )
            if "citation_statement_number" in self.metadata:
                payload["citation_statement_number"] = self.metadata[
                    "citation_statement_number"
                ]
            elif self.locator is not None and "citation_locator" not in self.metadata:
                payload["citation_statement_number"] = self.locator
            if "citation_locator" in self.metadata:
                payload["citation_locator"] = self.metadata["citation_locator"]
            elif self.locator is not None:
                payload["citation_locator"] = self.locator
            if "citation_statement_name" in self.metadata:
                payload["citation_statement_name"] = self.metadata[
                    "citation_statement_name"
                ]
        elif self.ref_type is not None:
            payload["_parsed_type"] = self.ref_type
        if (
            self.kind != "semantic"
            and self.locator is not None
            and self.command is None
        ):
            payload["_parsed_label"] = self.locator
            payload["target"] = self.locator
        if self.label is not None:
            payload["_ref_label"] = self.label
        if self.command is not None:
            payload["_command"] = self.command
        if self.citation_items:
            first_citation_item = next(iter(self.citation_items))
            if "citation_items" in self.metadata:
                payload["citation_items"] = list(self.citation_items)
            elif len(self.citation_items) > 1:
                payload["_citation_items"] = list(self.citation_items)
            payload["_citation_item"] = first_citation_item
        if self.equation_labels:
            payload["_equation_labels"] = list(self.equation_labels)
        if self.confidence_tier is not None:
            payload["_confidence_tier"] = self.confidence_tier
        for key, value in self.metadata.items():
            if key.startswith("_"):
                payload[key] = value
        return payload


__all__ = [
    "ReferenceMention",
    "ReferenceMentionKind",
]
