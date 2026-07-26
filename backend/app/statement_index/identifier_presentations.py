"""Statement-name presentation values shared by app response boundaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar, TypedDict, cast

from pydantic import BaseModel

from app.statement_index.resolution import (
    STATEMENT_NAME_IDENTIFIER_KINDS,
    StatementNameIdentifier,
    StatementNameIdentifierKind,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)


class StatementNameIdentifierPayload(TypedDict):
    """Static boundary shape emitted by statement-search artifacts."""

    kind: StatementNameIdentifierKind
    normalized_type: str | None
    normalized_label: str
    display_value: str


class StatementNameIdentifierProjection(BaseModel):
    """Neutral field declarations inherited by named boundary projections."""

    kind: StatementNameIdentifierKind
    normalized_type: str | None = None
    normalized_label: str
    display_value: str


ProjectionT = TypeVar("ProjectionT", bound=StatementNameIdentifierProjection)


@dataclass(slots=True, frozen=True, init=False)
class StatementNameIdentifierPresentation:
    """Canonical owner of one identifier's four presentation fields."""

    kind: StatementNameIdentifierKind
    normalized_type: str | None
    normalized_label: str
    display_value: str
    _identifier: StatementNameIdentifier

    def __init__(
        self,
        identifier: StatementNameIdentifier,
        *,
        normalized_type: str | None,
        display_value: str,
    ) -> None:
        object.__setattr__(self, "kind", identifier.kind)
        object.__setattr__(self, "normalized_type", normalized_type)
        object.__setattr__(self, "normalized_label", identifier.normalized_label)
        object.__setattr__(self, "display_value", display_value)
        object.__setattr__(self, "_identifier", identifier)

    @property
    def identifier(self) -> StatementNameIdentifier:
        """Return the already-validated semantic resolver identity."""

        return self._identifier

    def to_payload(self) -> StatementNameIdentifierPayload:
        """Flatten the presentation only at a dictionary boundary."""

        return {
            "kind": self.kind,
            "normalized_type": self.normalized_type,
            "normalized_label": self.normalized_label,
            "display_value": self.display_value,
        }

    def to_projection(self, projection_type: type[ProjectionT]) -> ProjectionT:
        """Build a named boundary projection from the owned presentation fields."""

        return projection_type.model_validate(self.to_payload())


def statement_name_identifier_presentations(
    *,
    labels: Sequence[Mapping[str, str | None]],
    statement_type: str | None,
    author_label: str | None,
    system_number: str | None,
) -> list[StatementNameIdentifierPresentation]:
    """Project persisted label provenance into ordered presentation values."""

    canonical_type = normalize_type(statement_type)
    presentations: list[StatementNameIdentifierPresentation] = []
    seen: set[tuple[StatementNameIdentifierKind, str]] = set()
    raw_identifiers = [
        (
            label.get("kind"),
            label.get("type"),
            label.get("label"),
        )
        for label in labels
    ]
    for raw_kind, raw_type, raw_label in raw_identifiers:
        normalized_label = normalize_label_canonical(raw_label)
        if not normalized_label:
            continue
        kind = (
            raw_kind
            if raw_kind in STATEMENT_NAME_IDENTIFIER_KINDS
            else "declared_alias"
        )
        typed_kind = cast(StatementNameIdentifierKind, kind)
        key = (typed_kind, normalized_label)
        if key in seen:
            continue
        seen.add(key)
        display_value = normalized_label
        if typed_kind == "author_label" and author_label:
            display_value = author_label
        elif typed_kind == "system_number" and system_number:
            display_value = system_number
        presentations.append(
            StatementNameIdentifierPresentation(
                StatementNameIdentifier(
                    kind=typed_kind,
                    normalized_label=normalized_label,
                ),
                normalized_type=normalize_type(raw_type) or canonical_type,
                display_value=display_value,
            )
        )

    flat_identifiers: tuple[tuple[StatementNameIdentifierKind, str | None], ...] = (
        ("author_label", author_label),
        ("system_number", system_number),
    )
    for typed_kind, raw_label in flat_identifiers:
        normalized_label = normalize_label_canonical(raw_label)
        if not normalized_label or (typed_kind, normalized_label) in seen:
            continue
        presentations.append(
            StatementNameIdentifierPresentation(
                StatementNameIdentifier(
                    kind=typed_kind,
                    normalized_label=normalized_label,
                ),
                normalized_type=canonical_type,
                display_value=raw_label or normalized_label,
            )
        )
    return presentations


__all__ = [
    "StatementNameIdentifierPayload",
    "StatementNameIdentifierPresentation",
    "StatementNameIdentifierProjection",
    "statement_name_identifier_presentations",
]
