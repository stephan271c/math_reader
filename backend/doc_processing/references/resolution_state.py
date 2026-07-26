"""Read and write the resolved-reference fields on mutable reference payloads.

``resolved_index`` is the primary target for legacy consumers; ``resolved_indices``
is present only when a reference resolves to multiple statement indices.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

from .resolution_diagnostics import hydrate_candidate_resolution_diagnostics


def _strict_int(value: object, *, field_name: str) -> int | None:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be an integer statement index, not bool")
    return value if isinstance(value, int) else None


def _dedupe_indices(indices: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(set(indices)))


@dataclass(frozen=True, slots=True)
class ReferenceResolutionState:
    """Normalized in-memory view of a reference payload's resolution fields."""

    indices: tuple[int, ...]
    primary_index: int | None
    resolved_type: str | None
    method: str | None = None
    confidence: str | None = None
    candidate_resolutions: tuple[dict[str, Any], ...] = ()
    sub_locator: str | None = None
    author_label: str | None = None
    system_number: str | None = None

    def __post_init__(self) -> None:
        for index in self.indices:
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError("resolved indices must be strict integers")
        if self.primary_index is not None and (
            isinstance(self.primary_index, bool)
            or not isinstance(self.primary_index, int)
        ):
            raise TypeError("primary resolved index must be a strict integer or None")
        object.__setattr__(self, "indices", _dedupe_indices(self.indices))
        if self.primary_index is not None and self.primary_index not in self.indices:
            raise ValueError("primary resolved index must be present in indices")

    @property
    def is_resolved(self) -> bool:
        return bool(self.indices)

    @classmethod
    def from_payload(cls, ref: Mapping[str, Any]) -> "ReferenceResolutionState":
        indices: list[int] = []
        resolved_index = _strict_int(
            ref.get("resolved_index"),
            field_name="resolved_index",
        )
        if resolved_index is not None:
            indices.append(resolved_index)

        resolved_indices = ref.get("resolved_indices")
        if isinstance(resolved_indices, list):
            for item in resolved_indices:
                strict_item = _strict_int(item, field_name="resolved_indices")
                if strict_item is not None:
                    indices.append(strict_item)

        resolved_type = ref.get("resolved_type")
        method = ref.get("resolution_method")
        confidence = ref.get("resolution_confidence")
        sub_locator = ref.get("sub_locator")
        author_label = ref.get("resolved_author_label")
        system_number = ref.get("resolved_system_number")
        candidate_resolutions = ref.get("candidate_resolutions")

        deduped = _dedupe_indices(tuple(indices))
        primary_index = resolved_index if resolved_index in deduped else None
        if primary_index is None and deduped:
            primary_index = deduped[0]

        return cls(
            indices=deduped,
            primary_index=primary_index,
            resolved_type=resolved_type if isinstance(resolved_type, str) else None,
            method=method if isinstance(method, str) else None,
            confidence=confidence if isinstance(confidence, str) else None,
            candidate_resolutions=hydrate_candidate_resolution_diagnostics(
                candidate_resolutions
            ),
            sub_locator=sub_locator if isinstance(sub_locator, str) else None,
            author_label=author_label if isinstance(author_label, str) else None,
            system_number=system_number if isinstance(system_number, str) else None,
        )

    @classmethod
    def for_statement_target(
        cls,
        *,
        index: int,
        statement: Mapping[str, Any],
        method: str,
        confidence: str,
    ) -> "ReferenceResolutionState":
        """Build the complete canonical state for one statement target."""

        resolved_type = statement.get("type")
        author_label = statement.get("author_label")
        system_number = statement.get("system_number")
        return cls(
            indices=(index,),
            primary_index=index,
            resolved_type=resolved_type if isinstance(resolved_type, str) else None,
            method=method,
            confidence=confidence,
            author_label=author_label if isinstance(author_label, str) else None,
            system_number=(system_number if isinstance(system_number, str) else None),
        )

    def apply_to_payload(self, ref: dict[str, Any]) -> None:
        """Write the compact resolver result shape expected by downstream stages."""
        ref["resolved_index"] = self.primary_index
        ref["resolved_type"] = self.resolved_type if self.is_resolved else None
        if len(self.indices) > 1:
            ref["resolved_indices"] = list(self.indices)
        else:
            ref.pop("resolved_indices", None)

        if self.method is not None:
            ref["resolution_method"] = self.method
        if self.confidence is not None:
            ref["resolution_confidence"] = self.confidence
        if self.candidate_resolutions:
            ref["candidate_resolutions"] = deepcopy(list(self.candidate_resolutions))
        else:
            ref.pop("candidate_resolutions", None)
        if self.sub_locator:
            ref["sub_locator"] = self.sub_locator
        else:
            ref.pop("sub_locator", None)
        if self.is_resolved and self.author_label is not None:
            ref["resolved_author_label"] = self.author_label
        else:
            ref.pop("resolved_author_label", None)
        if self.is_resolved and self.system_number is not None:
            ref["resolved_system_number"] = self.system_number
        else:
            ref.pop("resolved_system_number", None)

    def retaining_indices(self, indices: tuple[int, ...]) -> "ReferenceResolutionState":
        """Return this state restricted to deterministic remaining targets."""

        retained = _dedupe_indices(indices)
        primary = self.primary_index if self.primary_index in retained else None
        if primary is None and retained:
            primary = retained[0]
        primary_changed = primary != self.primary_index
        return replace(
            self,
            indices=retained,
            primary_index=primary,
            author_label=None if primary_changed else self.author_label,
            system_number=None if primary_changed else self.system_number,
        )
