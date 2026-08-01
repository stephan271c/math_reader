"""Pure label-first resolution for visible statement names."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from typing import Any, Generic, Literal, TypeAlias, TypeVar, cast

from app.statement_index.normalization import (
    StatementLabelNormalizationTier,
    StatementTypeMatch,
    StatementTypeMatchMethod,
    match_statement_type,
    normalize_statement_label_variants,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.latex_utils.statements.types import (
    STATEMENT_NAME_IDENTIFIER_KINDS as SHARED_STATEMENT_NAME_IDENTIFIER_KINDS,
)

TargetT = TypeVar("TargetT")

StatementNameResolutionMethod = Literal[
    "exact",
    "exact_alias",
    "exact_plural",
    "type_typo",
    "unique_label_fallback",
    "parent_label_fallback",
    "duplicate_fallback",
    "exact_untyped_name",
]
StatementNameTieBreaker = Literal["none", "statement_index"]
StatementNameIdentifierKind: TypeAlias = Literal[
    "author_label",
    "system_number",
    "declared_alias",
]
StatementNameMatchedLabelKind: TypeAlias = StatementNameIdentifierKind | Literal["name"]
STATEMENT_NAME_IDENTIFIER_KINDS: frozenset[str] = frozenset(
    SHARED_STATEMENT_NAME_IDENTIFIER_KINDS
)

_LABEL_KIND_ORDER: dict[StatementNameIdentifierKind, int] = {
    "author_label": 0,
    "system_number": 1,
    "declared_alias": 2,
}


@dataclass(frozen=True, slots=True)
class StatementNameIdentifier:
    """Minimal semantic identity used by backend statement-name resolution."""

    kind: StatementNameIdentifierKind
    normalized_label: str

    def __post_init__(self) -> None:
        if self.kind not in STATEMENT_NAME_IDENTIFIER_KINDS:
            raise ValueError(f"Unknown statement-name identifier kind: {self.kind!r}")
        if not self.normalized_label:
            raise ValueError("Statement-name identifier label must not be empty.")
        if normalize_label_canonical(self.normalized_label) != self.normalized_label:
            raise ValueError("Statement-name identifier label must be canonical.")


@dataclass(frozen=True, slots=True)
class StatementNameRegistryEntry(Generic[TargetT]):
    """Target-independent registry row used by every backend consumer."""

    target: TargetT
    statement_index: int
    canonical_type: str | None
    display_name: str | None
    identifiers: tuple[StatementNameIdentifier, ...]


@dataclass(frozen=True, slots=True)
class ParsedStatementName:
    """Consumer-parsed statement occurrence before registry matching."""

    raw_type: str | None
    raw_label: str
    parent_label: str | None = None
    raw_name: str | None = None


@dataclass(frozen=True, slots=True)
class StatementNameResolution(Generic[TargetT]):
    """Selected target and one canonical ranked-candidate representation."""

    target: TargetT
    statement_index: int
    method: StatementNameResolutionMethod
    matched_label_kind: StatementNameMatchedLabelKind
    label_normalization_tier: StatementLabelNormalizationTier
    canonical_type: str | None
    type_match: StatementTypeMatch | None
    candidate_statement_indices: tuple[int, ...]
    ranked_candidate_indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.ranked_candidate_indices:
            raise ValueError("A resolved statement name must retain ranked candidates.")
        if self.ranked_candidate_indices[0] != self.statement_index:
            raise ValueError(
                "The selected statement must be the first ranked candidate."
            )
        if len(set(self.candidate_statement_indices)) != len(
            self.candidate_statement_indices
        ) or len(set(self.ranked_candidate_indices)) != len(
            self.ranked_candidate_indices
        ):
            raise ValueError("Statement-name candidate indices must be unique.")
        if not set(self.ranked_candidate_indices) <= set(
            self.candidate_statement_indices
        ):
            raise ValueError(
                "Ranked candidates must come from the retained candidate set."
            )

    @property
    def matched_alias(self) -> str | None:
        return self.type_match.matched_alias if self.type_match is not None else None

    @property
    def type_edit_distance(self) -> int | None:
        return self.type_match.edit_distance if self.type_match is not None else None

    @property
    def type_match_method(self) -> StatementTypeMatchMethod | None:
        return self.type_match.method if self.type_match is not None else None

    @property
    def candidate_count(self) -> int:
        return len(self.candidate_statement_indices)

    @property
    def tied_candidate_count(self) -> int:
        return len(self.ranked_candidate_indices)

    @property
    def ambiguous(self) -> bool:
        return self.tied_candidate_count > 1

    @property
    def tie_breaker(self) -> StatementNameTieBreaker:
        return "statement_index" if self.ambiguous else "none"

    @property
    def alternatives(self) -> tuple[int, ...]:
        return self.ranked_candidate_indices if self.ambiguous else ()

    def to_metadata(self) -> dict[str, Any]:
        """Return the language-neutral observable resolution shape."""

        return {
            "target_statement_index": self.statement_index,
            "method": self.method,
            "matched_label_kind": self.matched_label_kind,
            "label_normalization_tier": self.label_normalization_tier,
            "canonical_type": self.canonical_type,
            "matched_alias": self.matched_alias,
            "type_edit_distance": self.type_edit_distance,
            "type_match_method": self.type_match_method,
            "candidate_count": self.candidate_count,
            "tied_candidate_count": self.tied_candidate_count,
            "ambiguous": self.ambiguous,
            "tie_breaker": self.tie_breaker,
            "alternatives": list(self.alternatives),
        }


@dataclass(frozen=True, slots=True)
class _LabelCandidate(Generic[TargetT]):
    entry: StatementNameRegistryEntry[TargetT]
    identifier: StatementNameIdentifier


def statement_name_registry_entry(
    *,
    target: TargetT,
    statement_index: int,
    statement_type: str | None,
    display_name: str | None,
    author_label: str | None,
    system_number: str | None,
    labels: Sequence[Mapping[str, str]] = (),
    identifiers: Sequence[StatementNameIdentifier] | None = None,
) -> StatementNameRegistryEntry[TargetT]:
    """Build one resolver row, adapting legacy flat label inputs when necessary."""

    canonical_type = normalize_type(statement_type)
    resolved_identifiers = (
        _deduplicate_identifiers(identifiers)
        if identifiers is not None
        else _legacy_identifiers(
            labels=labels,
            author_label=author_label,
            system_number=system_number,
        )
    )

    return StatementNameRegistryEntry(
        target=target,
        statement_index=statement_index,
        canonical_type=canonical_type,
        display_name=display_name,
        identifiers=resolved_identifiers,
    )


def statement_name_identifiers(
    labels: Sequence[Mapping[str, str]],
) -> tuple[StatementNameIdentifier, ...]:
    """Project persisted structured labels into the canonical resolver model."""

    identifiers: list[StatementNameIdentifier] = []
    for label in labels:
        normalized_label = normalize_label_canonical(label.get("label"))
        if not normalized_label:
            continue
        raw_kind = label.get("kind")
        kind = (
            raw_kind
            if raw_kind in STATEMENT_NAME_IDENTIFIER_KINDS
            else "declared_alias"
        )
        identifiers.append(
            StatementNameIdentifier(
                kind=cast(StatementNameIdentifierKind, kind),
                normalized_label=normalized_label,
            )
        )
    return _deduplicate_identifiers(identifiers)


def _deduplicate_identifiers(
    identifiers: Sequence[StatementNameIdentifier],
) -> tuple[StatementNameIdentifier, ...]:
    deduplicated: list[StatementNameIdentifier] = []
    seen: set[tuple[StatementNameIdentifierKind, str]] = set()
    for identifier in identifiers:
        key = (identifier.kind, identifier.normalized_label)
        if key in seen:
            continue
        seen.add(key)
        deduplicated.append(identifier)
    return tuple(deduplicated)


def _legacy_identifiers(
    *,
    labels: Sequence[Mapping[str, str]],
    author_label: str | None,
    system_number: str | None,
) -> tuple[StatementNameIdentifier, ...]:
    """Adapt persisted flat aliases during the staged producer migration."""

    identifiers: list[StatementNameIdentifier] = []
    seen: set[tuple[StatementNameIdentifierKind, str]] = set()
    raw_identifiers = [(label.get("kind"), label.get("label")) for label in labels] + [
        ("author_label", author_label),
        ("system_number", system_number),
    ]
    for raw_kind, raw_label in raw_identifiers:
        normalized_label = normalize_label_canonical(raw_label)
        if not raw_kind or not normalized_label:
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
        identifiers.append(
            StatementNameIdentifier(
                kind=typed_kind,
                normalized_label=normalized_label,
            )
        )
    return tuple(identifiers)


def resolve_statement_name(
    parsed: ParsedStatementName,
    registry: tuple[StatementNameRegistryEntry[TargetT], ...],
) -> StatementNameResolution[TargetT] | None:
    """Resolve one parsed occurrence by label, then type, then explicit ties."""

    exact_name = _exact_untyped_name_resolution(parsed, registry)
    if exact_name is not None:
        return exact_name

    for label_variant in normalize_statement_label_variants(
        parsed.raw_label,
        parent_label=parsed.parent_label,
    ):
        candidates = _label_candidates(registry, label_variant.value)
        if not candidates:
            continue
        resolution = _resolve_label_candidates(
            parsed=parsed,
            candidates=candidates,
            label_tier=label_variant.kind,
        )
        if resolution is not None:
            return resolution
    return None


def _exact_untyped_name_resolution(
    parsed: ParsedStatementName,
    registry: tuple[StatementNameRegistryEntry[TargetT], ...],
) -> StatementNameResolution[TargetT] | None:
    raw_name = _normalize_display_name(parsed.raw_name)
    if not raw_name:
        return None
    candidates = [
        entry
        for entry in registry
        if entry.canonical_type is None
        and _normalize_display_name(entry.display_name) == raw_name
    ]
    if not candidates:
        return None
    selected = min(candidates, key=lambda item: item.statement_index)
    tied_indices = tuple(sorted(item.statement_index for item in candidates))
    duplicate = len(candidates) > 1
    return StatementNameResolution(
        target=selected.target,
        statement_index=selected.statement_index,
        method="duplicate_fallback" if duplicate else "exact_untyped_name",
        matched_label_kind="name",
        label_normalization_tier="exact",
        canonical_type=None,
        type_match=None,
        candidate_statement_indices=tied_indices,
        ranked_candidate_indices=tied_indices,
    )


def _normalize_display_name(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(value.lower().split())


def _label_candidates(
    registry: tuple[StatementNameRegistryEntry[TargetT], ...],
    normalized_label: str,
) -> list[_LabelCandidate[TargetT]]:
    candidates: list[_LabelCandidate[TargetT]] = []
    for entry in registry:
        identifiers = [
            identifier
            for identifier in entry.identifiers
            if identifier.normalized_label == normalized_label
        ]
        if not identifiers:
            continue
        identifier = min(
            identifiers,
            key=lambda item: (
                _LABEL_KIND_ORDER[item.kind],
                item.kind,
                item.normalized_label,
            ),
        )
        candidates.append(_LabelCandidate(entry=entry, identifier=identifier))
    return candidates


def _resolve_label_candidates(
    *,
    parsed: ParsedStatementName,
    candidates: list[_LabelCandidate[TargetT]],
    label_tier: StatementLabelNormalizationTier,
) -> StatementNameResolution[TargetT] | None:
    eligible_types = {
        candidate.entry.canonical_type
        for candidate in candidates
        if candidate.entry.canonical_type is not None
    }
    type_match = (
        match_statement_type(
            parsed.raw_type,
            eligible_canonical_types=eligible_types,
        )
        if parsed.raw_type
        else None
    )
    globally_recognized_type = (
        match_statement_type(parsed.raw_type) if parsed.raw_type else None
    )
    typed_candidates = (
        [
            candidate
            for candidate in candidates
            if candidate.entry.canonical_type == type_match.canonical_type
        ]
        if type_match is not None
        else []
    )

    if typed_candidates and type_match is not None:
        tied = typed_candidates
        base_method: StatementNameResolutionMethod = type_match.method
    elif (
        len(candidates) == 1
        and label_tier != "parent_subitem"
        and globally_recognized_type is None
    ):
        tied = candidates
        base_method = "unique_label_fallback"
    else:
        return None

    selected = min(tied, key=lambda item: item.entry.statement_index)
    duplicate = len(tied) > 1
    if duplicate:
        method: StatementNameResolutionMethod = "duplicate_fallback"
    elif label_tier == "parent_subitem":
        method = "parent_label_fallback"
    else:
        method = base_method

    tied_indices = tuple(sorted(item.entry.statement_index for item in tied))
    candidate_indices = tuple(sorted(item.entry.statement_index for item in candidates))
    return StatementNameResolution(
        target=selected.entry.target,
        statement_index=selected.entry.statement_index,
        method=method,
        matched_label_kind=selected.identifier.kind,
        label_normalization_tier=label_tier,
        canonical_type=selected.entry.canonical_type,
        type_match=type_match,
        candidate_statement_indices=candidate_indices,
        ranked_candidate_indices=tied_indices,
    )


__all__ = [
    "ParsedStatementName",
    "STATEMENT_NAME_IDENTIFIER_KINDS",
    "StatementNameIdentifier",
    "StatementNameIdentifierKind",
    "StatementLabelNormalizationTier",
    "StatementNameRegistryEntry",
    "StatementNameResolution",
    "resolve_statement_name",
    "statement_name_identifiers",
    "statement_name_registry_entry",
]
