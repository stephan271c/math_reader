"""Owned resolved-reference entries and their single publication boundary."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal, Protocol, TypeAlias, TypeVar, cast

from doc_processing.latex_utils.references.normalization import (
    normalize_reference_label_canonical,
    normalize_type,
)

from .classification import is_citation_reference
from .contracts import (
    InternalReferenceResolverStatementPayload,
    ResolverReferencePayload,
    UsedByReferencePayload,
    UsedByStatementPayload,
    build_internal_reference_resolver_statements,
)
from .identity import AbsoluteReferenceIdentity
from .resolution_state import ReferenceResolutionState


ReferenceClassification = Literal["citation", "equation", "merge_eligible"]
ResolvedReferencePair: TypeAlias = tuple[
    ResolverReferencePayload, ReferenceResolutionState | None
]
_StatementPayloadT = TypeVar("_StatementPayloadT", bound=Mapping[str, Any])
_TEX_EDGE_IDENTITY_LIMIT = 128


class StatementTargetEdge(Protocol):
    @property
    def mention_id(self) -> str: ...

    @property
    def target_final_index(self) -> int: ...

    @property
    def raw_tex(self) -> str: ...

    @property
    def target_type(self) -> str: ...

    @property
    def target_label(self) -> str | None: ...

    @property
    def target_display_number(self) -> str | None: ...

    @property
    def target_source_environment(self) -> str | None: ...

    @property
    def target_source_title(self) -> str | None: ...

    @property
    def target_display_type(self) -> str | None: ...

    @property
    def target_type_mapping(self) -> str | None: ...


def _bounded_tex_edge_identity(mention_id: str) -> str:
    """Return a stable, bounded identity shared by forward and inverse edges."""

    if not mention_id:
        raise ValueError("TeX edge mention identity must be non-empty")
    if len(mention_id) <= _TEX_EDGE_IDENTITY_LIMIT:
        return mention_id
    digest = sha256(mention_id.encode("utf-8")).hexdigest()[:16]
    prefix_limit = _TEX_EDGE_IDENTITY_LIMIT - len(digest) - 1
    return f"{mention_id[:prefix_limit]}:{digest}"


TargetIdentityConflictField = Literal[
    "statement_type",
    "source_label",
    "display_number",
    "target_presence",
]

_TARGET_IDENTITY_VALUE_LIMIT = 128


def _bounded_identity_value(value: str | None) -> str | None:
    if value is None:
        return None
    if len(value) <= _TARGET_IDENTITY_VALUE_LIMIT:
        return value
    return value[: _TARGET_IDENTITY_VALUE_LIMIT - 1] + "…"


@dataclass(frozen=True, slots=True)
class StatementTargetIdentity:
    """Bounded statement identity evidence safe for internal observability."""

    statement_type: str | None = None
    source_label: str | None = None
    display_number: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("statement_type", "source_label", "display_number"):
            value = getattr(self, field_name)
            if value is not None and not isinstance(value, str):
                raise TypeError(
                    f"target identity {field_name} must be a string or null"
                )
            object.__setattr__(self, field_name, _bounded_identity_value(value))

    def to_payload(self) -> dict[str, str]:
        return {
            field_name: value
            for field_name in ("statement_type", "source_label", "display_number")
            if (value := getattr(self, field_name)) is not None
        }


class StatementTargetIdentityConflictError(ValueError):
    """Admissible evidence disagreed about one prospective target identity."""

    def __init__(
        self,
        *,
        fields: tuple[TargetIdentityConflictField, ...],
        expected: StatementTargetIdentity,
        observed: StatementTargetIdentity,
    ) -> None:
        if not fields or len(fields) != len(set(fields)):
            raise ValueError(
                "target identity conflict fields must be unique and non-empty"
            )
        self.fields = fields
        self.expected = expected
        self.observed = observed
        super().__init__(
            "TeX reference target identity conflicts with reconciled statement evidence"
        )


@dataclass(frozen=True, slots=True)
class ReferenceSnapshot:
    payload: ResolverReferencePayload
    state: ReferenceResolutionState | None
    identity: AbsoluteReferenceIdentity | None
    classification: ReferenceClassification


@dataclass(frozen=True, slots=True)
class CanonicalStatementTarget:
    """Validated canonical facts shared by target payload, state, and identity."""

    index: int
    statement_type: str
    parsed_label: str
    source_label: str | None
    display_locator: str | None
    target_text: str
    target_label: str
    author_label: str | None
    system_number: str | None
    author_locator: str | None
    system_locator: str | None

    @classmethod
    def from_edge_and_statement(
        cls,
        edge: StatementTargetEdge,
        statement: InternalReferenceResolverStatementPayload,
    ) -> CanonicalStatementTarget:
        statement_type = normalize_type(edge.target_type)
        if statement_type is None:
            raise ValueError("TeX reference edge has unknown target statement type")
        if edge.target_type != statement_type:
            raise ValueError("TeX reference edge target type must be canonical")

        raw_statement_type = statement.get("type")
        normalized_statement_type = normalize_type(raw_statement_type)
        if normalized_statement_type is None:
            raise ValueError("target statement has unknown statement type")
        if normalized_statement_type != statement_type:
            raise StatementTargetIdentityConflictError(
                fields=("statement_type",),
                expected=StatementTargetIdentity(statement_type=statement_type),
                observed=StatementTargetIdentity(
                    statement_type=(
                        raw_statement_type
                        if isinstance(raw_statement_type, str)
                        else None
                    )
                ),
            )

        index = require_index(
            edge.target_final_index,
            field="TeX edge target final index",
        )
        statement_index = require_index(
            statement.get("index"),
            field="target statement index",
        )
        if statement_index != index:
            raise ValueError(
                "TeX reference edge target index disagrees with target statement"
            )

        label_locator = normalize_reference_label_canonical(edge.target_label)
        display_locator = normalize_reference_label_canonical(
            edge.target_display_number
        )
        parsed_label = label_locator or display_locator
        if parsed_label is None:
            raise ValueError("TeX reference edge target requires a usable locator")

        if display_locator is not None:
            target_text = cast(str, edge.target_display_number)
            target_label = display_locator
        else:
            target_text = cast(str, edge.target_label)
            target_label = cast(str, label_locator)

        author_label = statement.get("author_label")
        system_number = statement.get("system_number")
        return cls(
            index=index,
            statement_type=statement_type,
            parsed_label=parsed_label,
            source_label=label_locator,
            display_locator=display_locator,
            target_text=target_text,
            target_label=target_label,
            author_label=author_label if isinstance(author_label, str) else None,
            system_number=system_number if isinstance(system_number, str) else None,
            author_locator=normalize_reference_label_canonical(author_label),
            system_locator=normalize_reference_label_canonical(system_number),
        )

    def resolution_state(self, *, method: str) -> ReferenceResolutionState:
        return ReferenceResolutionState.for_statement_target(
            index=self.index,
            statement={
                "type": self.statement_type,
                "author_label": self.author_label,
                "system_number": self.system_number,
            },
            method=method,
            confidence="high",
        )

    @property
    def identity(self) -> AbsoluteReferenceIdentity:
        return AbsoluteReferenceIdentity(
            self.statement_type,
            self.parsed_label,
            self.target_label,
        )


class ResolvedReferenceEntry:
    """One owned reference payload and its coherent parsed lifecycle facts."""

    __slots__ = ("__snapshot",)

    def __init__(
        self,
        payload: ResolverReferencePayload,
        *,
        state: ReferenceResolutionState | None = None,
        identity: AbsoluteReferenceIdentity | None = None,
        parsed: bool = False,
    ) -> None:
        owned_payload = deepcopy(payload)
        if is_citation_reference(owned_payload):
            self.__snapshot = ReferenceSnapshot(
                owned_payload,
                None,
                None,
                "citation",
            )
            return

        if not parsed:
            state = ReferenceResolutionState.from_payload(owned_payload)
            identity = (
                None
                if owned_payload.get("equation_reference") is True
                else AbsoluteReferenceIdentity.from_reference_payload(owned_payload)
            )
        elif state is None:
            raise ValueError("parsed non-citation reference entry requires state")
        if owned_payload.get("equation_reference") is True:
            identity = None
        self.__snapshot = ReferenceSnapshot(
            owned_payload,
            state,
            identity,
            "equation" if identity is None else "merge_eligible",
        )

    @classmethod
    def from_payload(cls, payload: ResolverReferencePayload) -> ResolvedReferenceEntry:
        return cls(payload)

    @classmethod
    def from_resolved_payload(
        cls,
        payload: ResolverReferencePayload,
        *,
        state: ReferenceResolutionState,
        identity: AbsoluteReferenceIdentity | None,
    ) -> ResolvedReferenceEntry:
        return cls(payload, state=state, identity=identity, parsed=True)

    def _owned_copy(self) -> ResolvedReferenceEntry:
        entry = self.__class__.__new__(self.__class__)
        entry.__snapshot = deepcopy(self.__snapshot)
        return entry

    @classmethod
    def for_statement_target(
        cls,
        *,
        edge: StatementTargetEdge,
        target_statement: InternalReferenceResolverStatementPayload,
        method: str,
    ) -> ResolvedReferenceEntry:
        target_fact = CanonicalStatementTarget.from_edge_and_statement(
            edge,
            target_statement,
        )
        return cls._for_canonical_statement_target(
            edge=edge,
            target_fact=target_fact,
            method=method,
        )

    @classmethod
    def _for_canonical_statement_target(
        cls,
        *,
        edge: StatementTargetEdge,
        target_fact: CanonicalStatementTarget,
        method: str,
    ) -> ResolvedReferenceEntry:
        payload: ResolverReferencePayload = {
            "raw": edge.raw_tex,
            "kind": "absolute",
            "citation": None,
        }
        snapshot = cls._statement_target_snapshot(
            payload,
            edge=edge,
            target_fact=target_fact,
            method=method,
        )
        entry = cls.__new__(cls)
        entry.__snapshot = snapshot
        return entry

    @property
    def payload(self) -> ResolverReferencePayload:
        """Return a detached payload for callers outside graph orchestration."""

        return deepcopy(self.__snapshot.payload)

    @property
    def _owned_payload(self) -> ResolverReferencePayload:
        """Return the owned payload to trusted reference-graph orchestration."""

        return self.__snapshot.payload

    @property
    def state(self) -> ReferenceResolutionState | None:
        return deepcopy(self.__snapshot.state)

    @property
    def _owned_state(self) -> ReferenceResolutionState | None:
        return self.__snapshot.state

    @property
    def _owned_snapshot(self) -> ReferenceSnapshot:
        return self.__snapshot

    @property
    def identity(self) -> AbsoluteReferenceIdentity | None:
        return self.__snapshot.identity

    @property
    def classification(self) -> ReferenceClassification:
        return self.__snapshot.classification

    @staticmethod
    def _statement_target_snapshot(
        payload: ResolverReferencePayload,
        *,
        edge: StatementTargetEdge,
        target_fact: CanonicalStatementTarget,
        method: str,
    ) -> ReferenceSnapshot:
        if is_citation_reference(payload) or payload.get("equation_reference") is True:
            raise ValueError("only merge-eligible entries can target a statement")

        updated_payload = deepcopy(payload)
        state = target_fact.resolution_state(method=method)
        identity = target_fact.identity
        state.apply_to_payload(updated_payload)
        updated_payload["target"] = target_fact.target_text
        updated_payload["_parsed_type"] = target_fact.statement_type
        updated_payload["_parsed_label"] = target_fact.parsed_label
        updated_payload["tex_mention_id"] = edge.mention_id
        updated_payload["tex_edge_identity"] = _bounded_tex_edge_identity(
            edge.mention_id
        )
        updated_payload["tex_canonical_type"] = target_fact.statement_type
        for key, value in (
            ("tex_source_environment", edge.target_source_environment),
            ("tex_source_title", edge.target_source_title),
            ("tex_display_type", edge.target_display_type),
            ("tex_type_mapping", edge.target_type_mapping),
        ):
            if value is not None:
                updated_payload[key] = value
        updated_payload["analysis_status"] = "success"
        if (
            state.indices != (target_fact.index,)
            or state.primary_index != target_fact.index
            or state.resolved_type != target_fact.statement_type
            or updated_payload.get("resolved_index") != target_fact.index
            or updated_payload.get("resolved_type") != target_fact.statement_type
            or identity.statement_type != target_fact.statement_type
            or identity.parsed_label != target_fact.parsed_label
            or identity.target_label != target_fact.target_label
        ):
            raise ValueError(
                "canonical statement target snapshot is internally inconsistent"
            )
        return ReferenceSnapshot(updated_payload, state, identity, "merge_eligible")

    def _install_snapshot(self, snapshot: ReferenceSnapshot) -> None:
        self.__snapshot = snapshot

    def _retained_snapshot(self, indices: tuple[int, ...]) -> ReferenceSnapshot | None:
        state = self.__snapshot.state
        if state is None:
            raise ValueError("citation entries have no resolution state")
        retained = state.retaining_indices(indices)
        payload = self.__snapshot.payload
        indices_are_canonical = payload.get(
            "resolved_index"
        ) == state.primary_index and (
            payload.get("resolved_indices") == list(state.indices)
            if len(state.indices) > 1
            else "resolved_indices" not in payload
        )
        if retained == state and indices_are_canonical:
            return None

        updated_payload = deepcopy(self.__snapshot.payload)
        retained.apply_to_payload(updated_payload)
        return ReferenceSnapshot(
            updated_payload,
            retained,
            self.__snapshot.identity,
            self.__snapshot.classification,
        )


@dataclass(frozen=True, slots=True)
class _EntryIndexKeys:
    targets: frozenset[int]
    mention_id: str | None
    identities: frozenset[tuple[str, str]]


class SourceReferenceEntries:
    """Ordered source entries plus policy-specific lookup multimaps."""

    __slots__ = (
        "_entries",
        "_keys_by_entry",
        "_mention_entries",
        "_identity_entries",
        "_target_entries",
        "_order",
        "_next_order",
    )

    def __init__(self, entries: Sequence[ResolvedReferenceEntry]) -> None:
        self._entries: list[ResolvedReferenceEntry] = []
        self._keys_by_entry: dict[ResolvedReferenceEntry, _EntryIndexKeys] = {}
        self._mention_entries: dict[str, list[ResolvedReferenceEntry]] = defaultdict(
            list
        )
        self._identity_entries: dict[tuple[str, str], list[ResolvedReferenceEntry]] = (
            defaultdict(list)
        )
        self._target_entries: dict[int, list[ResolvedReferenceEntry]] = defaultdict(
            list
        )
        self._order: dict[ResolvedReferenceEntry, int] = {}
        self._next_order = 0
        for entry in entries:
            self.append(entry)

    @property
    def entries(self) -> tuple[ResolvedReferenceEntry, ...]:
        return tuple(self._entries)

    @staticmethod
    def _keys(snapshot: ReferenceSnapshot) -> _EntryIndexKeys:
        state = snapshot.state
        payload = snapshot.payload
        mention_id = payload.get("tex_mention_id")
        identity = snapshot.identity
        merge_eligible = snapshot.classification == "merge_eligible"
        identities: set[tuple[str, str]] = set()
        if identity is not None and identity.statement_type is not None:
            for locator in (identity.target_label, identity.parsed_label):
                if locator:
                    identities.add((identity.statement_type, locator))
        return _EntryIndexKeys(
            targets=frozenset(
                state.indices if state is not None and merge_eligible else ()
            ),
            mention_id=(
                mention_id
                if merge_eligible and isinstance(mention_id, str) and mention_id
                else None
            ),
            identities=frozenset(identities),
        )

    @staticmethod
    def _remove_from_group(
        groups: dict[Any, list[ResolvedReferenceEntry]],
        key: Any,
        entry: ResolvedReferenceEntry,
    ) -> None:
        group = groups.get(key)
        if group is None:
            return
        group.remove(entry)
        if not group:
            groups.pop(key, None)

    def _add_keys(self, entry: ResolvedReferenceEntry, keys: _EntryIndexKeys) -> None:
        for target in keys.targets:
            self._target_entries[target].append(entry)
        if keys.mention_id is not None:
            self._mention_entries[keys.mention_id].append(entry)
        for identity in keys.identities:
            self._identity_entries[identity].append(entry)
        self._keys_by_entry[entry] = keys

    def append(self, entry: ResolvedReferenceEntry) -> None:
        if entry in self._keys_by_entry:
            raise ValueError("reference entry is already indexed")
        self._order[entry] = self._next_order
        self._next_order += 1
        self._entries.append(entry)
        self._add_keys(entry, self._keys(entry._owned_snapshot))

    def _replace_snapshot(
        self,
        entry: ResolvedReferenceEntry,
        snapshot: ReferenceSnapshot,
    ) -> None:
        old = self._keys_by_entry[entry]
        new = self._keys(snapshot)

        entry._install_snapshot(snapshot)
        for target in old.targets - new.targets:
            self._remove_from_group(self._target_entries, target, entry)
        for target in new.targets - old.targets:
            self._target_entries[target].append(entry)
        if old.mention_id != new.mention_id and old.mention_id is not None:
            self._remove_from_group(self._mention_entries, old.mention_id, entry)
        if old.mention_id != new.mention_id and new.mention_id is not None:
            self._mention_entries[new.mention_id].append(entry)
        for identity in old.identities - new.identities:
            self._remove_from_group(self._identity_entries, identity, entry)
        for identity in new.identities - old.identities:
            self._identity_entries[identity].append(entry)
        self._keys_by_entry[entry] = new

    def correct_to_statement(
        self,
        entry: ResolvedReferenceEntry,
        *,
        edge: StatementTargetEdge,
        target_fact: CanonicalStatementTarget,
        method: str,
    ) -> None:
        snapshot = entry._statement_target_snapshot(
            entry._owned_payload,
            edge=edge,
            target_fact=target_fact,
            method=method,
        )
        self._replace_snapshot(entry, snapshot)

    def retain_indices(
        self,
        entry: ResolvedReferenceEntry,
        indices: tuple[int, ...],
    ) -> None:
        snapshot = entry._retained_snapshot(indices)
        if snapshot is not None:
            self._replace_snapshot(entry, snapshot)

    def remove(self, entry: ResolvedReferenceEntry) -> None:
        old = self._keys_by_entry.pop(entry)
        for target in old.targets:
            self._remove_from_group(self._target_entries, target, entry)
        if old.mention_id is not None:
            self._remove_from_group(self._mention_entries, old.mention_id, entry)
        for identity in old.identities:
            self._remove_from_group(self._identity_entries, identity, entry)
        self._entries.remove(entry)
        self._order.pop(entry)

    def target_matches(self, target_index: int) -> tuple[ResolvedReferenceEntry, ...]:
        return tuple(self._target_entries.get(target_index, ()))

    def mention_matches(self, mention_id: str) -> tuple[ResolvedReferenceEntry, ...]:
        return tuple(self._mention_entries.get(mention_id, ()))

    def identity_matches(
        self,
        *,
        target_type: str,
        locator_values: Sequence[str | None],
    ) -> tuple[ResolvedReferenceEntry, ...]:
        matches: dict[ResolvedReferenceEntry, None] = {}
        for locator in locator_values:
            if locator:
                for entry in self._identity_entries.get((target_type, locator), ()):
                    matches[entry] = None
        return tuple(sorted(matches, key=self._order.__getitem__))


class ResolvedReferenceGraph:
    """One owned forward graph from resolver admission through publication."""

    __slots__ = ("_sources", "_statement_by_index")

    def __init__(
        self,
        statement_by_index: dict[int, InternalReferenceResolverStatementPayload],
        entries_by_source: Mapping[int, Sequence[ResolvedReferenceEntry]],
    ) -> None:
        self._statement_by_index = statement_by_index
        if entries_by_source.keys() != self._statement_by_index.keys():
            raise ValueError(
                "resolved references must be keyed by every source statement index"
            )
        self._sources = {
            source_index: SourceReferenceEntries(entries_by_source[source_index])
            for source_index in self._statement_by_index
        }
        for statement in self._statement_by_index.values():
            statement["references"] = []

    @classmethod
    def from_payloads(
        cls, statements: Sequence[Mapping[str, Any]]
    ) -> ResolvedReferenceGraph:
        projected = build_internal_reference_resolver_statements(statements)
        admitted_statement_by_index = statement_by_index(projected)
        entries_by_source = {
            statement["index"]: [
                ResolvedReferenceEntry.from_payload(reference)
                for reference in statement["references"]
            ]
            for statement in projected
        }
        return cls(
            admitted_statement_by_index,
            entries_by_source,
        )

    @property
    def statement_count(self) -> int:
        return len(self._statement_by_index)

    @property
    def statement_indices(self) -> tuple[int, ...]:
        return tuple(self._statement_by_index)

    def statement(self, index: int) -> InternalReferenceResolverStatementPayload:
        return self._statement_by_index[index]

    def source(self, index: int) -> SourceReferenceEntries:
        return self._sources[index]

    def owned_copy(self) -> ResolvedReferenceGraph:
        """Clone owned graph state without reparsing already admitted entries."""

        return ResolvedReferenceGraph(
            deepcopy(self._statement_by_index),
            {
                source_index: [entry._owned_copy() for entry in source.entries]
                for source_index, source in self._sources.items()
            },
        )

    def replace_with(self, replacement: ResolvedReferenceGraph) -> None:
        """Install a fully prepared graph state after all mutation has succeeded."""

        if replacement is self:
            raise ValueError("replacement reference graph must have distinct ownership")
        if replacement.statement_indices != self.statement_indices:
            raise ValueError(
                "replacement reference graph has different statement ownership"
            )
        self._statement_by_index = replacement._statement_by_index
        self._sources = replacement._sources

    def retain_unique_forward_targets(
        self,
        source_indices: Sequence[int] | None = None,
    ) -> None:
        """Apply self/duplicate cleanup to explicitly affected graph sources.

        A TeX overlay can only introduce or correct forward targets in its source
        statements. Scoping cleanup to those sources preserves the untouched base
        graph exactly and avoids making an unrelated source depend on whether the
        document happened to contain another TeX edge. The default remains a full
        pass for standalone cleanup callers.
        """

        selected_sources = (
            tuple(self._statement_by_index)
            if source_indices is None
            else tuple(dict.fromkeys(source_indices))
        )
        unknown_sources = tuple(
            index for index in selected_sources if index not in self._statement_by_index
        )
        if unknown_sources:
            raise ValueError(
                "forward-target cleanup source indices are outside graph ownership"
            )

        for source_index in selected_sources:
            source = self._sources[source_index]
            seen_targets: set[int] = set()
            for entry in source.entries:
                state = entry._owned_state
                if state is None or not state.is_resolved:
                    continue
                retained = tuple(
                    index
                    for index in state.indices
                    if index != source_index and index not in seen_targets
                )
                if not retained:
                    source.remove(entry)
                    continue
                source.retain_indices(entry, retained)
                retained_state = entry._owned_state
                if retained_state is None:
                    raise AssertionError("retained non-citation entry lost its state")
                seen_targets.update(retained_state.indices)

    def publish(self) -> list[InternalReferenceResolverStatementPayload]:
        """Publish one detached ordinary payload and build reverse links once."""

        published: list[InternalReferenceResolverStatementPayload] = []
        published_by_index: dict[int, InternalReferenceResolverStatementPayload] = {}
        pairs_by_source: dict[int, list[ResolvedReferencePair]] = {}
        for source_index, statement in self._statement_by_index.items():
            statement_payload = deepcopy(
                {
                    key: value
                    for key, value in statement.items()
                    if key not in {"references", "used_by"}
                }
            )
            pairs = [
                (entry.payload, entry._owned_state)
                for entry in self._sources[source_index].entries
            ]
            statement_payload["references"] = [payload for payload, _state in pairs]
            published_statement = cast(
                InternalReferenceResolverStatementPayload, statement_payload
            )
            published.append(published_statement)
            published_by_index[source_index] = published_statement
            pairs_by_source[source_index] = pairs
        attach_used_by_resolved_links(published_by_index, pairs_by_source)
        return published


def compact_used_by_reference(ref: Mapping[str, Any]) -> UsedByReferencePayload:
    compact: UsedByReferencePayload = {}
    for field_name in (
        "raw",
        "kind",
        "resolved_type",
        "resolved_author_label",
        "resolved_system_number",
        "resolution_method",
        "resolution_confidence",
        "tex_edge_identity",
    ):
        value = ref.get(field_name)
        if value is not None:
            compact[field_name] = value
    return compact


def _compact_reference_key(
    reference: Mapping[str, Any],
) -> tuple[tuple[str, object], ...]:
    return tuple(sorted(compact_used_by_reference(reference).items()))


def _validate_forward_inverse_coherence(
    statement_by_index: Mapping[int, InternalReferenceResolverStatementPayload],
    references_by_source: Mapping[int, Sequence[ResolvedReferencePair]],
) -> None:
    """Require every published forward edge to have one exact compact inverse."""

    expected: dict[tuple[int, int, tuple[tuple[str, object], ...]], int] = defaultdict(
        int
    )
    for source_index, pairs in references_by_source.items():
        for reference, state in pairs:
            if state is None:
                continue
            compact_key = _compact_reference_key(reference)
            for target_index in state.indices:
                if target_index != source_index:
                    expected[(source_index, target_index, compact_key)] += 1

    observed: dict[tuple[int, int, tuple[tuple[str, object], ...]], int] = defaultdict(
        int
    )
    for target_index, statement in statement_by_index.items():
        for source_entry in statement.get("used_by", []):
            source_index = source_entry["statement_index"]
            for reference in source_entry["references"]:
                observed[
                    (source_index, target_index, tuple(sorted(reference.items())))
                ] += 1
    if expected != observed:
        raise ValueError("published forward and inverse reference edges are incoherent")


def require_statement_index(
    statement: Mapping[str, Any],
    *,
    position: int,
) -> int:
    index = statement.get("index")
    if not isinstance(index, int) or isinstance(index, bool):
        raise ValueError(
            f"resolver statement at position {position} is missing integer index"
        )
    return index


def statement_by_index(
    statements: Sequence[_StatementPayloadT],
) -> dict[int, _StatementPayloadT]:
    """Validate statement identity once at an owned admission boundary."""

    indexed: dict[int, _StatementPayloadT] = {}
    for position, statement in enumerate(statements):
        index = require_statement_index(statement, position=position)
        if index in indexed:
            raise ValueError(f"resolver statement index {index} appears more than once")
        indexed[index] = statement
    return indexed


def attach_used_by_resolved_links(
    statement_by_index: Mapping[int, InternalReferenceResolverStatementPayload],
    references_by_source: Mapping[int, Sequence[ResolvedReferencePair]],
) -> None:
    """Attach reverse links to an already admitted statement index."""

    if references_by_source.keys() != statement_by_index.keys():
        raise ValueError(
            "resolved references must be keyed by every source statement index"
        )

    pending_by_target: dict[int, dict[int, UsedByStatementPayload]] = defaultdict(dict)
    for source_index in statement_by_index:
        for reference, state in references_by_source[source_index]:
            if state is None:
                continue
            for target_index in state.indices:
                if target_index == source_index:
                    continue
                if target_index not in statement_by_index:
                    raise ValueError(
                        "resolved reference from statement "
                        f"{source_index} points to unknown statement index "
                        f"{target_index}"
                    )
                target_links = pending_by_target[target_index]
                source_entry = target_links.get(source_index)
                if source_entry is None:
                    source_entry = UsedByStatementPayload(
                        statement_index=source_index,
                        references=[],
                    )
                    target_links[source_index] = source_entry
                source_entry["references"].append(compact_used_by_reference(reference))

    for statement in statement_by_index.values():
        statement["used_by"] = []
    for target_index, source_entries in pending_by_target.items():
        statement_by_index[target_index]["used_by"] = sorted(
            source_entries.values(),
            key=lambda entry: entry["statement_index"],
        )
    _validate_forward_inverse_coherence(statement_by_index, references_by_source)


def require_index(
    value: object,
    *,
    field: str,
    upper_bound: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if value < 0 or (upper_bound is not None and value >= upper_bound):
        raise ValueError(f"{field} is outside its valid range")
    return value


__all__ = [
    "CanonicalStatementTarget",
    "ReferenceClassification",
    "ResolvedReferenceEntry",
    "ResolvedReferenceGraph",
    "ResolvedReferencePair",
    "SourceReferenceEntries",
    "StatementTargetIdentity",
    "StatementTargetIdentityConflictError",
    "TargetIdentityConflictField",
    "attach_used_by_resolved_links",
    "require_index",
    "require_statement_index",
    "statement_by_index",
]
