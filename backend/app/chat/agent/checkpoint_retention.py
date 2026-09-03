"""Bounded retention cleanup for PostgreSQL-backed PDF-chat checkpoints.

LangGraph owns the physical tables and their serialization format.  This module
is the one application boundary that reads the small identity/index projection
needed to retain SQL-canonical history and deletes exact rows which are proven
unreachable.  It deliberately does not map the framework tables into the
application's SQLAlchemy metadata.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging
import re
from typing import Any, cast
from uuid import UUID

from sqlalchemy import bindparam, select, text
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_CHECKPOINT_KIND_METADATA_KEY,
    CHAT_HUMAN_MESSAGE_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND,
)
from app.chat.checkpoints import (
    CanonicalCheckpointError,
    canonical_ref_from_assistant,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.chat.runs.mutation import ChatMutationAuthority
from app.core.daily_run import DailyRunGate


logger = logging.getLogger(__name__)

# One pathological namespace must not make startup maintenance unbounded.  A
# namespace beyond this implementation limit is preserved and reported unsafe.
MAX_CHECKPOINTS_PER_NAMESPACE = 10_000
MAX_CANONICAL_MESSAGES_PER_NAMESPACE = 10_000
_THREAD_KEY_PATTERN = re.compile(
    rf"^{re.escape(PDF_CHAT_CHECKPOINT_NS)}:"
    r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$"
)


class UnsafeCheckpointNamespace(RuntimeError):
    """A live namespace cannot be proven safe for destructive cleanup."""


class CheckpointRetentionOperationError(RuntimeError):
    """At least one namespace failed for an operational reason."""


@dataclass(frozen=True, slots=True, order=True)
class BlobVersion:
    channel: str
    version: str


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    """Validated retention projection of one LangGraph checkpoint row."""

    checkpoint_id: str
    parent_checkpoint_id: str | None
    activity_at: datetime
    turn_id: UUID
    producer_assistant_run_id: UUID | None
    input_human_message_id: UUID | None
    blob_versions: frozenset[BlobVersion]

    @property
    def is_turn_input(self) -> bool:
        return self.input_human_message_id is not None


@dataclass(frozen=True, slots=True)
class NamespaceCleanupPlan:
    """Exact abandoned checkpoint IDs and blob keys eligible in one live chat."""

    checkpoint_ids: tuple[str, ...]
    candidate_blob_versions: tuple[BlobVersion, ...]


@dataclass(frozen=True, slots=True)
class LangGraphCheckpointPruneResult:
    cutoff: datetime
    namespaces_scanned: int = 0
    unsafe_namespaces_skipped: int = 0
    orphan_namespaces_deleted: int = 0
    abandoned_checkpoints_deleted: int = 0
    checkpoint_writes_deleted: int = 0
    unreferenced_blobs_deleted: int = 0
    orphan_writes_preserved: int = 0
    uncertain_blobs_preserved: int = 0

    def plus(
        self, other: "LangGraphCheckpointPruneResult"
    ) -> "LangGraphCheckpointPruneResult":
        if self.cutoff != other.cutoff:
            raise ValueError("Checkpoint retention results use different cutoffs.")
        return LangGraphCheckpointPruneResult(
            cutoff=self.cutoff,
            namespaces_scanned=self.namespaces_scanned + other.namespaces_scanned,
            unsafe_namespaces_skipped=(
                self.unsafe_namespaces_skipped + other.unsafe_namespaces_skipped
            ),
            orphan_namespaces_deleted=(
                self.orphan_namespaces_deleted + other.orphan_namespaces_deleted
            ),
            abandoned_checkpoints_deleted=(
                self.abandoned_checkpoints_deleted + other.abandoned_checkpoints_deleted
            ),
            checkpoint_writes_deleted=(
                self.checkpoint_writes_deleted + other.checkpoint_writes_deleted
            ),
            unreferenced_blobs_deleted=(
                self.unreferenced_blobs_deleted + other.unreferenced_blobs_deleted
            ),
            orphan_writes_preserved=(
                self.orphan_writes_preserved + other.orphan_writes_preserved
            ),
            uncertain_blobs_preserved=(
                self.uncertain_blobs_preserved + other.uncertain_blobs_preserved
            ),
        )


class LangGraphCheckpointRetentionService:
    """Reconcile a bounded number of exact PDF-chat checkpoint namespaces."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        mutation_authority: ChatMutationAuthority,
        max_checkpoints_per_namespace: int = MAX_CHECKPOINTS_PER_NAMESPACE,
        max_canonical_messages_per_namespace: int = (
            MAX_CANONICAL_MESSAGES_PER_NAMESPACE
        ),
    ) -> None:
        if max_checkpoints_per_namespace < 1:
            raise ValueError("Checkpoint namespace scan limit must be positive.")
        if max_canonical_messages_per_namespace < 1:
            raise ValueError("Canonical message scan limit must be positive.")
        self._session_factory = session_factory
        self._mutation_authority = mutation_authority
        self._max_checkpoints_per_namespace = max_checkpoints_per_namespace
        self._max_canonical_messages_per_namespace = (
            max_canonical_messages_per_namespace
        )

    async def prune(
        self,
        *,
        cutoff: datetime,
        batch_size: int,
    ) -> LangGraphCheckpointPruneResult:
        utc_cutoff = _aware_utc(cutoff)
        if batch_size < 1:
            raise ValueError("Checkpoint cleanup batch size must be positive.")

        async with self._session_factory() as session:
            namespace_keys = await _select_namespace_keys(
                session,
                limit=batch_size,
                rotation_seed=utc_cutoff.date().toordinal(),
            )

        result = LangGraphCheckpointPruneResult(cutoff=utc_cutoff)
        operational_failure: Exception | None = None
        for namespace_key in namespace_keys:
            try:
                namespace_result = await self._prune_namespace(
                    namespace_key=namespace_key,
                    cutoff=utc_cutoff,
                )
            except UnsafeCheckpointNamespace:
                # No payload is logged and later independent namespaces still run.
                logger.warning(
                    "Skipped unsafe PDF-chat checkpoint namespace. thread_id=%s",
                    namespace_key,
                )
                namespace_result = LangGraphCheckpointPruneResult(
                    cutoff=utc_cutoff,
                    namespaces_scanned=1,
                    unsafe_namespaces_skipped=1,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to clean PDF-chat checkpoint namespace. thread_id=%s",
                    namespace_key,
                )
                operational_failure = operational_failure or exc
                namespace_result = LangGraphCheckpointPruneResult(
                    cutoff=utc_cutoff,
                    namespaces_scanned=1,
                )
            result = result.plus(namespace_result)
        if operational_failure is not None:
            raise CheckpointRetentionOperationError(
                "One or more checkpoint namespaces failed cleanup."
            ) from operational_failure
        return result

    async def _prune_namespace(
        self,
        *,
        namespace_key: str,
        cutoff: datetime,
    ) -> LangGraphCheckpointPruneResult:
        thread_id = _parse_pdf_chat_thread_key(namespace_key)
        # All supported chat/fork/thread mutations use this process-local gate.
        # Taking it before the SQL existence check closes the otherwise unsafe
        # window where a fork has copied old checkpoints but has not committed
        # its new ChatThread row yet.
        async with self._mutation_authority.local_chat_mutation():
            async with self._session_factory() as session, session.begin():
                # The lock orders cleanup against canonical message inserts and
                # canonical_revision updates.  Framework checkpoint writes remain
                # independent, but fresh writes cannot satisfy the 30-day cutoff.
                thread = await session.scalar(
                    select(ChatThread)
                    .where(ChatThread.id == thread_id)
                    .with_for_update()
                )
                if thread is None:
                    return await _delete_expired_orphan_namespace(
                        session,
                        namespace_key=namespace_key,
                        cutoff=cutoff,
                    )

                raw_records = await _load_namespace_records(
                    session,
                    namespace_key=namespace_key,
                    limit=self._max_checkpoints_per_namespace + 1,
                )
                if len(raw_records) > self._max_checkpoints_per_namespace:
                    raise UnsafeCheckpointNamespace(
                        "Checkpoint namespace exceeds its bounded scan limit."
                    )
                records = tuple(
                    _parse_checkpoint_record(
                        row,
                        thread_id=thread_id,
                        namespace_key=namespace_key,
                    )
                    for row in raw_records
                )

                messages = await _load_canonical_messages(
                    session,
                    thread_id=thread_id,
                    limit=self._max_canonical_messages_per_namespace + 1,
                )
                if len(messages) > self._max_canonical_messages_per_namespace:
                    raise UnsafeCheckpointNamespace(
                        "Canonical chat history exceeds its bounded scan limit."
                    )
                plan = _plan_live_namespace_cleanup(
                    thread_id=thread_id,
                    records=records,
                    canonical_messages=messages,
                    cutoff=cutoff,
                    max_components=1,
                )
                writes_deleted = await _delete_checkpoint_writes(
                    session,
                    namespace_key=namespace_key,
                    checkpoint_ids=plan.checkpoint_ids,
                )
                checkpoints_deleted = await _delete_checkpoints(
                    session,
                    namespace_key=namespace_key,
                    checkpoint_ids=plan.checkpoint_ids,
                )
                blobs_deleted = await _delete_unreferenced_candidate_blobs(
                    session,
                    namespace_key=namespace_key,
                    candidates=plan.candidate_blob_versions,
                )
                orphan_writes = await _count_orphan_writes(
                    session,
                    namespace_key=namespace_key,
                )
                uncertain_blobs = await _count_unreferenced_blobs(
                    session,
                    namespace_key=namespace_key,
                )
                return LangGraphCheckpointPruneResult(
                    cutoff=cutoff,
                    namespaces_scanned=1,
                    abandoned_checkpoints_deleted=checkpoints_deleted,
                    checkpoint_writes_deleted=writes_deleted,
                    unreferenced_blobs_deleted=blobs_deleted,
                    orphan_writes_preserved=orphan_writes,
                    uncertain_blobs_preserved=uncertain_blobs,
                )


async def run_daily_langgraph_checkpoint_prune(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    mutation_authority: ChatMutationAuthority,
    gate: DailyRunGate,
    run_at: datetime,
    retention: timedelta,
    batch_size: int,
) -> LangGraphCheckpointPruneResult | None:
    """Run checkpoint retention once per successful UTC day, best effort."""

    utc_run_at = _aware_utc(run_at)
    if retention <= timedelta(0):
        raise ValueError("LangGraph checkpoint retention must be positive.")

    async def prune() -> LangGraphCheckpointPruneResult | None:
        cutoff = utc_run_at - retention
        try:
            result = await LangGraphCheckpointRetentionService(
                session_factory,
                mutation_authority=mutation_authority,
            ).prune(cutoff=cutoff, batch_size=batch_size)
        except Exception:
            logger.warning("Failed to prune PDF-chat LangGraph checkpoints.")
            return None
        logger.info(
            "Pruned PDF-chat LangGraph checkpoints before %s: "
            "namespaces=%s unsafe=%s orphan_namespaces=%s checkpoints=%s "
            "writes=%s blobs=%s orphan_writes_preserved=%s "
            "uncertain_blobs_preserved=%s.",
            result.cutoff.isoformat(),
            result.namespaces_scanned,
            result.unsafe_namespaces_skipped,
            result.orphan_namespaces_deleted,
            result.abandoned_checkpoints_deleted,
            result.checkpoint_writes_deleted,
            result.unreferenced_blobs_deleted,
            result.orphan_writes_preserved,
            result.uncertain_blobs_preserved,
        )
        return result

    return await gate.run(utc_run_at.date(), prune)


def _plan_live_namespace_cleanup(
    *,
    thread_id: UUID,
    records: Sequence[CheckpointRecord],
    canonical_messages: Sequence[ChatMessage],
    cutoff: datetime,
    max_components: int | None = None,
) -> NamespaceCleanupPlan:
    """Mark protected roots and return whole expired abandoned components."""

    if max_components is not None and max_components < 1:
        raise ValueError("Checkpoint component limit must be positive.")

    by_id = {record.checkpoint_id: record for record in records}
    if len(by_id) != len(records):
        raise UnsafeCheckpointNamespace("Checkpoint identities are duplicated.")
    children: dict[str, set[str]] = defaultdict(set)
    for record in records:
        parent_id = record.parent_checkpoint_id
        if parent_id is not None:
            if parent_id not in by_id:
                raise UnsafeCheckpointNamespace("Checkpoint parent is missing.")
            children[parent_id].add(record.checkpoint_id)
    _validate_acyclic(by_id)

    protected: set[str] = set()
    previous_assistant_checkpoint_id: str | None = None
    preceding_human: ChatMessage | None = None
    for message in canonical_messages:
        if message.role == ChatMessageRole.human:
            if preceding_human is not None:
                raise UnsafeCheckpointNamespace(
                    "Canonical chat history contains adjacent human turns."
                )
            preceding_human = message
            continue
        if message.role != ChatMessageRole.ai:
            continue
        try:
            ref = canonical_ref_from_assistant(message, thread_id=thread_id)
        except (CanonicalCheckpointError, TypeError, ValueError) as exc:
            raise UnsafeCheckpointNamespace(
                "Canonical assistant checkpoint reference is invalid."
            ) from exc
        head = by_id.get(ref.checkpoint_id)
        if (
            head is None
            or head.is_turn_input
            or head.turn_id != ref.turn_id
            or head.producer_assistant_run_id != ref.producer_assistant_run_id
        ):
            raise UnsafeCheckpointNamespace(
                "Canonical assistant checkpoint head is inconsistent."
            )
        ancestry = _ancestry_ids(head.checkpoint_id, by_id=by_id)
        if (
            previous_assistant_checkpoint_id is not None
            and previous_assistant_checkpoint_id not in ancestry
        ):
            raise UnsafeCheckpointNamespace(
                "Canonical assistant ancestry is truncated."
            )
        if preceding_human is None or preceding_human.turn_id != ref.turn_id:
            raise UnsafeCheckpointNamespace(
                "Canonical assistant has no matching human turn."
            )
        input_checkpoint_id = preceding_human.input_checkpoint_id
        if input_checkpoint_id is not None:
            _validate_human_input_checkpoint(
                preceding_human,
                checkpoint_id=input_checkpoint_id,
                by_id=by_id,
            )
            if input_checkpoint_id not in ancestry:
                raise UnsafeCheckpointNamespace(
                    "Canonical assistant does not descend from its selected input."
                )
        _protect_ancestry(head.checkpoint_id, by_id=by_id, protected=protected)
        previous_assistant_checkpoint_id = head.checkpoint_id
        preceding_human = None

    if canonical_messages and canonical_messages[-1].role == ChatMessageRole.human:
        human = canonical_messages[-1]
        turn_id = human.turn_id
        if turn_id is None:
            raise UnsafeCheckpointNamespace("Unanswered human turn is missing an id.")
        input_checkpoint_id = human.input_checkpoint_id
        if input_checkpoint_id is not None:
            input_record = by_id.get(input_checkpoint_id)
            if (
                input_record is None
                or not input_record.is_turn_input
                or input_record.turn_id != turn_id
                or input_record.input_human_message_id != human.id
            ):
                raise UnsafeCheckpointNamespace(
                    "Unanswered input checkpoint is inconsistent."
                )
            _protect_ancestry(
                input_record.checkpoint_id,
                by_id=by_id,
                protected=protected,
            )
            _protect_descendants(
                input_record.checkpoint_id,
                children=children,
                protected=protected,
            )
        else:
            legacy_attempts = [
                record
                for record in records
                if record.turn_id == turn_id and not record.is_turn_input
            ]
            if not legacy_attempts:
                raise UnsafeCheckpointNamespace(
                    "Legacy unanswered checkpoint attempts are unavailable."
                )
            for record in legacy_attempts:
                _protect_ancestry(
                    record.checkpoint_id,
                    by_id=by_id,
                    protected=protected,
                )

    abandoned = set(by_id).difference(protected)
    producer_members: dict[UUID, set[str]] = defaultdict(set)
    for checkpoint_id in abandoned:
        producer_id = by_id[checkpoint_id].producer_assistant_run_id
        if producer_id is not None:
            producer_members[producer_id].add(checkpoint_id)
    eligible_components: list[set[str]] = []
    visited: set[str] = set()
    utc_cutoff = _aware_utc(cutoff)
    for checkpoint_id in sorted(abandoned):
        if checkpoint_id in visited:
            continue
        component: set[str] = set()
        pending = [checkpoint_id]
        while pending:
            current = pending.pop()
            if current in visited or current not in abandoned:
                continue
            visited.add(current)
            component.add(current)
            parent = by_id[current].parent_checkpoint_id
            if parent is not None:
                pending.append(parent)
            pending.extend(children.get(current, ()))
            producer_id = by_id[current].producer_assistant_run_id
            if producer_id is not None:
                pending.extend(producer_members[producer_id])
        newest_activity = max(by_id[item].activity_at for item in component)
        if newest_activity < utc_cutoff:
            eligible_components.append(component)

    selected_components = (
        eligible_components
        if max_components is None
        else eligible_components[:max_components]
    )
    eligible_ids = set().union(*selected_components) if selected_components else set()

    blob_versions = {
        blob
        for checkpoint_id in eligible_ids
        for blob in by_id[checkpoint_id].blob_versions
    }
    return NamespaceCleanupPlan(
        checkpoint_ids=tuple(sorted(eligible_ids)),
        candidate_blob_versions=tuple(sorted(blob_versions)),
    )


def _parse_checkpoint_record(
    row: Mapping[str, Any],
    *,
    thread_id: UUID,
    namespace_key: str,
) -> CheckpointRecord:
    if namespace_key != f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}":
        raise UnsafeCheckpointNamespace("Checkpoint namespace identity is invalid.")
    if row.get("checkpoint_ns") != "":
        raise UnsafeCheckpointNamespace("Checkpoint sub-namespace is unexpected.")
    checkpoint_id = _nonblank_string(row.get("checkpoint_id"), "checkpoint id")
    checkpoint = row.get("checkpoint")
    metadata = row.get("metadata")
    if not isinstance(checkpoint, Mapping) or not isinstance(metadata, Mapping):
        raise UnsafeCheckpointNamespace("Checkpoint payload or metadata is invalid.")
    if checkpoint.get("id") != checkpoint_id:
        raise UnsafeCheckpointNamespace("Checkpoint payload id is inconsistent.")
    activity_at = _parse_checkpoint_timestamp(checkpoint.get("ts"))
    if metadata.get(CHAT_THREAD_ID_METADATA_KEY) != str(thread_id):
        raise UnsafeCheckpointNamespace("Checkpoint application thread is invalid.")
    if metadata.get(PDF_CHAT_CHECKPOINT_NS_METADATA_KEY) != PDF_CHAT_CHECKPOINT_NS:
        raise UnsafeCheckpointNamespace("Checkpoint application namespace is invalid.")
    turn_id = _uuid(metadata.get(CHAT_TURN_ID_METADATA_KEY), "checkpoint turn")

    kind = metadata.get(CHAT_CHECKPOINT_KIND_METADATA_KEY)
    if kind == PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND:
        if metadata.get(CHAT_ASSISTANT_RUN_ID_METADATA_KEY) is not None:
            raise UnsafeCheckpointNamespace(
                "Turn input checkpoint has an assistant producer."
            )
        producer_id = None
        human_id = _uuid(
            metadata.get(CHAT_HUMAN_MESSAGE_ID_METADATA_KEY),
            "turn input human",
        )
    elif kind is None:
        producer_id = _uuid(
            metadata.get(CHAT_ASSISTANT_RUN_ID_METADATA_KEY),
            "checkpoint producer",
        )
        human_id = None
    else:
        raise UnsafeCheckpointNamespace("Checkpoint kind is invalid.")

    raw_parent_id = row.get("parent_checkpoint_id")
    if raw_parent_id is None or raw_parent_id == PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID:
        parent_id = None
    else:
        parent_id = _nonblank_string(raw_parent_id, "checkpoint parent")

    channel_versions = checkpoint.get("channel_versions")
    if not isinstance(channel_versions, Mapping):
        raise UnsafeCheckpointNamespace("Checkpoint channel versions are invalid.")
    blob_versions: set[BlobVersion] = set()
    for channel, version in channel_versions.items():
        if not isinstance(channel, str) or not channel:
            raise UnsafeCheckpointNamespace("Checkpoint channel is invalid.")
        if not isinstance(version, str) or not version:
            raise UnsafeCheckpointNamespace("Checkpoint channel version is invalid.")
        blob_versions.add(BlobVersion(channel=channel, version=version))

    return CheckpointRecord(
        checkpoint_id=checkpoint_id,
        parent_checkpoint_id=parent_id,
        activity_at=activity_at,
        turn_id=turn_id,
        producer_assistant_run_id=producer_id,
        input_human_message_id=human_id,
        blob_versions=frozenset(blob_versions),
    )


def _parse_pdf_chat_thread_key(value: str) -> UUID:
    match = _THREAD_KEY_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError("LangGraph thread id is not a current PDF-chat namespace.")
    thread_id = UUID(match.group(1))
    if str(thread_id) != match.group(1):
        raise ValueError("LangGraph thread UUID is not canonical.")
    return thread_id


def _validate_acyclic(by_id: Mapping[str, CheckpointRecord]) -> None:
    complete: set[str] = set()
    for checkpoint_id in by_id:
        path: set[str] = set()
        current: str | None = checkpoint_id
        while current is not None and current not in complete:
            if current in path:
                raise UnsafeCheckpointNamespace("Checkpoint ancestry contains a cycle.")
            path.add(current)
            current = by_id[current].parent_checkpoint_id
        complete.update(path)


def _protect_ancestry(
    checkpoint_id: str,
    *,
    by_id: Mapping[str, CheckpointRecord],
    protected: set[str],
) -> None:
    current: str | None = checkpoint_id
    while current is not None and current not in protected:
        protected.add(current)
        current = by_id[current].parent_checkpoint_id


def _ancestry_ids(
    checkpoint_id: str,
    *,
    by_id: Mapping[str, CheckpointRecord],
) -> set[str]:
    ancestry: set[str] = set()
    current: str | None = checkpoint_id
    while current is not None:
        ancestry.add(current)
        current = by_id[current].parent_checkpoint_id
    return ancestry


def _protect_descendants(
    checkpoint_id: str,
    *,
    children: Mapping[str, set[str]],
    protected: set[str],
) -> None:
    pending = [checkpoint_id]
    while pending:
        current = pending.pop()
        protected.add(current)
        pending.extend(children.get(current, ()))


def _validate_human_input_checkpoint(
    human: ChatMessage,
    *,
    checkpoint_id: str,
    by_id: Mapping[str, CheckpointRecord],
) -> CheckpointRecord:
    turn_id = human.turn_id
    input_record = by_id.get(checkpoint_id)
    if (
        turn_id is None
        or input_record is None
        or not input_record.is_turn_input
        or input_record.turn_id != turn_id
        or input_record.input_human_message_id != human.id
    ):
        raise UnsafeCheckpointNamespace("Canonical human input is inconsistent.")
    return input_record


async def _select_namespace_keys(
    session: AsyncSession,
    *,
    limit: int,
    rotation_seed: int,
) -> tuple[str, ...]:
    # The regex is only a coarse database filter; every selected value is parsed
    # strictly before it can appear in a destructive predicate.
    count = await session.scalar(
        text(
            """
            SELECT count(*)
            FROM (
                SELECT thread_id FROM checkpoints
                UNION
                SELECT thread_id FROM checkpoint_writes
                UNION
                SELECT thread_id FROM checkpoint_blobs
            ) AS namespaces
            WHERE thread_id ~ :pattern
            """
        ),
        {"pattern": _THREAD_KEY_PATTERN.pattern},
    )
    namespace_count = int(count or 0)
    if namespace_count == 0:
        return ()
    selected_count = min(limit, namespace_count)
    # Rotate the bounded deterministic window each UTC day.  A fixed first-N
    # query can permanently starve later namespaces when early live namespaces
    # contain only retained canonical history.
    offset = (rotation_seed * limit) % namespace_count
    first_count = min(selected_count, namespace_count - offset)
    selected = await _select_namespace_key_page(
        session,
        offset=offset,
        limit=first_count,
    )
    if len(selected) < selected_count:
        selected += await _select_namespace_key_page(
            session,
            offset=0,
            limit=selected_count - len(selected),
        )
    return selected


async def _select_namespace_key_page(
    session: AsyncSession,
    *,
    offset: int,
    limit: int,
) -> tuple[str, ...]:
    if limit == 0:
        return ()
    result = await session.execute(
        text(
            """
            SELECT thread_id
            FROM (
                SELECT thread_id FROM checkpoints
                UNION
                SELECT thread_id FROM checkpoint_writes
                UNION
                SELECT thread_id FROM checkpoint_blobs
            ) AS namespaces
            WHERE thread_id ~ :pattern
            ORDER BY thread_id
            OFFSET :offset
            LIMIT :limit
            """
        ),
        {
            "pattern": _THREAD_KEY_PATTERN.pattern,
            "offset": offset,
            "limit": limit,
        },
    )
    return tuple(str(value) for value in result.scalars())


async def _load_namespace_records(
    session: AsyncSession,
    *,
    namespace_key: str,
    limit: int,
) -> tuple[Mapping[str, Any], ...]:
    result = await session.execute(
        text(
            """
            SELECT checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                   checkpoint, metadata
            FROM checkpoints
            WHERE thread_id = :thread_id
            ORDER BY checkpoint_ns, checkpoint_id
            LIMIT :limit
            FOR UPDATE
            """
        ),
        {"thread_id": namespace_key, "limit": limit},
    )
    return tuple(dict(row._mapping) for row in result)


async def _load_canonical_messages(
    session: AsyncSession,
    *,
    thread_id: UUID,
    limit: int,
) -> tuple[ChatMessage, ...]:
    """Load only the canonical identity fields needed by retention analysis."""

    result = await session.execute(
        select(
            ChatMessage.id,
            ChatMessage.thread_id,
            ChatMessage.role,
            ChatMessage.metadata_json,
            ChatMessage.input_checkpoint_id,
            ChatMessage.turn_id,
        )
        .where(ChatMessage.thread_id == thread_id)
        .where(ChatMessage.role.in_((ChatMessageRole.human, ChatMessageRole.ai)))
        .order_by(ChatMessage.canonical_index.asc(), ChatMessage.id.asc())
        .limit(limit)
    )
    return tuple(
        ChatMessage(
            id=row.id,
            thread_id=row.thread_id,
            role=row.role,
            parts_json={"parts": []},
            search_text="",
            metadata_json=row.metadata_json,
            input_checkpoint_id=row.input_checkpoint_id,
            turn_id=row.turn_id,
        )
        for row in result
    )


async def _delete_expired_orphan_namespace(
    session: AsyncSession,
    *,
    namespace_key: str,
    cutoff: datetime,
) -> LangGraphCheckpointPruneResult:
    summary = (
        await session.execute(
            text(
                """
                SELECT
                    count(*) AS checkpoint_count,
                    bool_and(
                        jsonb_typeof(checkpoint -> 'ts') = 'string'
                        AND pg_input_is_valid(
                            checkpoint ->> 'ts',
                            'timestamp with time zone'
                        )
                    ) AS timestamps_valid,
                    max(
                        CASE
                            WHEN pg_input_is_valid(
                                checkpoint ->> 'ts',
                                'timestamp with time zone'
                            )
                            THEN (checkpoint ->> 'ts')::timestamptz
                        END
                    ) AS newest_activity
                FROM checkpoints
                WHERE thread_id = :thread_id
                """
            ),
            {"thread_id": namespace_key},
        )
    ).one()
    checkpoint_count = int(summary.checkpoint_count or 0)
    if checkpoint_count == 0:
        # Writes and blobs have no activity timestamp, so their age cannot be
        # proved without at least one checkpoint row.
        raise UnsafeCheckpointNamespace("Orphan namespace age is unavailable.")
    newest_activity = summary.newest_activity
    if summary.timestamps_valid is not True or not isinstance(
        newest_activity, datetime
    ):
        raise UnsafeCheckpointNamespace("Orphan namespace activity is invalid.")
    if _aware_utc(newest_activity) >= cutoff:
        return LangGraphCheckpointPruneResult(cutoff=cutoff, namespaces_scanned=1)

    checkpoints_deleted = await _delete_all_namespace_rows(
        session, table="checkpoints", namespace_key=namespace_key
    )
    blobs_deleted = await _delete_all_namespace_rows(
        session, table="checkpoint_blobs", namespace_key=namespace_key
    )
    writes_deleted = await _delete_all_namespace_rows(
        session, table="checkpoint_writes", namespace_key=namespace_key
    )
    return LangGraphCheckpointPruneResult(
        cutoff=cutoff,
        namespaces_scanned=1,
        orphan_namespaces_deleted=1,
        abandoned_checkpoints_deleted=checkpoints_deleted,
        checkpoint_writes_deleted=writes_deleted,
        unreferenced_blobs_deleted=blobs_deleted,
    )


async def _delete_all_namespace_rows(
    session: AsyncSession,
    *,
    table: str,
    namespace_key: str,
) -> int:
    if table not in {"checkpoints", "checkpoint_blobs", "checkpoint_writes"}:
        raise ValueError("Unexpected LangGraph checkpoint table.")
    result = await session.execute(
        text(f"DELETE FROM {table} WHERE thread_id = :thread_id"),
        {"thread_id": namespace_key},
    )
    return int(cast(CursorResult[Any], result).rowcount or 0)


async def _delete_checkpoint_writes(
    session: AsyncSession,
    *,
    namespace_key: str,
    checkpoint_ids: Sequence[str],
) -> int:
    return await _delete_rows_by_checkpoint_ids(
        session,
        table="checkpoint_writes",
        namespace_key=namespace_key,
        checkpoint_ids=checkpoint_ids,
    )


async def _delete_checkpoints(
    session: AsyncSession,
    *,
    namespace_key: str,
    checkpoint_ids: Sequence[str],
) -> int:
    return await _delete_rows_by_checkpoint_ids(
        session,
        table="checkpoints",
        namespace_key=namespace_key,
        checkpoint_ids=checkpoint_ids,
    )


async def _delete_rows_by_checkpoint_ids(
    session: AsyncSession,
    *,
    table: str,
    namespace_key: str,
    checkpoint_ids: Sequence[str],
) -> int:
    if not checkpoint_ids:
        return 0
    if table not in {"checkpoints", "checkpoint_writes"}:
        raise ValueError("Unexpected LangGraph checkpoint table.")
    statement = text(
        f"""
        DELETE FROM {table}
        WHERE thread_id = :thread_id
          AND checkpoint_ns = ''
          AND checkpoint_id IN :checkpoint_ids
        """
    ).bindparams(bindparam("checkpoint_ids", expanding=True))
    result = await session.execute(
        statement,
        {
            "thread_id": namespace_key,
            "checkpoint_ids": tuple(checkpoint_ids),
        },
    )
    return int(cast(CursorResult[Any], result).rowcount or 0)


async def _delete_unreferenced_candidate_blobs(
    session: AsyncSession,
    *,
    namespace_key: str,
    candidates: Sequence[BlobVersion],
) -> int:
    deleted = 0
    # The cleanup batch bounds checkpoint components, while this exact-key loop
    # avoids dynamic identifiers and keeps shared-version checks explicit.
    for candidate in candidates:
        result = await session.execute(
            text(
                """
                DELETE FROM checkpoint_blobs AS blob
                WHERE blob.thread_id = :thread_id
                  AND blob.checkpoint_ns = ''
                  AND blob.channel = :channel
                  AND blob.version = :version
                  AND NOT EXISTS (
                      SELECT 1
                      FROM checkpoints AS checkpoint_row,
                           jsonb_each_text(
                               checkpoint_row.checkpoint -> 'channel_versions'
                           ) AS referenced(channel, version)
                      WHERE checkpoint_row.thread_id = blob.thread_id
                        AND checkpoint_row.checkpoint_ns = blob.checkpoint_ns
                        AND referenced.channel = blob.channel
                        AND referenced.version = blob.version
                  )
                """
            ),
            {
                "thread_id": namespace_key,
                "channel": candidate.channel,
                "version": candidate.version,
            },
        )
        deleted += int(cast(CursorResult[Any], result).rowcount or 0)
    return deleted


async def _count_orphan_writes(
    session: AsyncSession,
    *,
    namespace_key: str,
) -> int:
    value = await session.scalar(
        text(
            """
            SELECT count(*)
            FROM checkpoint_writes AS write_row
            WHERE write_row.thread_id = :thread_id
              AND write_row.checkpoint_ns = ''
              AND NOT EXISTS (
                  SELECT 1 FROM checkpoints AS checkpoint_row
                  WHERE checkpoint_row.thread_id = write_row.thread_id
                    AND checkpoint_row.checkpoint_ns = write_row.checkpoint_ns
                    AND checkpoint_row.checkpoint_id = write_row.checkpoint_id
              )
            """
        ),
        {"thread_id": namespace_key},
    )
    return int(value or 0)


async def _count_unreferenced_blobs(
    session: AsyncSession,
    *,
    namespace_key: str,
) -> int:
    value = await session.scalar(
        text(
            """
            SELECT count(*)
            FROM checkpoint_blobs AS blob
            WHERE blob.thread_id = :thread_id
              AND blob.checkpoint_ns = ''
              AND NOT EXISTS (
                  SELECT 1
                  FROM checkpoints AS checkpoint_row,
                       jsonb_each_text(
                           checkpoint_row.checkpoint -> 'channel_versions'
                       ) AS referenced(channel, version)
                  WHERE checkpoint_row.thread_id = blob.thread_id
                    AND checkpoint_row.checkpoint_ns = blob.checkpoint_ns
                    AND referenced.channel = blob.channel
                    AND referenced.version = blob.version
              )
            """
        ),
        {"thread_id": namespace_key},
    )
    return int(value or 0)


def _parse_checkpoint_timestamp(value: object) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise UnsafeCheckpointNamespace("Checkpoint activity time is invalid.")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise UnsafeCheckpointNamespace("Checkpoint activity time is invalid.") from exc
    try:
        return _aware_utc(parsed)
    except ValueError as exc:
        raise UnsafeCheckpointNamespace("Checkpoint activity time is invalid.") from exc


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Checkpoint cleanup time must be timezone-aware.")
    return value.astimezone(UTC)


def _nonblank_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise UnsafeCheckpointNamespace(f"{label.capitalize()} is invalid.")
    return value


def _uuid(value: object, label: str) -> UUID:
    raw = _nonblank_string(value, label)
    try:
        parsed = UUID(raw)
    except ValueError as exc:
        raise UnsafeCheckpointNamespace(f"{label.capitalize()} is invalid.") from exc
    if str(parsed) != raw:
        raise UnsafeCheckpointNamespace(f"{label.capitalize()} is not canonical.")
    return parsed


__all__ = [
    "LangGraphCheckpointPruneResult",
    "LangGraphCheckpointRetentionService",
    "run_daily_langgraph_checkpoint_prune",
]
