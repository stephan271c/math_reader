"""Database boundary for chat threads and visible messages.

Existing thread metadata is freshly reloaded before each merge. The supported
API process serializes those reload/merge/commit transactions through its one
local chat mutation authority; this repository does not claim a cross-process
fence.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from base64 import urlsafe_b64decode, urlsafe_b64encode
from binascii import Error as Base64DecodeError
from hashlib import sha256
import json
from types import MappingProxyType
from typing import Any, cast
from uuid import UUID
from uuid import uuid4

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased, selectinload, undefer
from sqlalchemy.sql.elements import ColumnElement

from app.chat.checkpoints import (
    CanonicalCheckpointError,
    CanonicalCheckpointRef,
    canonical_assistant_metadata,
)
from app.chat.models import (
    ChatHistoryRevision,
    ChatMessage,
    ChatThread,
    ChatThreadCreationRequest,
)
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatHistoryCursorInvalidError,
    ChatHistoryRevisionConflictError,
    ChatHistoryRevisionGapError,
    ChatThreadCreationReplayUnavailableError,
    ChatThreadIdempotencyConflictError,
    ThreadNotFoundError,
)
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.types import (
    ChatContextBaselineInvalidError,
    PdfChatContextBaseline,
)
from app.chat.context.message_metadata_types import (
    CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION,
    HumanChatMessageMetadataV2,
    human_metadata_to_storage,
)
from app.chat.context.assistant_metadata import (
    AssistantMessageMetadata,
    assistant_metadata_to_storage,
)
from app.chat.context.selection_types import (
    ChatSelection,
    chat_selections_to_storage_v1,
)
from app.chat.context.turn_context_snapshot import (
    TurnContextSnapshot,
    TurnContextSnapshotDecodeError,
)
from app.chat.context.project_documents import (
    PROJECT_DOCUMENT_SNAPSHOT_LEDGER_METADATA_KEY,
    document_ledger_from_metadata,
    document_ledger_to_metadata,
)
from app.chat.thread_workspace_state import (
    THREAD_WORKSPACE_STATE_METADATA_KEY,
    ThreadWorkspaceState,
    ThreadWorkspaceStateInvariantError,
    empty_thread_workspace_state,
    reconcile_project_documents,
    thread_metadata_mapping,
    workspace_state_from_input,
    workspace_state_from_metadata,
    workspace_state_to_metadata,
)
from app.db.upsert import dialect_upsert_insert
from app.documents.models import DocumentChatAnchor
from app.projects.exceptions import ProjectNotFoundError
from app.projects.repository import ProjectsRepository
from app.projects.snapshots import ProjectDocumentSnapshot

VISIBLE_CHAT_ROLES = (ChatMessageRole.human, ChatMessageRole.ai)
CANONICAL_SYNC_MAX_MESSAGES = 200
CANONICAL_SYNC_MAX_MARKERS = 512
FORK_BASE_TITLE_METADATA_KEY = "chat_fork_base_title"
FORK_INDEX_METADATA_KEY = "chat_fork_index"
FORK_NAMING_BASE_TITLE_METADATA_KEY = "chat_fork_naming_base_title"
FORK_SOURCE_MESSAGE_ID_METADATA_KEY = "chat_fork_source_message_id"
FORK_SOURCE_THREAD_ID_METADATA_KEY = "chat_fork_source_thread_id"
# Chat ordering is intentionally timestamp-based for this local single-user app.
# Random UUIDs are not causal tie-breakers; a per-thread message_index would be
# the stricter model if multi-writer ordering matters.


class ChatMessagesMissingError(RuntimeError):
    """Raised when a caller asks for a thread-scoped message set that is incomplete."""

    def __init__(self, *, thread_id: UUID, missing_message_ids: Sequence[UUID]) -> None:
        self.thread_id = thread_id
        self.missing_message_ids = tuple(missing_message_ids)
        missing = ", ".join(str(message_id) for message_id in missing_message_ids)
        super().__init__(f"Chat messages not found for thread {thread_id}: {missing}.")


@dataclass(frozen=True, slots=True)
class ChatThreadWorkspaceRead:
    thread: ChatThread
    workspace_state: ThreadWorkspaceState


@dataclass(frozen=True, slots=True)
class ProjectThreadSummaryRow:
    id: UUID
    project_id: UUID
    title: str
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class ChatThreadForkClone:
    """Uncommitted relational fork state plus its complete identity mapping."""

    thread: ChatThread
    message_id_map: Mapping[UUID, UUID]


@dataclass(frozen=True, slots=True)
class CanonicalChatHistory:
    """Visible messages and the revision read in the same SQL snapshot."""

    canonical_revision: int
    messages: tuple[ChatMessage, ...]


@dataclass(frozen=True, slots=True)
class CanonicalChatHistoryPage:
    """One bounded chronological page from the current canonical transcript."""

    canonical_revision: int
    messages: tuple[ChatMessage, ...]
    has_more: bool
    next_cursor: str | None


@dataclass(frozen=True, slots=True)
class CanonicalChatHistorySync:
    """Canonical suffix replacing everything after one preserved message."""

    canonical_revision: int
    prefix_last_message_id: UUID | None
    messages: tuple[ChatMessage, ...]


@dataclass(frozen=True, slots=True)
class _ChatHistoryCursor:
    thread_id: UUID
    canonical_revision: int
    canonical_index: int
    message_id: UUID


class ChatRepository:
    """Persistence boundary for chat state; callers own transaction commits."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_thread(
        self,
        *,
        project_id: UUID,
        title: str,
    ) -> ChatThread:
        thread = ChatThread(
            project_id=project_id,
            title=_normalize_thread_title(title),
        )
        self.session.add(thread)
        await self.session.flush()
        await self.session.refresh(thread)
        return thread

    async def create_thread_idempotently(
        self,
        *,
        project_id: UUID,
        idempotency_key: str,
        title: str,
        open_document_ids: Sequence[UUID] | None = None,
        active_document_id: UUID | None = None,
        page_by_document_id: Mapping[UUID, int] | None = None,
    ) -> ChatThreadWorkspaceRead:
        """Create one server-addressed thread or replay its durable receipt."""
        project = await ProjectsRepository(self.session).get(project_id)
        if project is None:
            raise ProjectNotFoundError()

        workspace_state = empty_thread_workspace_state()
        metadata_json: dict[str, Any] | None = None
        if open_document_ids is not None:
            valid_document_ids = set(
                await ProjectsRepository(self.session).list_project_document_ids(
                    project_id
                )
            )
            workspace_state = workspace_state_from_input(
                open_document_ids=open_document_ids,
                active_document_id=active_document_id,
                page_by_document_id=page_by_document_id or {},
                valid_document_ids=valid_document_ids,
            )
            metadata_json = {
                THREAD_WORKSPACE_STATE_METADATA_KEY: workspace_state_to_metadata(
                    workspace_state
                )
            }
        normalized_title = _normalize_thread_title(title)
        payload_fingerprint = _thread_creation_payload_fingerprint(
            title=normalized_title,
            workspace_state=workspace_state,
        )
        key_digest = sha256(idempotency_key.encode("utf-8")).hexdigest()
        existing_request = await self._get_thread_creation_request(
            project_id=project_id,
            key_digest=key_digest,
        )
        if existing_request is not None:
            return await self._replay_thread_creation_request(
                existing_request,
                payload_fingerprint=payload_fingerprint,
            )

        candidate = ChatThread(
            project_id=project_id,
            title=normalized_title,
            metadata_json=metadata_json,
        )
        self.session.add(candidate)
        await self.session.flush()

        receipt_id = uuid4()
        inserted_receipt_id = await self.session.scalar(
            dialect_upsert_insert(self.session, ChatThreadCreationRequest)
            .values(
                id=receipt_id,
                project_id=project_id,
                idempotency_key_digest=key_digest,
                payload_fingerprint=payload_fingerprint,
                thread_id=candidate.id,
            )
            .on_conflict_do_nothing(
                index_elements=[
                    ChatThreadCreationRequest.project_id,
                    ChatThreadCreationRequest.idempotency_key_digest,
                ]
            )
            .returning(ChatThreadCreationRequest.id)
        )
        if inserted_receipt_id is not None:
            await self.session.refresh(candidate)
            return ChatThreadWorkspaceRead(
                thread=candidate,
                workspace_state=workspace_state,
            )

        # A concurrent request won the project/key receipt. The candidate has
        # never been committed and must not become an orphan thread.
        await self.session.delete(candidate)
        await self.session.flush()
        existing_request = await self._get_thread_creation_request(
            project_id=project_id,
            key_digest=key_digest,
        )
        if existing_request is None:
            raise RuntimeError("Idempotent chat thread creation returned no receipt.")
        return await self._replay_thread_creation_request(
            existing_request,
            payload_fingerprint=payload_fingerprint,
        )

    async def _get_thread_creation_request(
        self,
        *,
        project_id: UUID,
        key_digest: str,
    ) -> ChatThreadCreationRequest | None:
        return await self.session.scalar(
            select(ChatThreadCreationRequest).where(
                ChatThreadCreationRequest.project_id == project_id,
                ChatThreadCreationRequest.idempotency_key_digest == key_digest,
            )
        )

    async def _replay_thread_creation_request(
        self,
        request: ChatThreadCreationRequest,
        *,
        payload_fingerprint: str,
    ) -> ChatThreadWorkspaceRead:
        if request.payload_fingerprint != payload_fingerprint:
            raise ChatThreadIdempotencyConflictError()
        if request.thread_id is None:
            raise ChatThreadCreationReplayUnavailableError()
        thread = await self.get_thread_basic(request.thread_id)
        if thread is None:
            raise ChatThreadCreationReplayUnavailableError()
        if thread.project_id != request.project_id:
            raise ThreadNotFoundError()
        return await self.thread_workspace_read(thread)

    async def fork_thread_at_message(
        self,
        *,
        source_thread: ChatThread,
        assistant_message: ChatMessage,
        open_document_ids: Sequence[UUID],
        active_document_id: UUID | None,
        page_by_document_id: Mapping[UUID, int],
    ) -> ChatThreadForkClone:
        """Clone persisted conversation state through one assistant message."""

        source_thread_id = source_thread.id
        source_messages = list(
            (
                await self.session.scalars(
                    _visible_messages_select(source_thread_id)
                    .options(undefer(ChatMessage.turn_context_json))
                    .order_by(ChatMessage.canonical_index.asc(), ChatMessage.id.asc())
                )
            ).all()
        )
        visible_prefix: list[ChatMessage] = []
        for message in source_messages:
            if message.role not in VISIBLE_CHAT_ROLES:
                continue
            visible_prefix.append(message)
            if message.id == assistant_message.id:
                break
        else:
            raise ValueError("Assistant fork target is not in the source thread.")

        messages_to_copy = visible_prefix

        fork_base_title, fork_index = await self._next_fork_identity(source_thread)
        fork_title = _fork_title(fork_base_title, fork_index)
        baseline = self.get_thread_context_baseline(source_thread)
        if baseline is None:
            raise ChatContextBaselineInvalidError(
                "Persisted chat context baseline metadata is missing for fork."
            )
        fork_document_snapshots = _project_document_snapshots_for_fork_prefix(
            baseline=baseline,
            human_messages=tuple(
                message
                for message in visible_prefix
                if message.role == ChatMessageRole.human
            ),
        )
        metadata = {
            "context_baseline": baseline.to_metadata(),
            PROJECT_DOCUMENT_SNAPSHOT_LEDGER_METADATA_KEY: (
                document_ledger_to_metadata(fork_document_snapshots)
            ),
            FORK_BASE_TITLE_METADATA_KEY: fork_base_title,
            FORK_INDEX_METADATA_KEY: fork_index,
            FORK_NAMING_BASE_TITLE_METADATA_KEY: fork_base_title,
            FORK_SOURCE_THREAD_ID_METADATA_KEY: str(source_thread_id),
            FORK_SOURCE_MESSAGE_ID_METADATA_KEY: str(assistant_message.id),
        }
        forked_thread = ChatThread(
            project_id=source_thread.project_id,
            title=fork_title,
            metadata_json=metadata,
            canonical_revision=1,
        )
        self.session.add(forked_thread)
        await self.session.flush()

        message_id_map = {message.id: uuid4() for message in messages_to_copy}
        forked_thread_id = forked_thread.id
        visible_clones = [
            _forked_message(
                message,
                forked_thread_id=forked_thread_id,
                message_id_map=message_id_map,
            )
            for message in visible_prefix
        ]
        self.session.add_all(visible_clones)
        self.session.add(
            ChatHistoryRevision(
                thread_id=forked_thread_id,
                revision=1,
                prefix_last_message_id=None,
            )
        )
        await self.session.flush()

        await self._copy_message_anchors(
            source_thread_id=source_thread_id,
            target_thread_id=forked_thread_id,
            message_id_map=message_id_map,
        )
        await self.replace_thread_workspace_state(
            forked_thread,
            open_document_ids=open_document_ids,
            active_document_id=active_document_id,
            page_by_document_id=page_by_document_id,
            valid_document_ids=await ProjectsRepository(
                self.session
            ).list_project_document_ids(forked_thread.project_id),
        )
        return ChatThreadForkClone(
            thread=forked_thread,
            message_id_map=MappingProxyType(message_id_map),
        )

    async def _next_fork_identity(
        self,
        source_thread: ChatThread,
    ) -> tuple[str, int]:
        source_metadata = thread_metadata_mapping(source_thread.metadata_json)
        stored_base = source_metadata.get(FORK_NAMING_BASE_TITLE_METADATA_KEY)
        if not isinstance(stored_base, str) or not stored_base.strip():
            stored_base = source_metadata.get(FORK_BASE_TITLE_METADATA_KEY)
        base_title = (
            stored_base.strip()
            if isinstance(stored_base, str) and stored_base.strip()
            else source_thread.title
        )
        result = await self.session.execute(
            select(ChatThread.metadata_json).where(
                ChatThread.project_id == source_thread.project_id
            )
        )
        highest_index = 1
        for (metadata_json,) in result.all():
            metadata = thread_metadata_mapping(metadata_json)
            if metadata.get(FORK_BASE_TITLE_METADATA_KEY) != base_title:
                continue
            index = metadata.get(FORK_INDEX_METADATA_KEY)
            if isinstance(index, int) and not isinstance(index, bool):
                highest_index = max(highest_index, index)
        return base_title, highest_index + 1

    async def _copy_message_anchors(
        self,
        *,
        source_thread_id: UUID,
        target_thread_id: UUID,
        message_id_map: Mapping[UUID, UUID],
    ) -> None:
        if not message_id_map:
            return
        result = await self.session.scalars(
            select(DocumentChatAnchor)
            .where(DocumentChatAnchor.thread_id == source_thread_id)
            .where(DocumentChatAnchor.message_id.in_(tuple(message_id_map)))
        )
        for anchor in result.all():
            source_message_id = anchor.message_id
            if source_message_id is None:
                raise RuntimeError("Selected message anchor has no owning message.")
            self.session.add(
                DocumentChatAnchor(
                    document_id=anchor.document_id,
                    thread_id=target_thread_id,
                    message_id=message_id_map[source_message_id],
                    selection_index=anchor.selection_index,
                    source=anchor.source,
                    selected_text=anchor.selected_text,
                    pages_json=deepcopy(anchor.pages_json),
                    source_offsets_json=deepcopy(anchor.source_offsets_json),
                    sentence_indices_json=deepcopy(anchor.sentence_indices_json),
                    created_at=anchor.created_at,
                    updated_at=anchor.updated_at,
                )
            )
        await self.session.flush()

    async def list_project_thread_previews(
        self,
        project_id: UUID,
        *,
        offset: int | None = None,
        limit: int | None = None,
    ) -> list[ProjectThreadSummaryRow]:
        statement = (
            select(
                ChatThread.id,
                ChatThread.project_id,
                ChatThread.title,
                ChatThread.updated_at,
            )
            .where(ChatThread.project_id == project_id)
            .order_by(ChatThread.updated_at.desc())
        )
        if offset is not None:
            statement = statement.offset(offset)
        if limit is not None:
            statement = statement.limit(limit)
        result = await self.session.execute(statement)
        return [ProjectThreadSummaryRow(*row) for row in result.tuples()]

    async def get_thread(self, thread_id: UUID) -> ChatThread | None:
        result = await self.session.scalar(
            select(ChatThread)
            .options(selectinload(ChatThread.messages))
            .where(ChatThread.id == thread_id)
        )
        return result

    async def get_thread_basic(self, thread_id: UUID) -> ChatThread | None:
        return await self.session.get(ChatThread, thread_id)

    async def get_thread_workspace_read(
        self,
        thread_id: UUID,
    ) -> ChatThreadWorkspaceRead | None:
        thread = await self.get_thread_basic(thread_id)
        if thread is None:
            return None
        return await self.thread_workspace_read(thread)

    async def thread_workspace_read(
        self,
        thread: ChatThread,
        *,
        project_document_ids: Collection[UUID] | None = None,
    ) -> ChatThreadWorkspaceRead:
        workspace_state = await self.read_thread_workspace_state(
            thread,
            project_document_ids=project_document_ids,
        )
        return ChatThreadWorkspaceRead(
            thread=thread,
            workspace_state=workspace_state,
        )

    async def update_thread(
        self,
        thread_id: UUID,
        *,
        title: str,
    ) -> ChatThread:
        thread = await self.reload_thread_for_metadata_mutation(thread_id)
        normalized_title = _normalize_thread_title(title)
        if normalized_title != thread.title:
            thread.title = normalized_title
            self._merge_thread_metadata(
                thread,
                values={FORK_NAMING_BASE_TITLE_METADATA_KEY: normalized_title},
            )
        await self.session.flush()
        await self.session.refresh(thread)
        return thread

    async def read_thread_workspace_state(
        self,
        thread: ChatThread,
        *,
        project_document_ids: Collection[UUID] | None = None,
    ) -> ThreadWorkspaceState:
        """Return a canonical workspace view without mutating stored metadata."""

        metadata = thread_metadata_mapping(thread.metadata_json)
        if THREAD_WORKSPACE_STATE_METADATA_KEY not in metadata:
            return empty_thread_workspace_state()
        project_id = thread.project_id
        valid_document_ids = (
            set(project_document_ids)
            if project_document_ids is not None
            else set(
                await ProjectsRepository(self.session).list_project_document_ids(
                    project_id
                )
            )
        )
        try:
            workspace_state = workspace_state_from_metadata(
                metadata[THREAD_WORKSPACE_STATE_METADATA_KEY]
            )
        except ThreadWorkspaceStateInvariantError as exc:
            raise ThreadWorkspaceStateInvariantError(
                "Persisted thread workspace state metadata is invalid for "
                f"chat thread {thread.id}."
            ) from exc
        return reconcile_project_documents(
            workspace_state,
            valid_document_ids=valid_document_ids,
        )

    async def update_thread_workspace_state(
        self,
        thread_id: UUID,
        *,
        open_document_ids: Sequence[UUID],
        active_document_id: UUID | None,
        page_by_document_id: Mapping[UUID, int],
    ) -> ThreadWorkspaceState:
        """Validate and persist the authoritative PDF workspace for one thread."""

        thread = await self.reload_thread_for_metadata_mutation(thread_id)
        workspace_state = await self.replace_thread_workspace_state(
            thread,
            open_document_ids=open_document_ids,
            active_document_id=active_document_id,
            page_by_document_id=page_by_document_id,
            valid_document_ids=await ProjectsRepository(
                self.session
            ).list_project_document_ids(thread.project_id),
        )
        return workspace_state

    async def replace_thread_workspace_state(
        self,
        thread: ChatThread,
        *,
        open_document_ids: Sequence[UUID],
        active_document_id: UUID | None,
        page_by_document_id: Mapping[UUID, int],
        valid_document_ids: Collection[UUID],
    ) -> ThreadWorkspaceState:
        """Validate and replace workspace metadata in the caller's transaction."""

        workspace_state = workspace_state_from_input(
            open_document_ids=open_document_ids,
            active_document_id=active_document_id,
            page_by_document_id=page_by_document_id,
            valid_document_ids=valid_document_ids,
        )
        workspace_metadata = workspace_state_to_metadata(workspace_state)
        stored_metadata = thread_metadata_mapping(thread.metadata_json)
        if (
            stored_metadata.get(THREAD_WORKSPACE_STATE_METADATA_KEY)
            != workspace_metadata
        ):
            self._merge_thread_metadata(
                thread,
                values={THREAD_WORKSPACE_STATE_METADATA_KEY: workspace_metadata},
            )
        thread.updated_at = datetime.now(UTC)
        return workspace_state

    async def reload_thread_for_metadata_mutation(
        self,
        thread_id: UUID,
        *,
        project_id: UUID | None = None,
    ) -> ChatThread:
        """Freshly reload one row inside the API's local mutation authority."""

        statement = (
            select(ChatThread)
            .where(ChatThread.id == thread_id)
            .execution_options(populate_existing=True, autoflush=False)
        )
        with self.session.no_autoflush:
            thread = await self.session.scalar(statement)
        if thread is None or (
            project_id is not None and thread.project_id != project_id
        ):
            raise ThreadNotFoundError()
        return thread

    def _merge_thread_metadata(
        self,
        thread: ChatThread,
        *,
        values: Mapping[str, Any] | None = None,
        remove_keys: Collection[str] = (),
    ) -> dict[str, Any]:
        """Merge thread metadata keys while preserving unrelated persisted state."""

        metadata = dict(thread_metadata_mapping(thread.metadata_json))
        for key in remove_keys:
            metadata.pop(key, None)
        for key, value in (values or {}).items():
            metadata[key] = deepcopy(value)
        thread.metadata_json = metadata
        return metadata

    def set_thread_context_baseline(
        self,
        thread: ChatThread,
        *,
        baseline: PdfChatContextBaseline,
    ) -> None:
        self._merge_thread_metadata(
            thread,
            values={"context_baseline": baseline.to_metadata()},
        )

    def get_thread_context_baseline(
        self,
        thread: ChatThread,
    ) -> PdfChatContextBaseline | None:
        """Hydrate the optional canonical baseline without repairing stored state."""

        try:
            metadata = thread_metadata_mapping(thread.metadata_json)
        except ThreadWorkspaceStateInvariantError as exc:
            raise ChatContextBaselineInvalidError(
                f"Chat thread {thread.id} has invalid metadata while loading its "
                "context baseline."
            ) from exc
        if "context_baseline" not in metadata:
            return None
        try:
            return PdfChatContextBaseline.from_metadata(metadata["context_baseline"])
        except ChatContextBaselineInvalidError as exc:
            raise ChatContextBaselineInvalidError(
                f"Chat thread {thread.id} has invalid context baseline metadata: {exc}"
            ) from exc

    def get_project_document_ledger(
        self,
        thread: ChatThread,
    ) -> tuple[ProjectDocumentSnapshot, ...] | None:
        """Read the bounded latest-per-document projection from thread metadata."""

        metadata = thread_metadata_mapping(thread.metadata_json)
        if PROJECT_DOCUMENT_SNAPSHOT_LEDGER_METADATA_KEY not in metadata:
            return None
        return document_ledger_from_metadata(
            metadata[PROJECT_DOCUMENT_SNAPSHOT_LEDGER_METADATA_KEY]
        )

    def set_project_document_ledger(
        self,
        thread: ChatThread,
        *,
        snapshots: Sequence[ProjectDocumentSnapshot],
    ) -> None:
        """Stage the bounded document projection in the caller transaction."""

        ledger_metadata = document_ledger_to_metadata(snapshots)
        stored_metadata = thread_metadata_mapping(thread.metadata_json)
        if (
            stored_metadata.get(PROJECT_DOCUMENT_SNAPSHOT_LEDGER_METADATA_KEY)
            != ledger_metadata
        ):
            self._merge_thread_metadata(
                thread,
                values={PROJECT_DOCUMENT_SNAPSHOT_LEDGER_METADATA_KEY: ledger_metadata},
            )

    async def delete_thread(self, thread: ChatThread) -> None:
        await self.session.delete(thread)
        await self.session.flush()

    async def read_canonical_history(
        self,
        thread_id: UUID,
    ) -> CanonicalChatHistory | None:
        """Read internal visible history and its revision for backend consumers."""

        message = aliased(ChatMessage)
        join_condition = and_(
            message.thread_id == ChatThread.id,
            message.role.in_(VISIBLE_CHAT_ROLES),
        )
        rows = (
            await self.session.execute(
                select(ChatThread.canonical_revision, message)
                .select_from(ChatThread)
                .outerjoin(message, join_condition)
                .where(ChatThread.id == thread_id)
                .order_by(message.canonical_index.asc(), message.id.asc())
            )
        ).all()
        if not rows:
            return None
        return CanonicalChatHistory(
            canonical_revision=rows[0].canonical_revision,
            messages=tuple(row[1] for row in rows if row[1] is not None),
        )

    async def read_canonical_history_page(
        self,
        thread_id: UUID,
        *,
        before: str | None,
        limit: int,
    ) -> CanonicalChatHistoryPage | None:
        """Read the newest bounded page before an opaque canonical cursor."""

        canonical_revision = await self.get_canonical_revision(thread_id)
        if canonical_revision is None:
            return None
        statement = _visible_messages_select(thread_id)
        if before is not None:
            cursor = _decode_history_cursor(before)
            if cursor.thread_id != thread_id:
                raise ChatHistoryCursorInvalidError()
            anchor_exists = await self.session.scalar(
                select(ChatMessage.id).where(
                    ChatMessage.thread_id == thread_id,
                    ChatMessage.id == cursor.message_id,
                    ChatMessage.canonical_index == cursor.canonical_index,
                    ChatMessage.role.in_(VISIBLE_CHAT_ROLES),
                )
            )
            if anchor_exists is None:
                if cursor.canonical_revision == canonical_revision:
                    raise ChatHistoryCursorInvalidError()
                raise ChatHistoryRevisionGapError()
            statement = statement.where(
                or_(
                    ChatMessage.canonical_index < cursor.canonical_index,
                    and_(
                        ChatMessage.canonical_index == cursor.canonical_index,
                        ChatMessage.id < cursor.message_id,
                    ),
                )
            )
        newest_first = list(
            (
                await self.session.scalars(
                    statement.order_by(
                        ChatMessage.canonical_index.desc(),
                        ChatMessage.id.desc(),
                    ).limit(limit + 1)
                )
            ).all()
        )
        has_more = len(newest_first) > limit
        selected = newest_first[:limit]
        next_cursor = (
            _encode_history_cursor(
                selected[-1],
                thread_id=thread_id,
                canonical_revision=canonical_revision,
            )
            if has_more and selected
            else None
        )
        selected.reverse()
        confirmed_revision = await self.get_canonical_revision(thread_id)
        if confirmed_revision != canonical_revision:
            return await self.read_canonical_history_page(
                thread_id,
                before=before,
                limit=limit,
            )
        return CanonicalChatHistoryPage(
            canonical_revision=canonical_revision,
            messages=tuple(selected),
            has_more=has_more,
            next_cursor=next_cursor,
        )

    async def read_canonical_history_sync(
        self,
        thread_id: UUID,
        *,
        after_revision: int,
    ) -> CanonicalChatHistorySync | None:
        """Read the earliest canonical replacement unseen by one consumer."""

        canonical_revision = await self.get_canonical_revision(thread_id)
        if canonical_revision is None:
            return None
        if after_revision > canonical_revision:
            raise ChatHistoryRevisionConflictError()

        if after_revision == canonical_revision:
            latest = await self.get_latest_visible_message(thread_id)
            confirmed_revision = await self.get_canonical_revision(thread_id)
            if confirmed_revision != canonical_revision:
                return await self.read_canonical_history_sync(
                    thread_id,
                    after_revision=after_revision,
                )
            return CanonicalChatHistorySync(
                canonical_revision=canonical_revision,
                prefix_last_message_id=None if latest is None else latest.id,
                messages=(),
            )

        revision_span = canonical_revision - after_revision
        if revision_span > CANONICAL_SYNC_MAX_MARKERS:
            raise ChatHistoryRevisionGapError()
        marker_ids = tuple(
            (
                await self.session.scalars(
                    select(ChatHistoryRevision.prefix_last_message_id)
                    .where(ChatHistoryRevision.thread_id == thread_id)
                    .where(ChatHistoryRevision.revision > after_revision)
                    .where(ChatHistoryRevision.revision <= canonical_revision)
                    .order_by(ChatHistoryRevision.revision.asc())
                    .limit(CANONICAL_SYNC_MAX_MARKERS + 1)
                )
            ).all()
        )
        if len(marker_ids) != revision_span:
            raise ChatHistoryRevisionGapError()
        prefix_last_message: ChatMessage | None = None
        if marker_ids and all(message_id is not None for message_id in marker_ids):
            current_candidates = list(
                (
                    await self.session.scalars(
                        _visible_messages_select(thread_id)
                        .where(ChatMessage.id.in_(marker_ids))
                        .order_by(
                            ChatMessage.canonical_index.asc(), ChatMessage.id.asc()
                        )
                    )
                ).all()
            )
            if current_candidates:
                prefix_last_message = current_candidates[0]

        suffix_statement = _visible_messages_select(thread_id)
        if prefix_last_message is not None:
            suffix_statement = suffix_statement.where(
                or_(
                    ChatMessage.canonical_index > prefix_last_message.canonical_index,
                    and_(
                        ChatMessage.canonical_index
                        == prefix_last_message.canonical_index,
                        ChatMessage.id > prefix_last_message.id,
                    ),
                )
            )
        suffix = tuple(
            (
                await self.session.scalars(
                    suffix_statement.order_by(
                        ChatMessage.canonical_index.asc(),
                        ChatMessage.id.asc(),
                    ).limit(CANONICAL_SYNC_MAX_MESSAGES + 1)
                )
            ).all()
        )
        if len(suffix) > CANONICAL_SYNC_MAX_MESSAGES:
            raise ChatHistoryRevisionGapError()
        confirmed_revision = await self.get_canonical_revision(thread_id)
        if confirmed_revision != canonical_revision:
            return await self.read_canonical_history_sync(
                thread_id,
                after_revision=after_revision,
            )
        return CanonicalChatHistorySync(
            canonical_revision=canonical_revision,
            prefix_last_message_id=(
                None if prefix_last_message is None else prefix_last_message.id
            ),
            messages=suffix,
        )

    async def get_canonical_revision(self, thread_id: UUID) -> int | None:
        return await self.session.scalar(
            select(ChatThread.canonical_revision).where(ChatThread.id == thread_id)
        )

    async def get_message(
        self, thread_id: UUID, message_id: UUID
    ) -> ChatMessage | None:
        return await self.session.scalar(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.id == message_id)
        )

    async def get_message_by_role(
        self,
        *,
        thread_id: UUID,
        message_id: UUID,
        role: ChatMessageRole,
    ) -> ChatMessage | None:
        return await self.session.scalar(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.id == message_id)
            .where(ChatMessage.role == role)
        )

    async def get_latest_visible_message(self, thread_id: UUID) -> ChatMessage | None:
        statement = (
            _visible_messages_select(thread_id)
            .order_by(ChatMessage.canonical_index.desc(), ChatMessage.id.desc())
            .limit(1)
        )
        return await self.session.scalar(statement)

    async def get_latest_human_message(self, thread_id: UUID) -> ChatMessage | None:
        return await self.session.scalar(
            _human_messages_select(thread_id)
            .order_by(ChatMessage.canonical_index.desc(), ChatMessage.id.desc())
            .limit(1)
        )

    async def get_human_message_before(
        self,
        *,
        thread_id: UUID,
        message: ChatMessage,
    ) -> ChatMessage | None:
        turn_id = getattr(message, "turn_id", None)
        if turn_id is not None:
            same_turn_human = await self.session.scalar(
                _human_messages_select(thread_id)
                .where(ChatMessage.turn_id == turn_id)
                .where(ChatMessage.id != message.id)
                .limit(1)
            )
            if same_turn_human is not None:
                return same_turn_human
        return await self.session.scalar(
            _human_messages_select(thread_id)
            .where(ChatMessage.canonical_index < message.canonical_index)
            .order_by(ChatMessage.canonical_index.desc(), ChatMessage.id.desc())
            .limit(1)
        )

    async def get_visible_message_before(
        self,
        *,
        thread_id: UUID,
        message: ChatMessage,
    ) -> ChatMessage | None:
        return await self.session.scalar(
            _visible_messages_select(thread_id)
            .where(ChatMessage.canonical_index < message.canonical_index)
            .order_by(ChatMessage.canonical_index.desc(), ChatMessage.id.desc())
            .limit(1)
        )

    async def list_visible_messages_after(
        self,
        *,
        thread_id: UUID,
        message: ChatMessage,
    ) -> list[ChatMessage]:
        result = await self.session.scalars(
            _visible_messages_select(thread_id)
            .where(_visible_after_message_filter(message))
            .order_by(ChatMessage.canonical_index.asc(), ChatMessage.id.asc())
        )
        return list(result.all())

    async def list_messages_by_ids(
        self,
        *,
        thread_id: UUID,
        message_ids: Sequence[UUID],
    ) -> list[ChatMessage]:
        """Return messages in caller-provided order and fail on cross-thread gaps."""

        if not message_ids:
            return []
        result = await self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.id.in_(message_ids))
        )
        messages_by_id = {message.id: message for message in result.all()}
        missing_message_ids = [
            message_id for message_id in message_ids if message_id not in messages_by_id
        ]
        if missing_message_ids:
            raise ChatMessagesMissingError(
                thread_id=thread_id,
                missing_message_ids=missing_message_ids,
            )
        return [messages_by_id[message_id] for message_id in message_ids]

    async def get_human_turn_context_snapshot(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
    ) -> TurnContextSnapshot:
        """Hydrate the one canonical snapshot for an exact human turn."""

        row = (
            await self.session.execute(
                select(ChatMessage.turn_context_json).where(
                    ChatMessage.thread_id == thread_id,
                    ChatMessage.id == human_message_id,
                    ChatMessage.role == ChatMessageRole.human,
                    ChatMessage.turn_id == turn_id,
                )
            )
        ).one_or_none()
        if row is None:
            raise ChatMessagesMissingError(
                thread_id=thread_id,
                missing_message_ids=(human_message_id,),
            )
        return _hydrate_human_turn_context_snapshot(
            human_message_id,
            row.turn_context_json,
        )

    async def get_latest_human_turn_context_reading_position(
        self,
        thread_id: UUID,
    ) -> CurrentPdfContext | None:
        row = (
            await self.session.execute(
                _human_messages_select(thread_id)
                .with_only_columns(
                    ChatMessage.id,
                    ChatMessage.turn_context_json,
                )
                .order_by(ChatMessage.canonical_index.desc(), ChatMessage.id.desc())
                .limit(1)
            )
        ).one_or_none()
        if row is None:
            return None
        return _hydrate_human_turn_context_snapshot(
            row.id, row.turn_context_json
        ).last_announced_reading_position

    async def get_prior_human_turn_context_reading_position(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
    ) -> CurrentPdfContext | None:
        target_canonical_index = await self.session.scalar(
            select(ChatMessage.canonical_index).where(
                ChatMessage.thread_id == thread_id,
                ChatMessage.id == human_message_id,
                ChatMessage.role == ChatMessageRole.human,
            )
        )
        if target_canonical_index is None:
            raise ChatMessagesMissingError(
                thread_id=thread_id,
                missing_message_ids=(human_message_id,),
            )
        row = (
            await self.session.execute(
                _human_messages_select(thread_id)
                .with_only_columns(
                    ChatMessage.id,
                    ChatMessage.turn_context_json,
                )
                .where(ChatMessage.canonical_index < target_canonical_index)
                .order_by(ChatMessage.canonical_index.desc(), ChatMessage.id.desc())
                .limit(1)
            )
        ).one_or_none()
        if row is None:
            return None
        return _hydrate_human_turn_context_snapshot(
            row.id, row.turn_context_json
        ).last_announced_reading_position

    async def create_human_message(
        self,
        *,
        thread_id: UUID,
        message_id: UUID,
        turn_id: UUID,
        content: str,
        turn_context: TurnContextSnapshot,
        metadata_json: HumanChatMessageMetadataV2 | None = None,
    ) -> ChatMessage:
        """Stage a current human write with caller-owned message and turn IDs.

        The repository owns equal creation/update timestamps and serialization of
        the admitted human metadata and replay snapshot. Legacy nullable rows remain
        readable but are not a current write protocol.
        """

        now = datetime.now(UTC)
        message = ChatMessage(
            id=message_id,
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content=content,
            canonical_index=await self._next_canonical_message_index(thread_id),
            metadata_json=(
                None
                if metadata_json is None
                else deepcopy(human_metadata_to_storage(metadata_json))
            ),
            turn_context_json=dict(turn_context.to_metadata()),
            turn_id=turn_id,
            created_at=now,
            updated_at=now,
        )
        self.session.add(message)
        return message

    async def create_assistant_message(
        self,
        *,
        thread_id: UUID,
        message_id: UUID,
        turn_id: UUID,
        content: str,
        metadata_json: AssistantMessageMetadata,
    ) -> ChatMessage:
        """Stage a current assistant write with caller-owned correlation IDs.

        The repository owns equal creation/update timestamps and serialization of
        the already admitted assistant metadata. Assistant writes never own a human
        turn-context snapshot.
        """

        now = datetime.now(UTC)
        message = ChatMessage(
            id=message_id,
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content=content,
            canonical_index=await self._next_canonical_message_index(thread_id),
            metadata_json=deepcopy(assistant_metadata_to_storage(metadata_json)),
            turn_context_json=None,
            turn_id=turn_id,
            created_at=now,
            updated_at=now,
        )
        self.session.add(message)
        return message

    async def _next_canonical_message_index(self, thread_id: UUID) -> int:
        latest_index = await self.session.scalar(
            select(func.max(ChatMessage.canonical_index)).where(
                ChatMessage.thread_id == thread_id
            )
        )
        return 0 if latest_index is None else latest_index + 1

    async def update_human_message_for_edit(
        self,
        message: ChatMessage,
        *,
        content: str,
        selections: Sequence[ChatSelection],
        turn_context: TurnContextSnapshot,
        turn_id: UUID,
    ) -> ChatMessage:
        """Serialize the admitted Edit selection tuple once at its SQL owner."""

        raw_metadata = message.metadata_json
        if raw_metadata is None:
            metadata: dict[str, Any] = {}
        elif isinstance(raw_metadata, dict):
            metadata = dict(raw_metadata)
        else:
            raise ValueError("Stored human message metadata must be an object or null.")
        metadata.pop("selections", None)
        metadata.pop("message_schema_version", None)
        if selections:
            metadata["selections"] = chat_selections_to_storage_v1(selections)
            metadata["message_schema_version"] = (
                CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION
            )
        message.content = content
        message.metadata_json = metadata or None
        message.turn_context_json = dict(turn_context.to_metadata())
        message.turn_id = turn_id
        return message

    async def delete_messages(self, messages: Sequence[ChatMessage]) -> None:
        for message in messages:
            await self.session.delete(message)

    async def advance_canonical_revision(
        self,
        thread_id: UUID,
        *,
        prefix_last_message_id: UUID | None,
    ) -> None:
        """Advance visible transcript authority inside the caller transaction."""

        revision = await self.session.scalar(
            update(ChatThread)
            .where(ChatThread.id == thread_id)
            .values(canonical_revision=ChatThread.canonical_revision + 1)
            .returning(ChatThread.canonical_revision)
        )
        if revision is None:
            raise ThreadNotFoundError()
        self.session.add(
            ChatHistoryRevision(
                thread_id=thread_id,
                revision=revision,
                prefix_last_message_id=prefix_last_message_id,
            )
        )
        await self.session.flush()

    def stage_turn_context_replacement_document_ledger(
        self,
        *,
        thread: ChatThread,
        turn_context: TurnContextSnapshot,
    ) -> None:
        """Stage bounded document state from the replacement human snapshot."""

        ledger = self.get_project_document_ledger(thread)
        if ledger is not None:
            snapshots_by_id = {snapshot.id: snapshot for snapshot in ledger}
            ordered_ids = [snapshot.id for snapshot in ledger]
            for event in (
                *turn_context.project_documents_added,
                *turn_context.project_documents_changed,
            ):
                document_id = event.snapshot.id
                if document_id not in snapshots_by_id:
                    ordered_ids.append(document_id)
                snapshots_by_id[document_id] = event.snapshot
            self.set_project_document_ledger(
                thread,
                snapshots=tuple(
                    snapshots_by_id[document_id] for document_id in ordered_ids
                ),
            )

    async def touch_thread(self, thread_id: UUID) -> None:
        """Advance aggregate recency once after staging one logical mutation."""

        await self.session.execute(
            update(ChatThread)
            .where(ChatThread.id == thread_id)
            .values(updated_at=func.now())
        )


def _visible_messages_select(thread_id: UUID):
    return select(ChatMessage).where(
        _sql_bool(ChatMessage.thread_id == thread_id),
        _sql_bool(ChatMessage.role.in_(VISIBLE_CHAT_ROLES)),
    )


def _hydrate_human_turn_context_snapshot(
    human_message_id: UUID,
    raw: object,
) -> TurnContextSnapshot:
    if raw is None:
        raise TurnContextSnapshotDecodeError(
            f"Human message {human_message_id} has no turn context snapshot."
        )
    try:
        return TurnContextSnapshot.from_metadata(raw)
    except TurnContextSnapshotDecodeError as exc:
        raise TurnContextSnapshotDecodeError(
            f"Human message {human_message_id} has an invalid turn context snapshot: "
            f"{exc}"
        ) from exc


def _fork_title(base_title: str, fork_index: int) -> str:
    suffix = f" ({fork_index})"
    return f"{base_title[: 255 - len(suffix)].rstrip()}{suffix}"


def _forked_message(
    message: ChatMessage,
    *,
    forked_thread_id: UUID,
    message_id_map: Mapping[UUID, UUID],
) -> ChatMessage:
    """Clone one message after every fork-owned identity has been allocated."""

    source_message_id = message.id
    return ChatMessage(
        id=message_id_map[source_message_id],
        thread_id=forked_thread_id,
        role=message.role,
        content=message.content,
        canonical_index=message.canonical_index,
        metadata_json=_forked_message_metadata(
            message,
            message_id_map=message_id_map,
        ),
        turn_context_json=deepcopy(message.turn_context_json),
        turn_id=message.turn_id,
        created_at=message.created_at,
        updated_at=message.updated_at,
    )


def _forked_message_metadata(
    message: ChatMessage,
    *,
    message_id_map: Mapping[UUID, UUID],
) -> dict[str, Any] | None:
    """Copy metadata while rebinding canonical assistant ownership."""

    if message.role == ChatMessageRole.human:
        return deepcopy(message.metadata_json)
    if message.role != ChatMessageRole.ai:
        raise CanonicalCheckpointError(
            f"Cannot fork message {message.id} with unsupported role {message.role!r}."
        )
    try:
        assistant_metadata = canonical_assistant_metadata(
            message,
            thread_id=message.thread_id,
        )
    except CanonicalCheckpointError as exc:
        raise CanonicalCheckpointError(
            f"Cannot fork canonical assistant {message.id}: {exc}"
        ) from exc
    source_ref = assistant_metadata.canonical_checkpoint
    if source_ref is None:
        raise CanonicalCheckpointError(
            f"Cannot fork canonical assistant {message.id}: checkpoint reference is missing."
        )
    target_producer_id = message_id_map.get(source_ref.producer_assistant_run_id)
    if target_producer_id is None:
        raise CanonicalCheckpointError(
            f"Cannot fork canonical assistant {message.id}: checkpoint producer "
            f"{source_ref.producer_assistant_run_id} is not in the copied prefix."
        )
    rebound = assistant_metadata.model_copy(
        update={
            "canonical_checkpoint": CanonicalCheckpointRef(
                checkpoint_id=source_ref.checkpoint_id,
                turn_id=source_ref.turn_id,
                producer_assistant_run_id=target_producer_id,
            )
        }
    )
    return assistant_metadata_to_storage(rebound)


def _project_document_snapshots_for_fork_prefix(
    *,
    baseline: PdfChatContextBaseline,
    human_messages: Sequence[ChatMessage],
) -> tuple[ProjectDocumentSnapshot, ...]:
    """Rebuild the fork ledger from human-owned snapshot facts."""

    snapshots_by_id = {
        snapshot.id: snapshot for snapshot in baseline.project_document_snapshots
    }
    ordered_ids = list(snapshots_by_id)
    for message in human_messages:
        snapshot = _hydrate_human_turn_context_snapshot(
            message.id,
            message.turn_context_json,
        )
        for project_document_event in (
            *snapshot.project_documents_added,
            *snapshot.project_documents_changed,
        ):
            document = project_document_event.snapshot
            if document.id not in snapshots_by_id:
                ordered_ids.append(document.id)
            snapshots_by_id[document.id] = document
    return tuple(snapshots_by_id[document_id] for document_id in ordered_ids)


def _human_messages_select(thread_id: UUID):
    return (
        select(ChatMessage)
        .where(ChatMessage.thread_id == thread_id)
        .where(ChatMessage.role == ChatMessageRole.human)
    )


def _encode_history_cursor(
    message: ChatMessage,
    *,
    thread_id: UUID,
    canonical_revision: int,
) -> str:
    payload = json.dumps(
        {
            "canonical_index": message.canonical_index,
            "canonical_revision": canonical_revision,
            "message_id": str(message.id),
            "thread_id": str(thread_id),
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _decode_history_cursor(value: str) -> _ChatHistoryCursor:
    if not value or len(value) > 512:
        raise ChatHistoryCursorInvalidError()
    try:
        padding = "=" * (-len(value) % 4)
        decoded = urlsafe_b64decode(value + padding)
        payload = json.loads(decoded)
        if not isinstance(payload, dict) or set(payload) != {
            "canonical_index",
            "canonical_revision",
            "message_id",
            "thread_id",
        }:
            raise ValueError
        thread_id = UUID(payload["thread_id"])
        canonical_revision = payload["canonical_revision"]
        if type(canonical_revision) is not int or canonical_revision < 0:
            raise ValueError
        canonical_index = payload["canonical_index"]
        if type(canonical_index) is not int or canonical_index < 0:
            raise ValueError
        message_id = UUID(payload["message_id"])
    except (
        Base64DecodeError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
    ) as exc:
        raise ChatHistoryCursorInvalidError() from exc
    return _ChatHistoryCursor(
        thread_id=thread_id,
        canonical_revision=canonical_revision,
        canonical_index=canonical_index,
        message_id=message_id,
    )


def _visible_after_message_filter(message: ChatMessage) -> ColumnElement[bool]:
    turn_id = getattr(message, "turn_id", None)
    if turn_id is None:
        return _sql_bool(ChatMessage.canonical_index > message.canonical_index)
    # Edits and reruns operate on turn groups, so same-turn peers remain part of
    # the visible tail even when their timestamps are not strictly later.
    return _sql_bool(
        or_(
            ChatMessage.canonical_index > message.canonical_index,
            (ChatMessage.turn_id == turn_id) & (ChatMessage.id != message.id),
        )
    )


def _normalize_thread_title(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Chat thread title must be a string.")
    title = " ".join(text.strip().split())
    if not title:
        raise ValueError("Chat thread title must not be blank.")
    if len(title) > 255:
        raise ValueError("Chat thread title must be 255 characters or fewer.")
    return title


def _thread_creation_payload_fingerprint(
    *,
    title: str,
    workspace_state: ThreadWorkspaceState,
) -> str:
    """Hash the canonical semantic create payload, never its transport spelling."""

    encoded = json.dumps(
        {
            "title": title,
            "workspace_state": workspace_state_to_metadata(workspace_state),
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _sql_bool(expression: object) -> ColumnElement[bool]:
    return cast(ColumnElement[bool], expression)
