"""Database boundary for chat threads, messages, and generated context rows.

The repository owns persisted chat JSON validation and the distinction between
visible conversation messages and hidden generated context sidecars. Existing
thread metadata is freshly reloaded before each merge. The supported API process
serializes those reload/merge/commit transactions through its one local chat
mutation authority; this repository does not claim a cross-process fence.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
import json
from types import MappingProxyType
from typing import Any, TypeVar, cast
from uuid import UUID
from uuid import uuid4

from sqlalchemy import delete, func, or_, select, true, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload, undefer
from sqlalchemy.sql.elements import ColumnElement

from app.chat.models import (
    ChatMessage,
    ChatThread,
    ChatThreadCreationRequest,
)
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatThreadCreationReplayUnavailableError,
    ChatThreadIdempotencyConflictError,
    ChatTurnConflictError,
    ThreadNotFoundError,
)
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.types import (
    ChatContextBaselineInvalidError,
    PdfChatContextBaseline,
)
from app.chat.context.events.registry import context_event_order, is_context_event
from app.chat.context.generated_types import (
    FrozenGeneratedContextMessage,
    PersistableGeneratedContextMessageDraft,
)
from app.chat.context.generated_metadata import GeneratedContextMetadata
from app.chat.context.message_metadata_types import (
    CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION,
    ChatMessageMetadata,
)
from app.chat.context.selection_types import (
    ChatSelectionSnapshot,
    chat_selection_snapshots_to_metadata,
)
from app.chat.context.turn_context_snapshot import TurnContextSnapshotV1
from app.chat.context.turn_context_snapshot import (
    TurnContextSnapshotDecodeError,
    frozen_model_context_from_metadata,
    project_documents_from_turn_context_metadata,
    reading_position_from_metadata,
    selections_from_turn_context_metadata,
)
from app.chat.context.generated_records import (
    GeneratedContextInvariantError,
    required_generated_context_record_from_message,
)
from app.chat.context.generated_snapshots import (
    ProjectDocumentsContextSnapshot,
    ReadingPositionContextSnapshot,
    hydrate_generated_context_snapshot,
)
from app.chat.context.project_documents import (
    PROJECT_DOCUMENT_SNAPSHOT_LEDGER_METADATA_KEY,
    ProjectDocumentContextRecord,
    project_document_snapshot_ledger_from_metadata,
    project_document_snapshot_ledger_to_metadata,
    update_project_document_snapshot_ledger,
)
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.persisted_generated import (
    sort_persisted_chat_messages_with_generated_context,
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
FORK_BASE_TITLE_METADATA_KEY = "chat_fork_base_title"
FORK_INDEX_METADATA_KEY = "chat_fork_index"
FORK_NAMING_BASE_TITLE_METADATA_KEY = "chat_fork_naming_base_title"
FORK_SOURCE_MESSAGE_ID_METADATA_KEY = "chat_fork_source_message_id"
FORK_SOURCE_THREAD_ID_METADATA_KEY = "chat_fork_source_thread_id"
# Chat ordering is intentionally timestamp-based for this local single-user app.
# Random UUIDs are not causal tie-breakers; a per-thread message_index would be
# the stricter model if multi-writer ordering matters.


type ChatMetadataJson = ChatMessageMetadata | GeneratedContextMetadata
_TurnContextProjection = TypeVar("_TurnContextProjection")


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
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class ChatThreadForkClone:
    """Uncommitted relational fork state plus its complete identity mapping."""

    thread: ChatThread
    message_id_map: Mapping[UUID, UUID]


_CHAT_METADATA_KEYS = frozenset(
    (
        "message_schema_version",
        "selections",
        "ui_parts",
        "empty_response",
        "citation_context",
        "current_pdf",
        "project_document_events",
        "document_id",
        "document_title",
        "mentioned_statements",
        "canonical_checkpoint",
    )
)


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
        return await self._project_thread_workspace_read(thread, request.project_id)

    async def _project_thread_workspace_read(
        self,
        thread: ChatThread,
        project_id: UUID,
    ) -> ChatThreadWorkspaceRead:
        if thread.project_id != project_id:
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
                    .order_by(ChatMessage.created_at.asc())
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
        source_metadata = thread_metadata_mapping(source_thread.metadata_json)
        if "context_baseline" not in source_metadata:
            raise ChatContextBaselineInvalidError(
                "Persisted chat context baseline metadata is missing for fork."
            )
        baseline = PdfChatContextBaseline.from_metadata(
            source_metadata["context_baseline"]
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
                project_document_snapshot_ledger_to_metadata(fork_document_snapshots)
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
                ChatThread.created_at,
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

    def get_thread_project_document_snapshot_ledger(
        self,
        thread: ChatThread,
    ) -> tuple[ProjectDocumentSnapshot, ...] | None:
        """Read the bounded latest-per-document projection from thread metadata."""

        metadata = thread_metadata_mapping(thread.metadata_json)
        if PROJECT_DOCUMENT_SNAPSHOT_LEDGER_METADATA_KEY not in metadata:
            return None
        return project_document_snapshot_ledger_from_metadata(
            metadata[PROJECT_DOCUMENT_SNAPSHOT_LEDGER_METADATA_KEY]
        )

    def set_thread_project_document_snapshot_ledger(
        self,
        thread: ChatThread,
        *,
        snapshots: Sequence[ProjectDocumentSnapshot],
    ) -> None:
        """Stage the bounded document projection in the caller transaction."""

        ledger_metadata = project_document_snapshot_ledger_to_metadata(snapshots)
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

    async def list_messages(
        self,
        thread_id: UUID,
        *,
        include_turn_context: bool = False,
    ) -> list[ChatMessage]:
        """Return persisted messages in display order, including generated context."""

        statement = select(ChatMessage).where(ChatMessage.thread_id == thread_id)
        if include_turn_context:
            statement = statement.options(undefer(ChatMessage.turn_context_json))
        result = await self.session.scalars(
            statement.order_by(ChatMessage.created_at.asc())
        )
        return sort_persisted_chat_messages_with_generated_context(list(result.all()))

    async def list_visible_messages(
        self,
        thread_id: UUID,
        *,
        from_message_id: UUID | None = None,
    ) -> list[ChatMessage]:
        """Return public conversation rows without hydrating generated context."""

        statement = _visible_messages_select(thread_id)
        if from_message_id is not None:
            tail_anchor = (
                select(
                    ChatMessage.id.label("message_id"),
                    ChatMessage.created_at.label("created_at"),
                    ChatMessage.turn_id.label("turn_id"),
                )
                .where(ChatMessage.thread_id == thread_id)
                .where(ChatMessage.id == from_message_id)
                .where(ChatMessage.role.in_(VISIBLE_CHAT_ROLES))
                .cte("visible_tail_anchor")
            )
            statement = statement.join(tail_anchor, true()).where(
                or_(
                    ChatMessage.id == tail_anchor.c.message_id,
                    ChatMessage.created_at > tail_anchor.c.created_at,
                    (tail_anchor.c.turn_id.is_not(None))
                    & (ChatMessage.turn_id == tail_anchor.c.turn_id)
                    & (ChatMessage.id != tail_anchor.c.message_id),
                )
            )
        result = await self.session.scalars(
            statement.order_by(ChatMessage.created_at.asc())
        )
        return list(result.all())

    async def get_message(
        self, thread_id: UUID, message_id: UUID
    ) -> ChatMessage | None:
        return await self.session.scalar(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.id == message_id)
        )

    async def get_canonical_human_admission(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
    ) -> ChatMessage | None:
        """Classify one caller human UUID without comparing mutable payload fields."""

        message = await self.session.get(ChatMessage, human_message_id)
        if message is None:
            return None
        if message.thread_id != thread_id:
            raise ThreadNotFoundError()
        if message.role != ChatMessageRole.human:
            raise ChatTurnConflictError(
                "The submitted message ID already belongs to a non-human message."
            )
        return message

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
            .order_by(ChatMessage.created_at.desc())
            .limit(1)
        )
        return await self.session.scalar(statement)

    async def get_latest_human_message(self, thread_id: UUID) -> ChatMessage | None:
        return await self.session.scalar(
            _human_messages_select(thread_id)
            .order_by(ChatMessage.created_at.desc())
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
            .where(ChatMessage.created_at < message.created_at)
            .order_by(ChatMessage.created_at.desc())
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
            .where(ChatMessage.created_at < message.created_at)
            .order_by(ChatMessage.created_at.desc())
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
            .order_by(ChatMessage.created_at.asc())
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

    async def get_human_turn_context_selections(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
    ) -> tuple[ChatSelectionSnapshot, ...]:
        raw = await self._require_human_turn_context_json(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
        )
        return _project_turn_context_field(
            human_message_id,
            "selections",
            lambda: selections_from_turn_context_metadata(raw),
        )

    async def get_human_turn_context_project_documents(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
    ) -> tuple[
        tuple[ProjectDocumentContextEvent, ...],
        tuple[ProjectDocumentContextEvent, ...],
    ]:
        raw = await self._require_human_turn_context_json(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
        )
        added = _project_turn_context_field(
            human_message_id,
            "project_documents_added",
            lambda: project_documents_from_turn_context_metadata(raw, changed=False),
        )
        changed = _project_turn_context_field(
            human_message_id,
            "project_documents_changed",
            lambda: project_documents_from_turn_context_metadata(raw, changed=True),
        )
        return added, changed

    async def get_human_turn_context_for_regeneration(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
    ) -> tuple[str, CurrentPdfContext | None]:
        raw = await self._require_human_turn_context_json(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
        )
        frozen = _project_turn_context_field(
            human_message_id,
            "frozen_model_context",
            lambda: frozen_model_context_from_metadata(raw),
        )
        reading = _project_turn_context_field(
            human_message_id,
            "last_announced_reading_position",
            lambda: reading_position_from_metadata(
                raw, "last_announced_reading_position"
            ),
        )
        return frozen, reading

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
                .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
                .limit(1)
            )
        ).one_or_none()
        if row is None:
            return None
        return _project_turn_context_field(
            row.id,
            "last_announced_reading_position",
            lambda: reading_position_from_metadata(
                row.turn_context_json,
                "last_announced_reading_position",
            ),
        )

    async def get_prior_human_turn_context_reading_position(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
    ) -> CurrentPdfContext | None:
        target_created_at = await self.session.scalar(
            select(ChatMessage.created_at).where(
                ChatMessage.thread_id == thread_id,
                ChatMessage.id == human_message_id,
                ChatMessage.role == ChatMessageRole.human,
            )
        )
        if target_created_at is None:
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
                .where(
                    or_(
                        ChatMessage.created_at < target_created_at,
                        (ChatMessage.created_at == target_created_at)
                        & (ChatMessage.id < human_message_id),
                    )
                )
                .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
                .limit(1)
            )
        ).one_or_none()
        if row is None:
            return None
        return _project_turn_context_field(
            row.id,
            "last_announced_reading_position",
            lambda: reading_position_from_metadata(
                row.turn_context_json,
                "last_announced_reading_position",
            ),
        )

    async def _require_human_turn_context_json(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
    ) -> object:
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
        if row.turn_context_json is None:
            raise TurnContextSnapshotDecodeError(
                f"Human message {human_message_id} has no turn context snapshot."
            )
        return row.turn_context_json

    async def list_project_document_context_for_human_turn(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
    ) -> tuple[ProjectDocumentContextRecord, ...]:
        """Project only the project-document rows consumed by Edit replay."""

        result = await self.session.execute(
            select(
                ChatMessage.id,
                ChatMessage.context_event,
                ChatMessage.context_human_message_id,
                ChatMessage.metadata_json,
            )
            .where(*_generated_context_message_filters(thread_id))
            .where(ChatMessage.context_human_message_id == human_message_id)
            .where(ChatMessage.turn_id == turn_id)
            .where(
                ChatMessage.context_event.in_(
                    ("project_document_added", "project_document_changed")
                )
            )
        )
        records: list[ProjectDocumentContextRecord] = []
        for row in result.all():
            event = row.context_event
            owner_id = row.context_human_message_id
            if event not in {"project_document_added", "project_document_changed"}:
                raise GeneratedContextInvariantError(
                    f"Project-document context query returned event {event!r}."
                )
            if owner_id is None:
                raise GeneratedContextInvariantError(
                    "Project-document context query returned a row without an owner."
                )
            snapshot = hydrate_generated_context_snapshot(event, row.metadata_json)
            if not isinstance(snapshot, ProjectDocumentsContextSnapshot):
                raise GeneratedContextInvariantError(
                    "Project-document context query hydrated a different variant."
                )
            records.append(
                ProjectDocumentContextRecord(
                    message_id=row.id,
                    human_message_id=owner_id,
                    snapshot=snapshot,
                )
            )
        return tuple(
            sorted(
                records,
                key=lambda record: (
                    context_event_order(record.event),
                    str(record.message_id),
                ),
            )
        )

    async def list_frozen_generated_context_for_human_turn(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
    ) -> tuple[FrozenGeneratedContextMessage, ...]:
        """Project only ordered frozen content required by Regenerate."""

        result = await self.session.execute(
            select(ChatMessage.id, ChatMessage.context_event, ChatMessage.content)
            .where(*_generated_context_message_filters(thread_id))
            .where(ChatMessage.context_human_message_id == human_message_id)
            .where(ChatMessage.turn_id == turn_id)
        )
        messages: list[FrozenGeneratedContextMessage] = []
        for row in result.all():
            if not is_context_event(row.context_event):
                raise GeneratedContextInvariantError(
                    "Frozen generated context has an unknown event "
                    f"{row.context_event!r}."
                )
            messages.append(
                FrozenGeneratedContextMessage(
                    message_id=row.id,
                    event=row.context_event,
                    content=row.content,
                )
            )
        return tuple(
            sorted(
                messages,
                key=lambda message: (
                    context_event_order(message.event),
                    str(message.message_id),
                ),
            )
        )

    async def get_latest_reading_position_context_through_human(
        self,
        *,
        thread_id: UUID,
        human_message: ChatMessage,
    ) -> CurrentPdfContext | None:
        """Resolve persisted reading position no later than the target human."""

        human_ids = select(ChatMessage.id).where(
            ChatMessage.thread_id == thread_id,
            ChatMessage.role == ChatMessageRole.human,
            ChatMessage.created_at <= human_message.created_at,
        )
        result = await self.session.scalars(
            _generated_context_messages_select(thread_id)
            .where(ChatMessage.context_event == "reading_position")
            .where(ChatMessage.context_human_message_id.in_(human_ids))
            .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
            .limit(1)
        )
        message = result.first()
        if message is None:
            return None
        record = required_generated_context_record_from_message(message)
        if not isinstance(record.snapshot, ReadingPositionContextSnapshot):
            raise GeneratedContextInvariantError(
                "Reading-position SQL query hydrated a different event snapshot."
            )
        return record.snapshot.current_pdf

    async def get_latest_reading_position_context_before_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
    ) -> CurrentPdfContext | None:
        """Return the sparse reading carry strictly before one human turn."""

        target_created_at = await self.session.scalar(
            select(ChatMessage.created_at).where(
                ChatMessage.thread_id == thread_id,
                ChatMessage.id == human_message_id,
                ChatMessage.role == ChatMessageRole.human,
            )
        )
        if target_created_at is None:
            raise ChatMessagesMissingError(
                thread_id=thread_id,
                missing_message_ids=(human_message_id,),
            )
        preceding_human_ids = select(ChatMessage.id).where(
            ChatMessage.thread_id == thread_id,
            ChatMessage.role == ChatMessageRole.human,
            or_(
                ChatMessage.created_at < target_created_at,
                (ChatMessage.created_at == target_created_at)
                & (ChatMessage.id < human_message_id),
            ),
        )
        result = await self.session.scalars(
            _generated_context_messages_select(thread_id)
            .where(ChatMessage.context_event == "reading_position")
            .where(ChatMessage.context_human_message_id.in_(preceding_human_ids))
            .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
            .limit(1)
        )
        message = result.first()
        if message is None:
            return None
        record = required_generated_context_record_from_message(message)
        if not isinstance(record.snapshot, ReadingPositionContextSnapshot):
            raise GeneratedContextInvariantError(
                "Reading-position SQL query hydrated a different event snapshot."
            )
        return record.snapshot.current_pdf

    async def get_latest_reading_position_context(
        self,
        thread_id: UUID,
    ) -> CurrentPdfContext | None:
        result = await self.session.scalars(
            _generated_context_messages_select(thread_id)
            .where(ChatMessage.context_event == "reading_position")
            .order_by(ChatMessage.created_at.desc(), ChatMessage.id.desc())
            .limit(1)
        )
        message = result.first()
        if message is None:
            return None
        record = required_generated_context_record_from_message(message)
        if not isinstance(record.snapshot, ReadingPositionContextSnapshot):
            raise GeneratedContextInvariantError(
                "Reading-position SQL query hydrated a different event snapshot."
            )
        return record.snapshot.current_pdf

    async def create_message(
        self,
        *,
        thread_id: UUID,
        role: ChatMessageRole,
        content: str,
        message_id: UUID | None = None,
        metadata_json: ChatMetadataJson | None = None,
        turn_context: TurnContextSnapshotV1 | None = None,
        turn_id: UUID | None = None,
    ) -> ChatMessage:
        if turn_context is not None and role != ChatMessageRole.human:
            raise ValueError("Turn context snapshots belong only to human messages.")
        now = datetime.now(UTC)
        message = _new_chat_message(
            message_id=message_id or uuid4(),
            thread_id=thread_id,
            role=role,
            content=content,
            metadata_json=metadata_json,
            turn_context_json=(
                None if turn_context is None else dict(turn_context.to_metadata())
            ),
            turn_id=turn_id,
            created_at=now,
            updated_at=now,
        )
        self.session.add(message)
        return message

    async def update_message(
        self,
        message: ChatMessage,
        *,
        content: str,
        metadata_json: ChatMetadataJson | None,
        turn_id: UUID | None = None,
    ) -> ChatMessage:
        message.content = content
        message.metadata_json = _metadata_json_to_dict(metadata_json)
        message.is_generated_context = False
        message.context_event = None
        message.context_human_message_id = None
        if turn_id is not None:
            message.turn_id = turn_id
        return message

    async def update_human_message_for_edit(
        self,
        message: ChatMessage,
        *,
        content: str,
        selections: Sequence[ChatSelectionSnapshot],
        turn_context: TurnContextSnapshotV1,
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
            metadata["selections"] = chat_selection_snapshots_to_metadata(selections)
            metadata["message_schema_version"] = (
                CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION
            )
        message.content = content
        message.metadata_json = metadata or None
        message.turn_context_json = dict(turn_context.to_metadata())
        message.turn_id = turn_id
        message.is_generated_context = False
        message.context_event = None
        message.context_human_message_id = None
        return message

    async def assign_message_turn_id(
        self,
        message: ChatMessage,
        *,
        turn_id: UUID,
    ) -> ChatMessage:
        message.turn_id = turn_id
        return message

    async def delete_messages(self, messages: Sequence[ChatMessage]) -> None:
        for message in messages:
            await self.session.delete(message)

    async def create_context_messages_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
        generated_context_drafts: Sequence[PersistableGeneratedContextMessageDraft],
    ) -> None:
        """Insert derived context sidecars for a newly created human prompt."""

        self._add_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            generated_context_drafts=generated_context_drafts,
        )

    async def replace_context_messages_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
        generated_context_drafts: Sequence[PersistableGeneratedContextMessageDraft],
    ) -> None:
        """Replace derived context sidecars for one human prompt atomically in-session."""

        # The fresh metadata reload uses populate_existing, so caller-staged parent
        # rows and thread metadata must reach SQL before that dependent read.
        await self.session.flush()
        thread = await self.reload_thread_for_metadata_mutation(thread_id)
        await self.delete_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_message_id,
        )
        self.stage_context_replacement_document_ledger(
            thread=thread,
            generated_context_drafts=generated_context_drafts,
        )
        self.stage_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            generated_context_drafts=generated_context_drafts,
        )

    async def delete_context_messages_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
    ) -> None:
        """Execute the bounded old-context delete before replacement inserts."""

        await self.session.execute(
            _generated_context_messages_delete(thread_id)
            .where(ChatMessage.context_human_message_id == human_message_id)
            .execution_options(synchronize_session=False)
        )

    def stage_context_replacement_document_ledger(
        self,
        *,
        thread: ChatThread,
        generated_context_drafts: Sequence[PersistableGeneratedContextMessageDraft],
    ) -> None:
        """Stage bounded document state derived from replacement context rows."""

        ledger = self.get_thread_project_document_snapshot_ledger(thread)
        if ledger is not None:
            self.set_thread_project_document_snapshot_ledger(
                thread,
                snapshots=update_project_document_snapshot_ledger(
                    ledger,
                    generated_context_drafts,
                ),
            )

    def stage_context_messages_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
        generated_context_drafts: Sequence[PersistableGeneratedContextMessageDraft],
    ) -> None:
        """Stage replacement sidecars after the old-context delete has executed."""

        self._add_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            generated_context_drafts=generated_context_drafts,
        )

    def _add_context_messages_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
        generated_context_drafts: Sequence[PersistableGeneratedContextMessageDraft],
    ) -> None:
        for draft in generated_context_drafts:
            self.session.add(
                _new_generated_context_message(
                    thread_id=thread_id,
                    human_message_id=human_message_id,
                    content=draft.content,
                    event=draft.event,
                    metadata_json=draft.metadata_json,
                    turn_id=turn_id,
                )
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


def _project_turn_context_field(
    human_message_id: UUID,
    field: str,
    projection: Callable[[], _TurnContextProjection],
) -> _TurnContextProjection:
    try:
        return projection()
    except TurnContextSnapshotDecodeError as exc:
        raise TurnContextSnapshotDecodeError(
            f"Human message {human_message_id} has invalid turn context field "
            f"{field!r}: {exc}"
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
    context_human_message_id = message.context_human_message_id
    return ChatMessage(
        id=message_id_map[source_message_id],
        thread_id=forked_thread_id,
        role=message.role,
        content=message.content,
        metadata_json=_forked_message_metadata(
            message,
            message_id_map=message_id_map,
        ),
        turn_context_json=deepcopy(message.turn_context_json),
        turn_id=message.turn_id,
        is_generated_context=message.is_generated_context,
        context_event=message.context_event,
        context_human_message_id=(
            message_id_map[context_human_message_id]
            if context_human_message_id is not None
            else None
        ),
        created_at=message.created_at,
        updated_at=message.updated_at,
    )


def _forked_message_metadata(
    message: ChatMessage,
    *,
    message_id_map: Mapping[UUID, UUID],
) -> dict[str, Any] | None:
    """Copy metadata while rebinding canonical assistant ownership."""

    metadata = deepcopy(message.metadata_json)
    if message.role != ChatMessageRole.ai or not isinstance(metadata, dict):
        return metadata
    canonical_ref = metadata.get("canonical_checkpoint")
    if not isinstance(canonical_ref, dict):
        return metadata
    producer_value = canonical_ref.get("producer_assistant_run_id")
    if not isinstance(producer_value, str):
        return metadata
    try:
        source_producer_id = UUID(producer_value)
    except ValueError:
        return metadata
    target_producer_id = message_id_map.get(source_producer_id)
    if target_producer_id is not None:
        canonical_ref["producer_assistant_run_id"] = str(target_producer_id)
    return metadata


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
        added = _project_turn_context_field(
            message.id,
            "project_documents_added",
            lambda: project_documents_from_turn_context_metadata(
                message.turn_context_json, changed=False
            ),
        )
        changed = _project_turn_context_field(
            message.id,
            "project_documents_changed",
            lambda: project_documents_from_turn_context_metadata(
                message.turn_context_json, changed=True
            ),
        )
        for project_document_event in (*added, *changed):
            document = project_document_event.snapshot
            if document.id not in snapshots_by_id:
                ordered_ids.append(document.id)
            snapshots_by_id[document.id] = document
    return tuple(snapshots_by_id[document_id] for document_id in ordered_ids)


def _generated_context_message_filters(
    thread_id: UUID,
) -> tuple[ColumnElement[bool], ColumnElement[bool], ColumnElement[bool]]:
    return (
        _sql_bool(ChatMessage.thread_id == thread_id),
        _sql_bool(ChatMessage.role == ChatMessageRole.context),
        _sql_bool(ChatMessage.is_generated_context.is_(True)),
    )


def _generated_context_messages_select(thread_id: UUID):
    return select(ChatMessage).where(*_generated_context_message_filters(thread_id))


def _generated_context_messages_delete(thread_id: UUID):
    return delete(ChatMessage).where(*_generated_context_message_filters(thread_id))


def _human_messages_select(thread_id: UUID):
    return (
        select(ChatMessage)
        .where(ChatMessage.thread_id == thread_id)
        .where(ChatMessage.role == ChatMessageRole.human)
    )


def _visible_after_message_filter(message: ChatMessage) -> ColumnElement[bool]:
    turn_id = getattr(message, "turn_id", None)
    if turn_id is None:
        return _sql_bool(ChatMessage.created_at > message.created_at)
    # Edits and reruns operate on turn groups, so same-turn peers remain part of
    # the visible tail even when their timestamps are not strictly later.
    return _sql_bool(
        or_(
            ChatMessage.created_at > message.created_at,
            (ChatMessage.turn_id == turn_id) & (ChatMessage.id != message.id),
        )
    )


def _new_chat_message(
    *,
    thread_id: UUID,
    role: ChatMessageRole,
    content: str,
    message_id: UUID | None = None,
    metadata_json: ChatMetadataJson | None = None,
    turn_context_json: dict[str, Any] | None = None,
    turn_id: UUID | None = None,
    created_at: datetime | None = None,
    updated_at: datetime | None = None,
) -> ChatMessage:
    created_at = created_at or datetime.now(UTC)
    updated_at = updated_at or created_at
    values: dict[str, object] = {
        "thread_id": thread_id,
        "role": role,
        "content": content,
        "metadata_json": _metadata_json_to_dict(metadata_json),
        "turn_context_json": deepcopy(turn_context_json),
        "turn_id": turn_id,
        "created_at": created_at,
        "updated_at": updated_at,
        "is_generated_context": False,
        "context_event": None,
        "context_human_message_id": None,
    }
    if message_id is not None:
        values["id"] = message_id
    return ChatMessage(**values)


def _new_generated_context_message(
    *,
    thread_id: UUID,
    human_message_id: UUID,
    content: str,
    event: str,
    metadata_json: ChatMetadataJson | None = None,
    turn_id: UUID | None = None,
) -> ChatMessage:
    """Create a hidden context row linked to the human prompt that caused it."""

    message = _new_chat_message(
        thread_id=thread_id,
        role=ChatMessageRole.context,
        content=content,
        metadata_json=metadata_json,
        turn_id=turn_id,
    )
    message.is_generated_context = True
    message.context_event = event
    message.context_human_message_id = human_message_id
    return message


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


def _metadata_json_to_dict(
    metadata_json: ChatMetadataJson | None,
) -> dict[str, Any] | None:
    """Check allowed metadata keys and detach canonical values for ORM ownership.

    Nested semantic contracts are established by their application writers and
    trusted after SQL hydration; this boundary does not recursively revalidate
    them.
    """

    if metadata_json is None:
        return None
    unknown_keys = frozenset(metadata_json) - _CHAT_METADATA_KEYS
    if unknown_keys:
        formatted_keys = ", ".join(sorted(unknown_keys))
        raise ValueError(f"Unknown chat message metadata keys: {formatted_keys}.")
    return deepcopy({key: value for key, value in metadata_json.items()})


def _sql_bool(expression: object) -> ColumnElement[bool]:
    return cast(ColumnElement[bool], expression)
