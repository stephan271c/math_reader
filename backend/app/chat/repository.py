"""Database boundary for chat threads, messages, and generated context rows.

The repository owns persisted chat JSON validation and the distinction between
visible conversation messages and hidden generated context sidecars. Existing
thread metadata is freshly reloaded before each merge. The supported API process
serializes those reload/merge/commit transactions through its one local chat
mutation authority; this repository does not claim a cross-process fence.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, cast
from uuid import UUID
from uuid import uuid4

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy.sql.elements import ColumnElement

from app.db.results import dml_rowcount
from app.chat.models import (
    ChatMessage,
    ChatThread,
)
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatTurnConflictError, ThreadNotFoundError
from app.chat.context.current_pdf import (
    CurrentPdfContext,
    current_pdf_state_from_metadata,
)
from app.chat.context.types import CurrentPdfPageContext, PdfChatContextBaseline
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.generated_metadata import GeneratedContextMetadata
from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.context.generated_records import (
    GeneratedContextInvariantError,
    GeneratedContextRecord,
    generated_context_record_order_key,
    required_generated_context_record_from_message,
)
from app.chat.context.generated_snapshots import ReadingPositionContextSnapshot
from app.chat.context.persisted_generated import (
    sort_persisted_chat_messages_with_generated_context,
)
from app.chat.thread_workspace_state import (
    CURRENT_PDF_STATE_METADATA_KEY,
    THREAD_WORKSPACE_STATE_METADATA_KEY,
    ThreadWorkspaceState,
    ThreadWorkspaceStateInvariantError,
    empty_thread_workspace_state,
    preserved_current_pdf_state_for_workspace,
    reconcile_project_documents,
    thread_metadata_dict,
    workspace_state_from_input,
    workspace_state_from_metadata,
    workspace_state_to_metadata,
)
from app.db.upsert import dialect_upsert_insert
from app.documents.models import Document, DocumentChatAnchor
from app.projects.exceptions import ProjectNotFoundError
from app.projects.models import ProjectDocument
from app.projects.repository import ProjectsRepository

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
class ChatThreadForkClone:
    """Uncommitted relational fork state plus its complete identity mapping."""

    thread: ChatThread
    message_id_map: Mapping[UUID, UUID]
    canonical_assistants: tuple[ChatMessage, ...]


_CHAT_METADATA_KEYS = frozenset(
    (
        "selections",
        "ui_parts",
        "empty_response",
        "citation_context",
        "reading_position",
        "current_pdf_page",
        "project_document_events",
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

    async def create_or_get_thread(
        self,
        *,
        thread_id: UUID,
        project_id: UUID,
        title: str,
        open_document_ids: Sequence[UUID] | None = None,
        active_document_id: UUID | None = None,
        page_by_document_id: Mapping[UUID, int] | None = None,
    ) -> ChatThreadWorkspaceRead:
        """Create one caller-addressed thread or return its canonical replay."""

        existing = await self.get_thread_basic(thread_id)
        if existing is not None:
            return await self._project_thread_workspace_read(existing, project_id)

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
            current_pdf_state = await self._current_pdf_state_for_workspace_state(
                thread_id=thread_id,
                project_id=project_id,
                metadata=metadata_json,
                workspace_state=workspace_state,
            )
            if current_pdf_state is not None:
                metadata_json[CURRENT_PDF_STATE_METADATA_KEY] = current_pdf_state

        statement = (
            dialect_upsert_insert(self.session, ChatThread)
            .values(
                id=thread_id,
                project_id=project_id,
                title=_normalize_thread_title(title),
                metadata_json=metadata_json,
            )
            .on_conflict_do_nothing(index_elements=[ChatThread.id])
        )
        await self.session.execute(statement)

        canonical = await self.get_thread_basic(thread_id)
        if canonical is None:
            raise RuntimeError("Caller-addressed chat thread insert returned no row.")
        return await self._project_thread_workspace_read(canonical, project_id)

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
        source_messages = await self.list_messages(source_thread_id)
        visible_prefix: list[ChatMessage] = []
        for message in source_messages:
            if message.role not in VISIBLE_CHAT_ROLES:
                continue
            visible_prefix.append(message)
            if message.id == assistant_message.id:
                break
        else:
            raise ValueError("Assistant fork target is not in the source thread.")

        copied_human_ids = {
            message.id
            for message in visible_prefix
            if message.role == ChatMessageRole.human
        }
        owned_context_rows = [
            message
            for message in source_messages
            if message.role == ChatMessageRole.context
            and message.context_human_message_id is not None
            and message.context_human_message_id in copied_human_ids
        ]
        messages_to_copy = [*visible_prefix, *owned_context_rows]

        fork_base_title, fork_index = await self._next_fork_identity(source_thread)
        fork_title = _fork_title(fork_base_title, fork_index)
        metadata = thread_metadata_dict(source_thread.metadata_json)
        metadata.update(
            {
                FORK_BASE_TITLE_METADATA_KEY: fork_base_title,
                FORK_INDEX_METADATA_KEY: fork_index,
                FORK_NAMING_BASE_TITLE_METADATA_KEY: fork_base_title,
                FORK_SOURCE_THREAD_ID_METADATA_KEY: str(source_thread_id),
                FORK_SOURCE_MESSAGE_ID_METADATA_KEY: str(assistant_message.id),
            }
        )
        forked_thread = ChatThread(
            project_id=source_thread.project_id,
            title=fork_title,
            metadata_json=deepcopy(metadata),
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
        context_clones = [
            _forked_message(
                message,
                forked_thread_id=forked_thread_id,
                message_id_map=message_id_map,
            )
            for message in owned_context_rows
        ]

        self.session.add_all(visible_clones)
        await self.session.flush()
        self.session.add_all(context_clones)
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
        )
        await self.session.refresh(forked_thread)
        return ChatThreadForkClone(
            thread=forked_thread,
            message_id_map=MappingProxyType(message_id_map),
            canonical_assistants=tuple(
                message
                for message in visible_clones
                if message.role == ChatMessageRole.ai
            ),
        )

    async def _next_fork_identity(
        self,
        source_thread: ChatThread,
    ) -> tuple[str, int]:
        source_metadata = thread_metadata_dict(source_thread.metadata_json)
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
            metadata = thread_metadata_dict(metadata_json)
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
    ) -> list[ChatThread]:
        statement = (
            select(ChatThread)
            .where(ChatThread.project_id == project_id)
            .order_by(ChatThread.updated_at.desc())
        )
        if offset is not None:
            statement = statement.offset(offset)
        if limit is not None:
            statement = statement.limit(limit)
        result = await self.session.scalars(statement)
        return list(result.all())

    async def list_project_thread_workspace_reads(
        self,
        project_id: UUID,
        *,
        offset: int | None = None,
        limit: int | None = None,
    ) -> list[ChatThreadWorkspaceRead]:
        threads = await self.list_project_thread_previews(
            project_id,
            offset=offset,
            limit=limit,
        )
        project_document_ids = await ProjectsRepository(
            self.session
        ).list_project_document_ids(project_id)
        return [
            await self.thread_workspace_read(
                thread,
                project_document_ids=project_document_ids,
            )
            for thread in threads
        ]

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
        raw_metadata = thread.metadata_json
        metadata = thread_metadata_dict(raw_metadata)
        if THREAD_WORKSPACE_STATE_METADATA_KEY not in metadata:
            return empty_thread_workspace_state()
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
        )
        await self.session.refresh(thread)
        return workspace_state

    async def replace_thread_workspace_state(
        self,
        thread: ChatThread,
        *,
        open_document_ids: Sequence[UUID],
        active_document_id: UUID | None,
        page_by_document_id: Mapping[UUID, int],
    ) -> ThreadWorkspaceState:
        """Validate and replace workspace metadata in the caller's transaction."""

        project_id = thread.project_id
        valid_document_ids = set(
            await ProjectsRepository(self.session).list_project_document_ids(project_id)
        )
        workspace_state = workspace_state_from_input(
            open_document_ids=open_document_ids,
            active_document_id=active_document_id,
            page_by_document_id=page_by_document_id,
            valid_document_ids=valid_document_ids,
        )
        await self._merge_thread_workspace_state_metadata(
            thread,
            project_id=project_id,
            workspace_state=workspace_state,
        )
        await self.session.flush()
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

        metadata = thread_metadata_dict(thread.metadata_json)
        for key in remove_keys:
            metadata.pop(key, None)
        for key, value in (values or {}).items():
            metadata[key] = deepcopy(value)
        thread.metadata_json = metadata
        return metadata

    def set_thread_current_pdf_state_if_changed(
        self,
        thread: ChatThread,
        *,
        current_pdf: CurrentPdfContext,
    ) -> bool:
        state = current_pdf.to_metadata()
        metadata = thread_metadata_dict(thread.metadata_json)
        if metadata.get(CURRENT_PDF_STATE_METADATA_KEY) == state:
            return False
        self._merge_thread_metadata(
            thread,
            values={CURRENT_PDF_STATE_METADATA_KEY: state},
        )
        return True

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

    async def delete_thread(self, thread: ChatThread) -> None:
        await self.session.delete(thread)
        await self.session.flush()

    async def list_messages(self, thread_id: UUID) -> list[ChatMessage]:
        """Return persisted messages in display order, including generated context."""

        result = await self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .order_by(ChatMessage.created_at.asc())
        )
        return sort_persisted_chat_messages_with_generated_context(list(result.all()))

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

    async def list_generated_context_records_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
    ) -> list[GeneratedContextRecord]:
        """Load generated context sidecars attached to one human message."""

        result = await self.session.scalars(
            _generated_context_messages_select(thread_id)
            .where(ChatMessage.context_human_message_id == human_message_id)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        )
        entries: list[tuple[ChatMessage, GeneratedContextRecord]] = []
        for message in result.all():
            record = required_generated_context_record_from_message(message)
            entries.append((message, record))
        return [
            record
            for message, record in sorted(
                entries,
                key=lambda entry: generated_context_record_order_key(
                    entry[1],
                    message_id=entry[0].id,
                ),
            )
        ]

    async def list_generated_context_records_for_human_turn(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
    ) -> list[GeneratedContextRecord]:
        """Load generated context for one human prompt and loose turn snapshot."""

        result = await self.session.scalars(
            _generated_context_messages_select(thread_id)
            .where(ChatMessage.context_human_message_id == human_message_id)
            .where(ChatMessage.turn_id == turn_id)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        )
        entries: list[tuple[ChatMessage, GeneratedContextRecord]] = []
        for message in result.all():
            record = required_generated_context_record_from_message(message)
            entries.append((message, record))
        return [
            record
            for message, record in sorted(
                entries,
                key=lambda entry: generated_context_record_order_key(
                    entry[1],
                    message_id=entry[0].id,
                ),
            )
        ]

    async def list_generated_context_drafts_for_human_turn(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
    ) -> tuple[GeneratedContextMessageDraft, ...]:
        """Load the exact rendered context admitted with one human turn."""

        result = await self.session.scalars(
            _generated_context_messages_select(thread_id)
            .where(ChatMessage.context_human_message_id == human_message_id)
            .where(ChatMessage.turn_id == turn_id)
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        )
        entries: list[tuple[ChatMessage, GeneratedContextRecord]] = []
        for message in result.all():
            entries.append(
                (message, required_generated_context_record_from_message(message))
            )
        ordered = sorted(
            entries,
            key=lambda entry: generated_context_record_order_key(
                entry[1],
                message_id=entry[0].id,
            ),
        )
        return tuple(
            GeneratedContextMessageDraft(
                snapshot=record.snapshot,
                content=message.content,
            )
            for message, record in ordered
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
        return record.snapshot.to_current_pdf_context()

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
        return record.snapshot.to_current_pdf_context()

    async def list_project_document_generated_context_records(
        self,
        *,
        thread_id: UUID,
    ) -> list[GeneratedContextRecord]:
        result = await self.session.scalars(
            _generated_context_messages_select(thread_id)
            .where(
                ChatMessage.context_event.in_(
                    ("project_document_added", "project_document_changed")
                )
            )
            .order_by(ChatMessage.created_at.asc(), ChatMessage.id.asc())
        )
        records: list[GeneratedContextRecord] = []
        for message in result.all():
            records.append(required_generated_context_record_from_message(message))
        return records

    async def create_message(
        self,
        *,
        thread_id: UUID,
        role: ChatMessageRole,
        content: str,
        message_id: UUID | None = None,
        metadata_json: ChatMetadataJson | None = None,
        turn_id: UUID | None = None,
    ) -> ChatMessage:
        now = datetime.now(UTC)
        message = _new_chat_message(
            message_id=message_id,
            thread_id=thread_id,
            role=role,
            content=content,
            metadata_json=metadata_json,
            turn_id=turn_id,
            created_at=now,
            updated_at=now,
        )
        self.session.add(message)
        await self._touch_thread(thread_id)
        await self.session.flush()
        await self.session.refresh(message)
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
        await self._touch_thread(message.thread_id)
        await self.session.flush()
        await self.session.refresh(message)
        return message

    async def assign_message_turn_id(
        self,
        message: ChatMessage,
        *,
        turn_id: UUID,
    ) -> ChatMessage:
        message.turn_id = turn_id
        await self._touch_thread(message.thread_id)
        await self.session.flush()
        await self.session.refresh(message)
        return message

    async def delete_messages(self, messages: Sequence[ChatMessage]) -> None:
        thread_ids = {message.thread_id for message in messages}
        for message in messages:
            await self.session.delete(message)
        for thread_id in thread_ids:
            await self._touch_thread(thread_id)
        await self.session.flush()

    async def replace_context_messages_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
        generated_context_drafts: Sequence[GeneratedContextMessageDraft],
    ) -> None:
        """Replace derived context sidecars for one human prompt atomically in-session."""

        result = await self.session.execute(
            _generated_context_messages_delete(thread_id)
            .where(ChatMessage.context_human_message_id == human_message_id)
            .execution_options(synchronize_session=False)
        )
        deleted_count = dml_rowcount(result)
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
        if deleted_count or generated_context_drafts:
            await self._touch_thread(thread_id)
        await self.session.flush()

    async def _merge_thread_workspace_state_metadata(
        self,
        thread: ChatThread,
        *,
        project_id: UUID,
        workspace_state: ThreadWorkspaceState,
    ) -> None:
        metadata = thread_metadata_dict(thread.metadata_json)
        current_pdf_state = await self._current_pdf_state_for_workspace_state(
            thread_id=thread.id,
            project_id=project_id,
            metadata=metadata,
            workspace_state=workspace_state,
        )
        values: dict[str, Any] = {
            THREAD_WORKSPACE_STATE_METADATA_KEY: workspace_state_to_metadata(
                workspace_state
            )
        }
        remove_keys: tuple[str, ...] = ()
        if current_pdf_state is None:
            remove_keys = (CURRENT_PDF_STATE_METADATA_KEY,)
        else:
            values[CURRENT_PDF_STATE_METADATA_KEY] = current_pdf_state
        self._merge_thread_metadata(
            thread,
            values=values,
            remove_keys=remove_keys,
        )

    async def _current_pdf_state_for_workspace_state(
        self,
        *,
        thread_id: UUID,
        project_id: UUID,
        metadata: Mapping[str, Any],
        workspace_state: ThreadWorkspaceState,
    ) -> dict[str, Any] | None:
        current_pdf = (
            current_pdf_state_from_metadata(
                metadata[CURRENT_PDF_STATE_METADATA_KEY],
                context=f"chat thread {thread_id}",
            )
            if CURRENT_PDF_STATE_METADATA_KEY in metadata
            else None
        )
        active_document_id = workspace_state.active_document_id
        if active_document_id is None:
            return None

        existing_current_pdf = (
            None
            if current_pdf is None
            else preserved_current_pdf_state_for_workspace(
                current_pdf,
                workspace_state=workspace_state,
            )
        )
        if existing_current_pdf is not None:
            return existing_current_pdf.to_metadata()

        title_by_document_id = await self._project_document_titles_by_id(
            project_id=project_id,
            document_ids=(active_document_id,),
        )
        page_number = workspace_state.page_by_document_id.get(active_document_id)
        page: CurrentPdfPageContext | None = None
        if page_number is not None:
            page = {
                "document_id": str(active_document_id),
                "page_index": page_number - 1,
                "page_number": page_number,
            }
        return CurrentPdfContext(
            name=title_by_document_id.get(active_document_id),
            document_id=str(active_document_id),
            page=page,
        ).to_metadata()

    async def _project_document_titles_by_id(
        self,
        *,
        project_id: UUID,
        document_ids: Sequence[UUID],
    ) -> dict[UUID, str]:
        if not document_ids:
            return {}
        result = await self.session.execute(
            select(Document.id, Document.title)
            .join(ProjectDocument, ProjectDocument.document_id == Document.id)
            .where(ProjectDocument.project_id == project_id)
            .where(Document.id.in_(document_ids))
        )
        return {row.id: row.title for row in result.all()}

    async def _touch_thread(self, thread_id: UUID) -> None:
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


def _metadata_json_to_dict(
    metadata_json: ChatMetadataJson | None,
) -> dict[str, Any] | None:
    """Validate and detach known persisted chat metadata before storing it."""

    if metadata_json is None:
        return None
    unknown_keys = frozenset(metadata_json) - _CHAT_METADATA_KEYS
    if unknown_keys:
        formatted_keys = ", ".join(sorted(unknown_keys))
        raise ValueError(f"Unknown chat message metadata keys: {formatted_keys}.")
    return deepcopy({key: value for key, value in metadata_json.items()})


def _sql_bool(expression: object) -> ColumnElement[bool]:
    return cast(ColumnElement[bool], expression)
