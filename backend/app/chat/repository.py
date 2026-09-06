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

from sqlalchemy import and_, bindparam, func, literal_column, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased, selectinload
from sqlalchemy.sql.elements import ColumnElement

from app.arxiv.models import ArxivReadSnapshotChatReference
from app.arxiv.repository import ArxivReadSnapshotRepository
from app.chat.checkpoints import (
    CanonicalCheckpointError,
    canonical_assistant_metadata,
)
from app.chat.models import ChatMessage, ChatThread, ChatThreadCreationRequest
from app.chat.message_parts import (
    assistant_message_parts,
    human_message_parts,
    message_parts_from_storage,
    message_parts_to_storage,
)
from app.chat.search_projection import project_chat_message_search
from app.chat.search_query import ChatSearchPrefixQuery
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatHistoryCursorInvalidError,
    ChatHistoryRevisionGapError,
    ChatThreadCreationReplayUnavailableError,
    ChatThreadIdempotencyConflictError,
    ThreadNotFoundError,
)
from app.chat.context.message_metadata_types import (
    HumanChatMessageMetadata,
    HumanChatMessageMetadataDecodeError,
    human_metadata_from_storage,
    human_metadata_to_storage,
)
from app.chat.context.assistant_metadata import (
    AssistantExternalSourceToolResultPart,
    AssistantMessageMetadata,
    assistant_metadata_to_storage,
)
from app.chat.context.selection_types import (
    ChatSelection,
    compact_chat_selections_to_storage,
)
from app.chat.context.chat_annotation_types import (
    ChatAnnotation,
    chat_annotations_to_storage,
    remap_chat_annotation_sources,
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
from app.db.upsert import postgres_upsert_insert
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from app.projects.exceptions import ProjectNotFoundError
from app.projects.repository import ProjectsRepository
from app.projects.models import Project

VISIBLE_CHAT_ROLES = (ChatMessageRole.human, ChatMessageRole.ai)
FORK_BASE_TITLE_METADATA_KEY = "chat_fork_base_title"
FORK_INDEX_METADATA_KEY = "chat_fork_index"
FORK_NAMING_BASE_TITLE_METADATA_KEY = "chat_fork_naming_base_title"
CHAT_TITLE_SOURCE_METADATA_KEY = "chat_title_source"
CHAT_TITLE_SOURCE_FALLBACK = "fallback"
CHAT_TITLE_SOURCE_GENERATED = "generated"
CHAT_TITLE_SOURCE_MANUAL = "manual"
# Canonical per-thread indexes own visible message ordering.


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
class RankedThreadSearchRow:
    """One thread's highest-ranked visible message."""

    thread_id: UUID
    project_id: UUID
    project_name: str
    title: str
    updated_at: datetime
    message_id: UUID
    message_role: ChatMessageRole
    message_index: int
    parts_json: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RecentThreadSearchRow:
    """One recent thread returned when the admitted query has no terms."""

    thread_id: UUID
    project_id: UUID
    project_name: str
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
class _ChatHistoryCursor:
    thread_id: UUID
    canonical_revision: int
    canonical_index: int
    message_id: UUID


def _build_ranked_thread_search_statement(
    *,
    prefix_query: ChatSearchPrefixQuery,
    project_id: UUID | None,
    result_limit: int,
):
    """Build one scoped prefix-FTS query and select one winner per thread."""

    simple_config = literal_column("'simple'::regconfig")
    search_vector = func.to_tsvector(simple_config, ChatMessage.search_text)
    tsquery = func.to_tsquery(
        simple_config,
        bindparam("prefix_tsquery", prefix_query.value),
    )
    # The default ts_rank_cd normalization option (zero) keeps PostgreSQL's
    # cover-density rank unmodified; stable IDs settle otherwise equal ranks.
    rank = func.ts_rank_cd(search_vector, tsquery)
    matching_statement = select(
        ChatMessage.id.label("message_id"),
        ChatMessage.thread_id,
        rank.label("rank"),
    ).where(search_vector.bool_op("@@")(tsquery))
    if project_id is not None:
        matching_statement = matching_statement.join(
            ChatThread,
            ChatThread.id == ChatMessage.thread_id,
        ).where(
            ChatThread.project_id == project_id,
        )
    matching_messages = matching_statement.cte("matching_chat_messages")
    ranked_messages = select(
        *matching_messages.c,
        func.row_number()
        .over(
            partition_by=matching_messages.c.thread_id,
            order_by=(
                matching_messages.c.rank.desc(),
                matching_messages.c.message_id.asc(),
            ),
        )
        .label("thread_match_rank"),
    ).cte("ranked_chat_messages")
    return (
        select(
            ranked_messages.c.thread_id,
            ChatThread.project_id,
            Project.name.label("project_name"),
            ChatThread.title,
            ChatThread.updated_at,
            ranked_messages.c.message_id,
            ChatMessage.role.label("message_role"),
            ChatMessage.canonical_index.label("message_index"),
            ChatMessage.parts_json,
        )
        .join(ChatMessage, ChatMessage.id == ranked_messages.c.message_id)
        .join(ChatThread, ChatThread.id == ranked_messages.c.thread_id)
        .join(Project, Project.id == ChatThread.project_id)
        .where(ranked_messages.c.thread_match_rank == 1)
        .order_by(
            ranked_messages.c.rank.desc(),
            ChatThread.updated_at.desc(),
            ranked_messages.c.thread_id.asc(),
        )
        .limit(result_limit)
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
        metadata_json: dict[str, Any] = {
            CHAT_TITLE_SOURCE_METADATA_KEY: CHAT_TITLE_SOURCE_FALLBACK,
        }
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
                CHAT_TITLE_SOURCE_METADATA_KEY: CHAT_TITLE_SOURCE_FALLBACK,
                THREAD_WORKSPACE_STATE_METADATA_KEY: workspace_state_to_metadata(
                    workspace_state
                ),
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
            postgres_upsert_insert(ChatThreadCreationRequest)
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
                    _visible_messages_select(source_thread_id).order_by(
                        ChatMessage.canonical_index.asc(), ChatMessage.id.asc()
                    )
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
        metadata = {
            FORK_BASE_TITLE_METADATA_KEY: fork_base_title,
            FORK_INDEX_METADATA_KEY: fork_index,
            FORK_NAMING_BASE_TITLE_METADATA_KEY: fork_base_title,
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
        await self.session.flush()

        await self._copy_arxiv_read_snapshot_references(message_id_map)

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
            .join(ChatMessage, ChatMessage.id == DocumentChatAnchor.message_id)
            .where(DocumentChatAnchor.thread_id == source_thread_id)
            .where(DocumentChatAnchor.message_id.in_(tuple(message_id_map)))
            .where(
                DocumentChatAnchor.source
                == DocumentChatAnchorSource.submitted_selection
            )
            .where(ChatMessage.role == ChatMessageRole.human)
            .order_by(
                ChatMessage.canonical_index.asc(),
                ChatMessage.id.asc(),
                DocumentChatAnchor.selection_index.asc(),
                DocumentChatAnchor.id.asc(),
            )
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
                )
            )
        source_thread_anchor = await self.session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.thread_id == source_thread_id,
                DocumentChatAnchor.source == DocumentChatAnchorSource.thread_anchor,
            )
        )
        if source_thread_anchor is not None:
            self.session.add(
                DocumentChatAnchor(
                    document_id=source_thread_anchor.document_id,
                    thread_id=target_thread_id,
                    message_id=None,
                    selection_index=None,
                    source=DocumentChatAnchorSource.thread_anchor,
                    selected_text=source_thread_anchor.selected_text,
                    pages_json=deepcopy(source_thread_anchor.pages_json),
                )
            )
            await self.session.execute(
                update(ChatThread)
                .where(ChatThread.id == target_thread_id)
                .values(stable_anchor_initialized=True)
            )
        await self.session.flush()

    async def _copy_arxiv_read_snapshot_references(
        self,
        message_id_map: Mapping[UUID, UUID],
    ) -> None:
        if not message_id_map:
            return
        rows = await self.session.execute(
            select(
                ArxivReadSnapshotChatReference.message_id,
                ArxivReadSnapshotChatReference.versioned_arxiv_id,
            ).where(
                ArxivReadSnapshotChatReference.message_id.in_(tuple(message_id_map))
            )
        )
        repository = ArxivReadSnapshotRepository(self.session)
        references_by_message: dict[UUID, set[str]] = {}
        for message_id, versioned_arxiv_id in rows:
            references_by_message.setdefault(message_id, set()).add(versioned_arxiv_id)
        for source_message_id, versioned_ids in references_by_message.items():
            await repository.retain_for_chat_message(
                message_id=message_id_map[source_message_id],
                versioned_arxiv_ids=versioned_ids,
            )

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

    async def search_ranked_threads(
        self,
        *,
        prefix_query: ChatSearchPrefixQuery,
        project_id: UUID | None,
        result_limit: int,
    ) -> list[RankedThreadSearchRow]:
        """Return best-message thread winners from one built-in FTS query."""

        statement = _build_ranked_thread_search_statement(
            prefix_query=prefix_query,
            project_id=project_id,
            result_limit=result_limit,
        )
        rows = (await self.session.execute(statement)).tuples().all()
        return [RankedThreadSearchRow(*row) for row in rows]

    async def list_recent_threads_for_search(
        self,
        *,
        project_id: UUID | None,
        limit: int,
    ) -> list[RecentThreadSearchRow]:
        """Return modal recent-mode rows without manufacturing message matches."""

        statement = (
            select(
                ChatThread.id,
                ChatThread.project_id,
                Project.name,
                ChatThread.title,
                ChatThread.updated_at,
            )
            .join(Project, Project.id == ChatThread.project_id)
            .order_by(ChatThread.updated_at.desc(), ChatThread.id.asc())
            .limit(limit)
        )
        if project_id is not None:
            statement = statement.where(ChatThread.project_id == project_id)
        rows = (await self.session.execute(statement)).tuples().all()
        return [RecentThreadSearchRow(*row) for row in rows]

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
        self._merge_thread_metadata(
            thread,
            values={CHAT_TITLE_SOURCE_METADATA_KEY: CHAT_TITLE_SOURCE_MANUAL},
        )
        await self.session.flush()
        await self.session.refresh(thread)
        return thread

    async def update_generated_title_if_fallback(
        self,
        thread_id: UUID,
        *,
        title: str,
    ) -> bool:
        """Replace only an auto-title fallback while preserving all metadata."""

        thread = await self.reload_thread_for_metadata_mutation(thread_id)
        metadata = thread_metadata_mapping(thread.metadata_json)
        if metadata.get(CHAT_TITLE_SOURCE_METADATA_KEY) != CHAT_TITLE_SOURCE_FALLBACK:
            return False
        thread.title = _normalize_thread_title(title)
        self._merge_thread_metadata(
            thread,
            values={CHAT_TITLE_SOURCE_METADATA_KEY: CHAT_TITLE_SOURCE_GENERATED},
        )
        await self.session.flush()
        return True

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

        message = aliased(ChatMessage)
        join_condition: ColumnElement[bool] = and_(
            message.thread_id == ChatThread.id,
            message.role.in_(VISIBLE_CHAT_ROLES),
        )
        cursor: _ChatHistoryCursor | None = None
        if before is not None:
            cursor = _decode_history_cursor(before)
            if cursor.thread_id != thread_id:
                raise ChatHistoryCursorInvalidError()
            join_condition = and_(
                join_condition,
                or_(
                    message.canonical_index < cursor.canonical_index,
                    and_(
                        message.canonical_index == cursor.canonical_index,
                        message.id < cursor.message_id,
                    ),
                ),
            )
        rows = (
            await self.session.execute(
                select(
                    ChatThread.canonical_revision,
                    message,
                )
                .select_from(ChatThread)
                .outerjoin(message, join_condition)
                .where(ChatThread.id == thread_id)
                .order_by(
                    message.canonical_index.desc().nulls_last(),
                    message.id.desc().nulls_last(),
                )
                .limit(limit + 1)
            )
        ).all()
        if not rows:
            return None
        canonical_revision = rows[0].canonical_revision
        if cursor is not None and cursor.canonical_revision != canonical_revision:
            raise ChatHistoryRevisionGapError()
        newest_first = [row[1] for row in rows if row[1] is not None]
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
        return CanonicalChatHistoryPage(
            canonical_revision=canonical_revision,
            messages=tuple(selected),
            has_more=has_more,
            next_cursor=next_cursor,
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
            .where(_visible_before_message_filter(message))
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

    async def create_human_message(
        self,
        *,
        thread_id: UUID,
        message_id: UUID,
        turn_id: UUID,
        content: str,
        metadata_json: HumanChatMessageMetadata | None = None,
    ) -> ChatMessage:
        """Stage a current human write with caller-owned message and turn IDs.

        Product metadata contains only compact message attachments.
        """

        parts = human_message_parts(message_id=message_id, text=content)
        message = ChatMessage(
            id=message_id,
            thread_id=thread_id,
            role=ChatMessageRole.human,
            parts_json=message_parts_to_storage(parts),
            search_text=project_chat_message_search(parts).search_text,
            canonical_index=await self._next_canonical_message_index(thread_id),
            metadata_json=(
                None
                if metadata_json is None
                else deepcopy(human_metadata_to_storage(metadata_json))
            ),
            turn_id=turn_id,
        )
        self.session.add(message)
        return message

    async def set_human_input_checkpoint(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
        checkpoint_id: str,
    ) -> None:
        """Select the native input boundary for a human turn's canonical branch."""

        if not checkpoint_id.strip():
            raise ValueError("Turn input checkpoint id must be nonblank.")
        message = await self.get_message_by_role(
            thread_id=thread_id,
            message_id=human_message_id,
            role=ChatMessageRole.human,
        )
        if message is None or message.turn_id != turn_id:
            raise ChatMessagesMissingError(
                thread_id=thread_id,
                missing_message_ids=(human_message_id,),
            )
        message.input_checkpoint_id = checkpoint_id

    async def create_assistant_message(
        self,
        *,
        thread_id: UUID,
        message_id: UUID,
        turn_id: UUID,
        metadata_json: AssistantMessageMetadata,
    ) -> ChatMessage:
        """Stage a current assistant write with caller-owned correlation IDs.

        Ordered application parts own assistant display content. Metadata contains
        only message-level state and checkpoint identity.
        """

        parts = assistant_message_parts(
            message_id=message_id,
            ui_parts=metadata_json.ui_parts,
        )
        message = ChatMessage(
            id=message_id,
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            parts_json=message_parts_to_storage(parts),
            search_text=project_chat_message_search(parts).search_text,
            canonical_index=await self._next_canonical_message_index(thread_id),
            metadata_json=deepcopy(assistant_metadata_to_storage(metadata_json)),
            turn_id=turn_id,
        )
        self.session.add(message)
        await ArxivReadSnapshotRepository(self.session).retain_for_chat_message(
            message_id=message_id,
            versioned_arxiv_ids=_arxiv_read_snapshot_references(metadata_json.ui_parts),
        )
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
        turn_id: UUID,
        chat_annotations: Sequence[ChatAnnotation] = (),
    ) -> ChatMessage:
        """Serialize the admitted Edit selection tuple once at its SQL owner."""

        metadata: dict[str, Any] = {}
        if selections:
            metadata["selections"] = compact_chat_selections_to_storage(selections)
        if chat_annotations:
            metadata["chat_annotations"] = chat_annotations_to_storage(chat_annotations)
        parts = human_message_parts(message_id=message.id, text=content)
        message.parts_json = message_parts_to_storage(parts)
        message.search_text = project_chat_message_search(parts).search_text
        message.metadata_json = metadata or None
        message.turn_id = turn_id
        return message

    async def delete_messages(self, messages: Sequence[ChatMessage]) -> None:
        for message in messages:
            await self.session.delete(message)

    async def advance_canonical_revision(
        self,
        thread_id: UUID,
    ) -> int:
        """Advance visible transcript authority inside the caller transaction."""

        revision = await self.session.scalar(
            update(ChatThread)
            .where(ChatThread.id == thread_id)
            .values(canonical_revision=ChatThread.canonical_revision + 1)
            .returning(ChatThread.canonical_revision)
        )
        if revision is None:
            raise ThreadNotFoundError()
        await self.session.flush()
        return revision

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


def _arxiv_read_snapshot_references(
    ui_parts: Sequence[object],
) -> set[str]:
    return {
        entry.article_id
        for part in ui_parts
        if isinstance(part, AssistantExternalSourceToolResultPart)
        for entry in part.data.entries
        if entry.source == "arxiv" and entry.result_kind == "fetch"
    }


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
    parts = message_parts_from_storage(
        message.parts_json,
        message_id=source_message_id,
    )
    return ChatMessage(
        id=message_id_map[source_message_id],
        thread_id=forked_thread_id,
        role=message.role,
        parts_json=message_parts_to_storage(parts),
        search_text=project_chat_message_search(parts).search_text,
        canonical_index=message.canonical_index,
        metadata_json=_forked_message_metadata(
            message,
            message_id_map=message_id_map,
        ),
        input_checkpoint_id=message.input_checkpoint_id,
        turn_id=message.turn_id,
    )


def _forked_message_metadata(
    message: ChatMessage,
    *,
    message_id_map: Mapping[UUID, UUID],
) -> dict[str, Any] | None:
    """Copy display metadata; the cloned row implies checkpoint ownership."""

    if message.role == ChatMessageRole.human:
        try:
            human_metadata = human_metadata_from_storage(message.metadata_json)
        except HumanChatMessageMetadataDecodeError as exc:
            raise CanonicalCheckpointError(
                f"Cannot fork canonical human {message.id}: metadata is invalid."
            ) from exc
        return (
            None
            if human_metadata is None
            else human_metadata_to_storage(
                human_metadata.model_copy(
                    update={
                        "chat_annotations": remap_chat_annotation_sources(
                            human_metadata.chat_annotations, message_id_map
                        )
                    }
                )
            )
        )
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
    if assistant_metadata.checkpoint_id is None:
        raise CanonicalCheckpointError(
            f"Cannot fork canonical assistant {message.id}: checkpoint reference is missing."
        )
    storage = assistant_metadata_to_storage(assistant_metadata)
    # A snapshot is keyed to the source thread and revision. The fork keeps the
    # checkpoint and visible UI metadata, then reprojects context for its own key.
    storage.pop("context_snapshot", None)
    return storage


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
    # the visible tail even if a legacy index does not place them after the human.
    return _sql_bool(
        or_(
            ChatMessage.canonical_index > message.canonical_index,
            (ChatMessage.turn_id == turn_id) & (ChatMessage.id != message.id),
        )
    )


def _visible_before_message_filter(message: ChatMessage) -> ColumnElement[bool]:
    """Match the transcript ordering, including corrupt duplicate indexes."""

    return _sql_bool(
        or_(
            ChatMessage.canonical_index < message.canonical_index,
            (ChatMessage.canonical_index == message.canonical_index)
            & (ChatMessage.id < message.id),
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
