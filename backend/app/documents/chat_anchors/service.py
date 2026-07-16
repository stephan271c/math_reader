"""Service boundary for persisted document-scoped chat selection anchors.

Anchors keep the chat thread/message link and the document selection payload
that lets later chat turns return to the same source geometry.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import ValidationError

from app.chat.exceptions import (
    ChatMessageThreadMismatchError,
    ChatThreadNotFoundForAnchorError,
)
from app.chat.context.selection_types import SelectionInput
from app.chat.runs.message_metadata import EditSelectionCollectionKind
from app.documents.exceptions import (
    ChatAnchorNotFoundError,
    DocumentNotFoundError,
    DocumentSelectionInvariantError,
)
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from app.documents.repositories.documents import DocumentsRepository
from app.documents.schemas import (
    DocumentChatAnchorCreate,
    DocumentChatAnchorPageCreate,
    DocumentChatAnchorRead,
    SelectionOffsetRange,
)
from app.documents.serialization.documents import serialize_chat_anchor
from app.projects.repository import ProjectsRepository


class DocumentChatAnchorService:
    """Coordinates document, chat, and persisted anchor scope checks."""

    def __init__(
        self,
        documents: DocumentsRepository,
        chat_anchors: DocumentChatAnchorRepository,
        projects: ProjectsRepository | None = None,
    ) -> None:
        self.documents = documents
        self.chat_anchors = chat_anchors
        self.projects = projects

    async def validate_scope(
        self,
        *,
        document_id: UUID,
        thread_id: UUID,
        message_id: UUID | None = None,
    ) -> None:
        """Validate the cross-resource scope before an anchor is persisted.

        Message checks are thread-relative so an anchor cannot attach a message
        from a different chat thread to this document selection.
        """

        document = await self.documents.get_basic(document_id)
        if document is None:
            raise DocumentNotFoundError()
        if await self.chat_anchors.get_thread(thread_id) is None:
            raise ChatThreadNotFoundForAnchorError()
        if message_id is not None and (
            await self.chat_anchors.get_thread_message(
                thread_id=thread_id,
                message_id=message_id,
            )
            is None
        ):
            raise ChatMessageThreadMismatchError()

    async def create_anchor(
        self,
        *,
        document_id: UUID,
        payload: DocumentChatAnchorCreate,
    ):
        """Persist a validated anchor using the JSON shape read models expect."""

        await self.validate_scope(
            document_id=document_id,
            thread_id=payload.thread_id,
            message_id=payload.message_id,
        )
        # Persist only complete spans. Null-only offsets mean the selection had
        # no reliable source-text anchor, so serializers expose no offset payload.
        source_offsets_json = (
            payload.source_offsets.model_dump(mode="json")
            if payload.source_offsets is not None
            and payload.source_offsets.has_known_span
            else None
        )
        return await self.chat_anchors.create_chat_anchor(
            document_id=document_id,
            thread_id=payload.thread_id,
            message_id=payload.message_id,
            selected_text=payload.selected_text,
            pages_json=[page.model_dump(mode="json") for page in payload.pages],
            source_offsets_json=source_offsets_json,
            sentence_indices_json=payload.sentence_indices,
        )

    async def create_for_submitted_message_selection(
        self,
        *,
        project_id: UUID,
        thread_id: UUID,
        human_message_id: UUID,
        selection: SelectionInput,
    ) -> DocumentChatAnchorRead | None:
        """Create the server-owned anchor for a saved human-message selection.

        The caller owns the transaction, so the human message and its anchor
        can be committed together. A selection outside the thread's project is
        ignored instead of creating cross-project provenance.
        """

        if self.projects is None:
            raise RuntimeError(
                "Submitted selection anchor creation requires a project repository."
            )
        try:
            document_id = UUID(selection["document_id"])
        except (KeyError, TypeError, ValueError):
            return None
        if not await self.projects.has_document(project_id, document_id):
            return None

        payload = _submitted_selection_anchor_payload(
            thread_id=thread_id,
            human_message_id=human_message_id,
            selection=selection,
        )
        await self.validate_scope(
            document_id=document_id,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        source_offsets_json = (
            payload.source_offsets.model_dump(mode="json")
            if payload.source_offsets is not None
            and payload.source_offsets.has_known_span
            else None
        )
        anchor = await self.chat_anchors.create_submitted_selection_anchor(
            document_id=document_id,
            thread_id=thread_id,
            message_id=human_message_id,
            selected_text=payload.selected_text or "",
            pages_json=[page.model_dump(mode="json") for page in payload.pages],
            source_offsets_json=source_offsets_json,
            sentence_indices_json=payload.sentence_indices,
        )
        return serialize_chat_anchor(anchor)

    async def sync_for_replaced_message_selection(
        self,
        *,
        project_id: UUID,
        thread_id: UUID,
        human_message_id: UUID,
        selection: SelectionInput | None,
        selection_collection_kind: EditSelectionCollectionKind = (
            EditSelectionCollectionKind.OMITTED
        ),
    ) -> DocumentChatAnchorRead | None:
        """Make submitted anchors match a destructively replaced human message."""

        if selection is None:
            await self.chat_anchors.delete_submitted_selection_anchors_for_message(
                thread_id=thread_id,
                message_id=human_message_id,
            )
            return None
        if self.projects is None:
            raise RuntimeError(
                "Submitted selection anchor synchronization requires a project "
                "repository."
            )
        try:
            document_id = UUID(selection["document_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DocumentSelectionInvariantError(
                "Replaced chat selection is missing a valid document_id."
            ) from exc

        if not await self.projects.has_document(project_id, document_id):
            await self.chat_anchors.delete_submitted_selection_anchors_for_message(
                thread_id=thread_id,
                message_id=human_message_id,
            )
            return None

        try:
            payload = _submitted_selection_anchor_payload(
                thread_id=thread_id,
                human_message_id=human_message_id,
                selection=selection,
            )
        except ValidationError:
            return await self._settle_unanchorable_replaced_selection(
                document_id=document_id,
                thread_id=thread_id,
                human_message_id=human_message_id,
                selection_collection_kind=selection_collection_kind,
            )
        await self.validate_scope(
            document_id=document_id,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        source_offsets_json = (
            payload.source_offsets.model_dump(mode="json")
            if payload.source_offsets is not None
            and payload.source_offsets.has_known_span
            else None
        )
        pages_json = [page.model_dump(mode="json") for page in payload.pages]
        existing = await self.chat_anchors.get_submitted_selection_anchor_for_message(
            document_id=document_id,
            thread_id=thread_id,
            message_id=human_message_id,
        )
        if existing is not None:
            await self.chat_anchors.delete_submitted_selection_anchors_for_message(
                thread_id=thread_id,
                message_id=human_message_id,
                keep_anchor_id=UUID(str(existing.id)),
            )
            anchor = await self.chat_anchors.update_submitted_selection_anchor(
                existing,
                selected_text=payload.selected_text or "",
                pages_json=pages_json,
                source_offsets_json=source_offsets_json,
                sentence_indices_json=payload.sentence_indices,
            )
            return serialize_chat_anchor(anchor)

        await self.chat_anchors.delete_submitted_selection_anchors_for_message(
            thread_id=thread_id,
            message_id=human_message_id,
        )
        anchor = await self.chat_anchors.create_submitted_selection_anchor(
            document_id=document_id,
            thread_id=thread_id,
            message_id=human_message_id,
            selected_text=payload.selected_text or "",
            pages_json=pages_json,
            source_offsets_json=source_offsets_json,
            sentence_indices_json=payload.sentence_indices,
        )
        return serialize_chat_anchor(anchor)

    async def _settle_unanchorable_replaced_selection(
        self,
        *,
        document_id: UUID,
        thread_id: UUID,
        human_message_id: UUID,
        selection_collection_kind: EditSelectionCollectionKind,
    ) -> DocumentChatAnchorRead | None:
        """Tolerate legacy geometry without preserving a stale replacement."""

        if selection_collection_kind is EditSelectionCollectionKind.OMITTED:
            existing = (
                await self.chat_anchors.get_submitted_selection_anchor_for_message(
                    document_id=document_id,
                    thread_id=thread_id,
                    message_id=human_message_id,
                )
            )
            if existing is not None:
                await self.chat_anchors.delete_submitted_selection_anchors_for_message(
                    thread_id=thread_id,
                    message_id=human_message_id,
                    keep_anchor_id=UUID(str(existing.id)),
                )
                return serialize_chat_anchor(existing)
        elif (
            selection_collection_kind
            is not EditSelectionCollectionKind.EXPLICIT_NONEMPTY
        ):
            raise ValueError(
                "A non-null replaced selection must be omitted or explicit."
            )

        await self.chat_anchors.delete_submitted_selection_anchors_for_message(
            thread_id=thread_id,
            message_id=human_message_id,
        )
        return None

    async def require_anchor_for_document(
        self,
        *,
        document_id: UUID,
        anchor_id: UUID,
    ):
        """Return an anchor only when it belongs to the route document."""

        document = await self.documents.get_basic(document_id)
        if document is None:
            raise DocumentNotFoundError()

        anchor = await self.chat_anchors.get_chat_anchor(anchor_id)
        if anchor is None or anchor.document_id != document_id:
            raise ChatAnchorNotFoundError()
        return anchor

    async def delete_anchor(
        self,
        *,
        document_id: UUID,
        anchor_id: UUID,
    ) -> None:
        """Delete an anchor after enforcing the same document scope as reads."""

        await self.require_anchor_for_document(
            document_id=document_id,
            anchor_id=anchor_id,
        )
        await self.chat_anchors.delete_chat_anchor(
            document_id=document_id,
            anchor_id=anchor_id,
        )


def _submitted_selection_anchor_payload(
    *,
    thread_id: UUID,
    human_message_id: UUID,
    selection: SelectionInput,
) -> DocumentChatAnchorCreate:
    source_offsets = selection.get("source_offsets")
    return DocumentChatAnchorCreate(
        thread_id=thread_id,
        message_id=human_message_id,
        selected_text=selection["text"],
        pages=[
            DocumentChatAnchorPageCreate.model_validate(page)
            for page in selection["pages"]
        ],
        source_offsets=(
            None
            if source_offsets is None
            else SelectionOffsetRange.model_validate(source_offsets)
        ),
        sentence_indices=selection.get("sentence_indices"),
    )
