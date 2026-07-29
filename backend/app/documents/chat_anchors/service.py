"""Service boundary for persisted document-scoped chat selection anchors.

Anchors keep the chat thread/message link and the document selection payload
that lets later chat turns return to the same source geometry.
"""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from app.chat.exceptions import (
    ChatMessageThreadMismatchError,
    ChatThreadNotFoundForAnchorError,
)
from app.chat.context.selection_types import ChatSelection
from app.chat.models import ChatMessage
from app.documents.exceptions import (
    ChatAnchorNotFoundError,
    DocumentNotFoundError,
)
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from app.documents.repositories.documents import DocumentsRepository
from app.documents.schemas import DocumentChatAnchorCreate


class DocumentChatAnchorService:
    """Coordinates document, chat, and persisted anchor scope checks."""

    def __init__(
        self,
        documents: DocumentsRepository,
        chat_anchors: DocumentChatAnchorRepository,
    ) -> None:
        self.documents = documents
        self.chat_anchors = chat_anchors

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

    async def reconcile_for_submitted_message_selections(
        self,
        *,
        human_message: ChatMessage,
        selections: Sequence[ChatSelection],
    ) -> None:
        """Reconcile every indexed anchor for a saved human-message collection.

        The caller owns the transaction, so the human message and its anchor
        collection can be committed or rolled back together.
        """

        existing = await self.load_submitted_selection_anchors(
            human_message=human_message,
        )
        self.stage_submitted_selection_anchor_reconciliation(
            human_message=human_message,
            selections=selections,
            existing=existing,
        )

    async def load_submitted_selection_anchors(
        self,
        *,
        human_message: ChatMessage,
    ) -> list[DocumentChatAnchor]:
        """Read existing submitted anchors before a caller stages mutations."""

        return await self.chat_anchors.list_submitted_selection_anchors_for_message(
            thread_id=human_message.thread_id,
            message_id=human_message.id,
        )

    def stage_submitted_selection_anchor_reconciliation(
        self,
        *,
        human_message: ChatMessage,
        selections: Sequence[ChatSelection],
        existing: Sequence[DocumentChatAnchor],
    ) -> None:
        """Stage an anchor replacement after all settlement reads complete."""

        self.chat_anchors.stage_reconciled_submitted_selection_anchors(
            existing=existing,
            desired=_submitted_selection_anchors(human_message, selections),
        )

    async def create_for_submitted_message_selections(
        self,
        *,
        human_message: ChatMessage,
        selections: Sequence[ChatSelection],
    ) -> None:
        """Insert anchors for a human message created in the same transaction."""

        await self.chat_anchors.create_submitted_selection_anchors(
            _submitted_selection_anchors(human_message, selections)
        )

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


def _submitted_selection_anchors(
    human_message: ChatMessage,
    selections: Sequence[ChatSelection],
) -> list[DocumentChatAnchor]:
    thread_id = human_message.thread_id
    human_message_id = human_message.id
    desired: list[DocumentChatAnchor] = []
    for selection_index, selection in enumerate(selections):
        source_offsets = selection.source_offsets
        desired.append(
            DocumentChatAnchor(
                document_id=selection.document_id,
                thread_id=thread_id,
                message_id=human_message_id,
                selection_index=selection_index,
                source=DocumentChatAnchorSource.submitted_selection,
                selected_text=selection.text,
                pages_json=[
                    {
                        "page_index": page.page_index,
                        "rects": [
                            {
                                "x0": rect.x0,
                                "y0": rect.y0,
                                "x1": rect.x1,
                                "y1": rect.y1,
                            }
                            for rect in page.rects
                        ],
                    }
                    for page in selection.pages
                ],
                source_offsets_json=(
                    {"start": source_offsets.start, "end": source_offsets.end}
                    if source_offsets is not None and source_offsets.start is not None
                    else None
                ),
                sentence_indices_json=(
                    list(selection.sentence_indices)
                    if selection.sentence_indices is not None
                    else None
                ),
            )
        )
    return desired
