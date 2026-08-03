"""Service boundary for persisted document-scoped chat selection anchors.

Anchors keep the chat thread/message link and the document selection payload
that lets later chat turns return to the same source geometry.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from uuid import UUID

from app.chat.context.selection_types import ChatSelection
from app.chat.models import ChatMessage
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository


class DocumentChatAnchorService:
    """Reconciles server-owned anchors with committed chat selections."""

    def __init__(
        self,
        chat_anchors: DocumentChatAnchorRepository,
    ) -> None:
        self.chat_anchors = chat_anchors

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
        await self._create_thread_anchor_if_absent(
            human_message=human_message,
            selections=selections,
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
        await self._create_thread_anchor_if_absent(
            human_message=human_message,
            selections=selections,
        )

    async def _create_thread_anchor_if_absent(
        self,
        *,
        human_message: ChatMessage,
        selections: Sequence[ChatSelection],
    ) -> None:
        """Freeze the first submitted rectangle once for an unanchored thread."""

        first_selection = next(iter(selections), None)
        if first_selection is None:
            return
        if not await self.chat_anchors.claim_thread_anchor_initialization(
            human_message.thread_id
        ):
            return
        self.chat_anchors.add_thread_anchor(
            _thread_anchor_from_selection(
                thread_id=human_message.thread_id,
                selection=first_selection,
            )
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


def _thread_anchor_from_selection(
    *,
    thread_id: UUID,
    selection: ChatSelection,
) -> DocumentChatAnchor:
    """Build the one bounded visible marker from selection/page/rect zero."""

    first_page = selection.pages[0]
    first_rect = first_page.rects[0]
    return DocumentChatAnchor(
        document_id=selection.document_id,
        thread_id=thread_id,
        message_id=None,
        selection_index=None,
        source=DocumentChatAnchorSource.thread_anchor,
        selected_text=selection.text[:80],
        pages_json=[
            {
                "page_index": first_page.page_index,
                "rects": [
                    {
                        "x0": first_rect.x0,
                        "y0": first_rect.y0,
                        "x1": first_rect.x1,
                        "y1": first_rect.y1,
                    }
                ],
            }
        ],
        source_offsets_json=None,
        sentence_indices_json=None,
    )


def thread_anchor_from_submitted_selection_anchor(
    submitted_anchor: DocumentChatAnchor,
    *,
    target_thread_id: UUID,
) -> DocumentChatAnchor:
    """Derive an independently owned stable marker from copied provenance."""

    if submitted_anchor.source != DocumentChatAnchorSource.submitted_selection:
        raise ValueError(
            "Stable thread anchors require submitted-selection provenance."
        )
    try:
        first_page = submitted_anchor.pages_json[0]
        first_rect = first_page["rects"][0]
        page_index = first_page["page_index"]
        geometry = {key: first_rect[key] for key in ("x0", "y0", "x1", "y1")}
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError(
            "Submitted-selection provenance has invalid geometry."
        ) from exc
    return DocumentChatAnchor(
        document_id=submitted_anchor.document_id,
        thread_id=target_thread_id,
        message_id=None,
        selection_index=None,
        source=DocumentChatAnchorSource.thread_anchor,
        selected_text=(submitted_anchor.selected_text or "")[:80],
        pages_json=[{"page_index": page_index, "rects": [deepcopy(geometry)]}],
        source_offsets_json=None,
        sentence_indices_json=None,
    )
