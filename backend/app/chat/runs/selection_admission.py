"""Admission of trusted historical selections for new and edited chat turns."""

from __future__ import annotations

from collections.abc import Sequence

from app.chat.context.selection_types import ChatSelectionSnapshot
from app.chat.exceptions import ChatSelectionContextInvalidError
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.chat.schemas import ActiveSelectionRequest

MAX_SELECTION_DOCUMENT_TITLE_CHARS = 255


async def admit_chat_selections(
    *,
    requests: Sequence[ActiveSelectionRequest],
    document_loader: ProjectDocumentLoader,
) -> tuple[ChatSelectionSnapshot, ...]:
    """Resolve ordered requests against one cached project-document snapshot set."""

    documents_by_id = {
        snapshot.id: snapshot for snapshot in await document_loader.list()
    }
    admitted: list[ChatSelectionSnapshot] = []
    for request in requests:
        document = documents_by_id.get(str(request.document_id))
        if document is None:
            raise ChatSelectionContextInvalidError()
        admitted.append(
            ChatSelectionSnapshot.from_admitted_selection_request(
                request,
                document_title=_normalize_document_title(document.title),
            )
        )
    return tuple(admitted)


def _normalize_document_title(value: str) -> str:
    return " ".join(value.split())[:MAX_SELECTION_DOCUMENT_TITLE_CHARS]
