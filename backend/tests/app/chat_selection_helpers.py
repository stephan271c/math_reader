"""Test builders for already admitted immutable chat selections."""

from __future__ import annotations

from collections.abc import Mapping

from app.chat.context.selection_types import ChatSelection
from app.chat.schemas import ActiveSelectionRequest


def admitted_chat_selection(
    value: ActiveSelectionRequest | Mapping[str, object],
    *,
    document_title: str = "Document",
) -> ChatSelection:
    if isinstance(value, ActiveSelectionRequest):
        return ChatSelection.from_admitted_request(
            value,
            document_title=document_title,
        )

    request_payload = dict(value)
    admitted_title = request_payload.pop("document_title", document_title)
    for obsolete_field in (
        "raw_pdf_text",
        "source_offsets",
        "sentence_indices",
        "statements",
        "selection_expansion",
    ):
        request_payload.pop(obsolete_field, None)
    if not isinstance(admitted_title, str):
        raise TypeError("admitted chat selection title must be a string")
    request = ActiveSelectionRequest.model_validate(request_payload)
    return ChatSelection.from_admitted_request(
        request,
        document_title=admitted_title,
    )
