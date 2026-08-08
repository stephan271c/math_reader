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

    admitted_payload = dict(value)
    admitted_payload.setdefault("document_title", document_title)
    return ChatSelection.model_validate(admitted_payload)
