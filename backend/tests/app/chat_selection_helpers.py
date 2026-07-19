"""Test builders for already admitted immutable chat selections."""

from __future__ import annotations

from collections.abc import Mapping

from app.chat.context.selection_types import ChatSelectionSnapshot
from app.chat.schemas import ActiveSelectionRequest


def admitted_chat_selection(
    value: ActiveSelectionRequest | Mapping[str, object],
    *,
    document_title: str = "Document",
) -> ChatSelectionSnapshot:
    if isinstance(value, ActiveSelectionRequest):
        request = value
    else:
        request_payload = dict(value)
        historical_title = request_payload.pop("document_title", document_title)
        if not isinstance(historical_title, str):
            raise TypeError("Admitted test selection title must be a string.")
        document_title = historical_title
        request = ActiveSelectionRequest.model_validate(request_payload)
    return ChatSelectionSnapshot.from_admitted_selection_request(
        request,
        document_title=document_title,
    )
