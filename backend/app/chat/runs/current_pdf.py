from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.agent.page_context import (
    current_page_context_key,
    resolve_current_page_context,
)
from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_records import (
    current_pdf_record_from_context_message,
    generated_context_human_message_id,
)
from app.chat.context.types import CurrentPdfPageContext, PdfChatContextBaseline
from app.chat.exceptions import ChatCurrentPageInvalidError
from app.chat.models import ChatMessage, ChatThread
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.chat.schemas import ChatEditRequest, ChatRerunRequest, ChatRunRequest


def current_pdf_state_from_thread(thread: ChatThread) -> CurrentPdfContext | None:
    metadata = thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    state = metadata.get("current_pdf_state")
    if not isinstance(state, dict):
        return None
    name = state.get("name")
    document_id = state.get("document_id")
    page = _coerce_current_pdf_page(state.get("page"))
    return CurrentPdfContext(
        name=name if isinstance(name, str) else None,
        document_id=document_id if isinstance(document_id, str) else None,
        page=page,
    )


async def effective_current_pdf_for_payload(
    *,
    session: AsyncSession,
    project_id: UUID,
    thread: ChatThread,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
    document_loader: ProjectDocumentLoader,
    fallback: CurrentPdfContext | None = None,
) -> CurrentPdfContext:
    previous = current_pdf_state_from_thread(thread) or fallback or CurrentPdfContext()
    current_page = previous.page
    fields = payload.model_fields_set

    if "currentPdfPage" in fields:
        current_page = await current_page_from_payload(
            session=session,
            project_id=project_id,
            payload=payload,
            document_loader=document_loader,
        )

    name = previous.name
    if "currentPdfName" in fields:
        name = payload.currentPdfName

    document_id = previous.document_id
    if "currentPdfDocumentId" in fields:
        document_id = payload.currentPdfDocumentId

    if current_page is not None:
        if not document_id:
            document_id = current_page["document_id"]
        elif current_page.get("document_id") != document_id:
            current_page = None
    elif "currentPdfDocumentId" in fields and document_id is None:
        current_page = None

    if (
        "currentPdfDocumentId" in fields
        and document_id is not None
        and current_page is not None
        and current_page.get("document_id") != document_id
    ):
        current_page = None

    effective = CurrentPdfContext(name=name, document_id=document_id, page=current_page)
    persist_current_pdf_state_if_changed(thread=thread, current_pdf=effective)
    return effective


def persist_current_pdf_state_if_changed(
    *,
    thread: ChatThread,
    current_pdf: CurrentPdfContext,
) -> None:
    metadata = thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    state = current_pdf_state_to_metadata(current_pdf)
    if metadata.get("current_pdf_state") == state:
        return
    thread.metadata_json = {**metadata, "current_pdf_state": state}


def current_pdf_state_to_metadata(
    current_pdf: CurrentPdfContext,
) -> dict[str, Any]:
    return {
        "name": current_pdf.name,
        "document_id": current_pdf.document_id,
        "page": dict(current_pdf.page) if current_pdf.page is not None else None,
    }


async def current_page_from_payload(
    *,
    session: AsyncSession,
    project_id: UUID,
    payload: ChatRunRequest | ChatRerunRequest | ChatEditRequest,
    document_loader: ProjectDocumentLoader,
) -> CurrentPdfPageContext | None:
    if payload.currentPdfPage is None:
        return None
    try:
        return await resolve_current_page_context(
            session=session,
            project_id=project_id,
            page=payload.currentPdfPage,
            project_documents=await document_loader.list(),
        )
    except ValueError as exc:
        raise ChatCurrentPageInvalidError(details={"reason": str(exc)}) from exc


def should_add_new_reading_position(
    *,
    current_pdf: CurrentPdfContext,
    baseline: PdfChatContextBaseline,
    latest_reading_position: CurrentPdfContext | None,
) -> bool:
    current_key = current_pdf_context_key(current_pdf)
    if current_key == empty_current_pdf_context_key():
        return False
    if current_key == baseline_current_pdf_context_key(baseline):
        return False
    return current_key != current_pdf_context_key(latest_reading_position)


def should_preserve_or_add_replay_reading_position(
    *,
    current_pdf: CurrentPdfContext,
    baseline: PdfChatContextBaseline,
) -> bool:
    current_key = current_pdf_context_key(current_pdf)
    if current_key == empty_current_pdf_context_key():
        return False
    return current_key != baseline_current_pdf_context_key(baseline)


CurrentPdfContextKey = tuple[
    str | None,
    str | None,
    tuple[str | None, int | None, int | None, int | None, str | None],
]


def empty_current_pdf_context_key() -> CurrentPdfContextKey:
    return (None, None, current_page_context_key(None))


def baseline_current_pdf_context_key(
    baseline: PdfChatContextBaseline,
) -> CurrentPdfContextKey:
    initial_page = baseline.get("initialCurrentPdfPage")
    document_id = baseline.get("initialCurrentPdfDocumentId")
    if document_id is None and initial_page is not None:
        document_id = initial_page.get("document_id")
    return (
        baseline.get("initialCurrentPdfName"),
        document_id,
        current_page_context_key(initial_page),
    )


def current_pdf_context_key(
    current_pdf: CurrentPdfContext | None,
) -> CurrentPdfContextKey:
    if current_pdf is None:
        return empty_current_pdf_context_key()
    return (
        current_pdf.name,
        current_pdf.document_id,
        current_page_context_key(current_pdf.page),
    )


def current_pdf_from_existing_context(
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
) -> CurrentPdfContext | None:
    human_message_id_text = str(human_message_id)
    for message in messages:
        if generated_context_human_message_id(message) != human_message_id_text:
            continue
        current_pdf = current_pdf_record_from_context_message(message)
        if current_pdf is not None:
            return CurrentPdfContext(
                name=current_pdf.name,
                document_id=current_pdf.document_id,
                page=current_pdf.page,
            )
    return None


def _coerce_current_pdf_page(value: object) -> CurrentPdfPageContext | None:
    if not isinstance(value, dict):
        return None
    document_id = value.get("document_id")
    page_index = value.get("page_index")
    page_number = value.get("page_number")
    if (
        not isinstance(document_id, str)
        or not isinstance(page_index, int)
        or not isinstance(page_number, int)
    ):
        return None
    page: CurrentPdfPageContext = {
        "document_id": document_id,
        "page_index": page_index,
        "page_number": page_number,
    }
    for key in (
        "markdown_start_line",
        "markdown_end_line",
        "mapping_method",
        "confidence",
    ):
        page[key] = value.get(key)
    return page
