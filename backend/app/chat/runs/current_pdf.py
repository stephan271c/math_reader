from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.page_context import (
    resolve_current_page_context,
)
from app.chat.context.current_pdf import (
    CurrentPdfContext,
    CurrentPdfContextKey,
    empty_current_pdf_context_key,
)
from app.chat.context.events.reading_position import (
    current_pdf_from_generated_context_record,
)
from app.chat.context.generated_records import (
    GeneratedContextRecord,
)
from app.chat.context.types import CurrentPdfPageContext, PdfChatContextBaseline
from app.chat.exceptions import ChatCurrentPageInvalidError
from app.chat.models import ChatThread
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.chat.schemas import ChatEditRequest, ChatRerunRequest, ChatRunRequest


class ChatCurrentPdfStateInvalidError(RuntimeError):
    """Raised when persisted current-PDF thread metadata is malformed."""


def current_pdf_state_from_thread(thread: ChatThread) -> CurrentPdfContext | None:
    metadata = thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    if "current_pdf_state" not in metadata:
        return None
    current_pdf = CurrentPdfContext.from_metadata(metadata["current_pdf_state"])
    if current_pdf is None:
        raise ChatCurrentPdfStateInvalidError(
            "Persisted current PDF state metadata is invalid."
        )
    return current_pdf


async def resolve_and_persist_current_pdf_for_payload(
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

    if (
        "currentPdfDocumentId" in fields
        and "currentPdfPage" in fields
        and document_id is not None
        and current_page is not None
        and current_page.get("document_id") != document_id
    ):
        raise ChatCurrentPageInvalidError(
            details={
                "reason": (
                    "currentPdfDocumentId does not match currentPdfPage.document_id."
                )
            }
        )

    if current_page is not None:
        if not document_id:
            document_id = current_page["document_id"]
        elif current_page.get("document_id") != document_id:
            current_page = None
    elif "currentPdfDocumentId" in fields and document_id is None:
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
    state = current_pdf.to_metadata()
    if metadata.get("current_pdf_state") == state:
        return
    thread.metadata_json = {**metadata, "current_pdf_state": state}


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


def baseline_current_pdf_context_key(
    baseline: PdfChatContextBaseline,
) -> CurrentPdfContextKey:
    return CurrentPdfContext(
        name=baseline.get("initialCurrentPdfName"),
        document_id=baseline.get("initialCurrentPdfDocumentId"),
        page=baseline.get("initialCurrentPdfPage"),
    ).key()


def current_pdf_context_key(
    current_pdf: CurrentPdfContext | None,
) -> CurrentPdfContextKey:
    if current_pdf is None:
        return empty_current_pdf_context_key()
    return current_pdf.key()


def current_pdf_from_existing_context(
    generated_context_records: Sequence[GeneratedContextRecord],
    human_message_id: UUID,
) -> CurrentPdfContext | None:
    for record in generated_context_records:
        if (
            record.human_message_id != human_message_id
            or record.event != "reading_position"
        ):
            continue
        return current_pdf_from_generated_context_record(record)
    return None
