from __future__ import annotations

from typing import Literal

from app.chat.context.types import PdfChatContext

RetrievalTarget = Literal["project", "current_pdf", "document"]


def resolve_retrieval_document_id(
    context: PdfChatContext | None,
    target: RetrievalTarget | None,
    document_id: str | None,
) -> str | None:
    return _resolve_target_document_id(
        context,
        target,
        document_id,
        tool_name="retrieve_project_context",
    )


def resolve_statement_search_document_id(
    context: PdfChatContext | None,
    document_id: str | None,
) -> str:
    normalized_document_id = _normalize_document_id(document_id)
    if normalized_document_id is not None:
        return normalized_document_id
    try:
        return _resolve_current_pdf_document_id(context)
    except ValueError as exc:
        raise ValueError(
            "statement_search requires a document_id when no current PDF is open. "
            "Provide document_id explicitly or call list_project_documents first."
        ) from exc


def _resolve_target_document_id(
    context: PdfChatContext | None,
    target: RetrievalTarget | None,
    document_id: str | None,
    *,
    tool_name: str,
) -> str | None:
    normalized_document_id = _normalize_document_id(document_id)
    if target is None:
        return normalized_document_id

    if target == "project":
        if normalized_document_id is not None:
            raise ValueError(f"{tool_name} scope='project' cannot include document_id.")
        return None

    if target == "current_pdf":
        if normalized_document_id is not None:
            raise ValueError(
                f"{tool_name} scope='current_pdf' cannot include document_id."
            )
        return _resolve_current_pdf_document_id(context)

    if target == "document":
        if normalized_document_id is None:
            raise ValueError(f"{tool_name} scope='document' requires document_id.")
        return normalized_document_id

    raise ValueError(f"{tool_name} scope must be project, current_pdf, or document.")


def resolve_read_file_document_id(
    context: PdfChatContext | None,
    document_id: str | None,
) -> str:
    normalized_document_id = _normalize_document_id(document_id)
    if normalized_document_id is not None:
        return normalized_document_id
    try:
        return _resolve_current_pdf_document_id(context)
    except ValueError as exc:
        raise ValueError(
            "read_file requires a document_id when no current PDF is open. "
            "Provide document_id explicitly or call list_project_documents first."
        ) from exc


def _resolve_current_pdf_document_id(context: PdfChatContext | None) -> str:
    current_document_id = None
    if context is not None:
        current_document_id = _normalize_document_id(
            context.get("currentPdfDocumentId")
        )
    if current_document_id is not None:
        return current_document_id
    raise ValueError(
        "No current PDF is open. Provide document_id explicitly or call "
        "list_project_documents first."
    )


def _normalize_document_id(document_id: object) -> str | None:
    if isinstance(document_id, str) and document_id.strip():
        return document_id.strip()
    return None
