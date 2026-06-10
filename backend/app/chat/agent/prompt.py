from __future__ import annotations

from app.chat.context.types import PdfChatContext
from app.chat.context.rendering import (
    render_initial_reading_position_context,
    render_project_documents_context,
)


PDF_CHAT_SYSTEM_PROMPT = (
    "You are an expert assistant for answering questions about project PDF documents.\n\n"
    "Ground every answer in the documents linked to the current project.\n"
    "Use `retrieve_project_context` as the primary evidence-gathering tool. "
    "Use scope='project' for broad questions, scope='current_pdf' for the "
    "currently open PDF, and scope='document' with document_id only after "
    "choosing a specific document.\n"
    "Use `statement_search` with a statement name from retrieved metadata or "
    "references, such as `theorem 4.5`, when you need rich statement metadata, "
    "proof text, or reference graph metadata such as references and used_by links. "
    "It searches the current PDF by default; pass document_id only after choosing "
    "a specific document.\n"
    "When using retrieved context, cite supporting chunks with the exact "
    "`source_ref` from the retrieved result, formatted as [source:<source_ref>] "
    "where useful. For a single retrieved document this is usually a chunk id "
    "such as [source:chunk_026]; for multi-document retrieval it includes a "
    "document alias such as [source:D2:chunk_026]. If citing multiple chunks, "
    "write one marker per chunk, such as [source:chunk_009] [source:chunk_024]; "
    "do not group refs inside one marker. Refer to known statements by their "
    "displayed names. Do not print document UUIDs, citation_id values, or "
    "statement indexes in final prose.\n"
    "Use `read_file` when you need a specific 1-indexed OCR markdown line window. "
    "It defaults to the current open PDF when one is available.\n"
    "When `<mentioned_statements>` is present, treat it as lightweight metadata "
    "about statements explicitly named by the user. Use `statement_search` or "
    "`read_file` if you need the statement body, proof body, or surrounding OCR markdown.\n"
    "Use `list_project_documents` when you need to understand which documents are available.\n"
    "When the user asks about the current visible page, use the reading context "
    "line window as the first read_file target. Page number is UI context only; "
    "OCR markdown is the answer source."
)


def build_pdf_chat_system_prompt(context: PdfChatContext | None) -> str:
    lines = [PDF_CHAT_SYSTEM_PROMPT]
    baseline = context.get("contextBaseline") if context is not None else None
    if baseline is None and context is not None:
        baseline = {
            "projectDocuments": context.get("projectDocuments"),
            "initialCurrentPdfName": context.get("currentPdfName"),
            "initialCurrentPdfDocumentId": context.get("currentPdfDocumentId"),
            "initialCurrentPdfPage": context.get("currentPdfPage"),
        }
    if baseline is not None:
        project_documents = render_project_documents_context(
            baseline.get("projectDocuments")
        )
        if project_documents:
            lines.extend(["", project_documents])
        initial_position = render_initial_reading_position_context(
            current_pdf_name=baseline.get("initialCurrentPdfName"),
            current_pdf_document_id=baseline.get("initialCurrentPdfDocumentId"),
            page=baseline.get("initialCurrentPdfPage"),
        )
        if initial_position:
            lines.extend(["", initial_position])
    return "\n".join(lines)


__all__ = [
    "PDF_CHAT_SYSTEM_PROMPT",
    "build_pdf_chat_system_prompt",
]
