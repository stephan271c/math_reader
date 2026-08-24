from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from app.chat.context.current_pdf import CurrentPdfContext, CurrentPdfPage
from app.chat.context.types import PdfChatContextBaseline
from app.projects.snapshots import ProjectDocumentSnapshot


def _document() -> ProjectDocumentSnapshot:
    return ProjectDocumentSnapshot(
        id="doc-1",
        title="Paper.pdf",
        status="uploaded",
        pipeline_generation_id="generation-1",
        ocr_revision=0,
    )


def test_pdf_chat_context_baseline_is_an_immutable_invocation_value() -> None:
    document = _document()
    current_pdf = CurrentPdfContext(
        name=document.title,
        document_id=document.id,
        page=CurrentPdfPage(page_index=2, markdown_window=None),
    )
    baseline = PdfChatContextBaseline(
        project_document_snapshots=(document,),
        initial_current_pdf=current_pdf,
    )

    assert baseline.project_document_snapshots == (document,)
    assert baseline.initial_current_pdf is current_pdf
    with pytest.raises(FrozenInstanceError):
        baseline.initial_current_pdf = CurrentPdfContext()  # type: ignore[misc]


def test_pdf_chat_context_baseline_has_no_steady_sql_codec() -> None:
    assert not hasattr(PdfChatContextBaseline, "from_metadata")
    assert not hasattr(PdfChatContextBaseline, "to_metadata")
