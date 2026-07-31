import pytest

from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLineIndex,
    build_pdf_line_index,
)
from tests.app.factories import default_ocr_source_pdf


@pytest.fixture(autouse=True)
def _use_readable_pdf_line_index_for_fake_pdf_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> PdfLineIndex:
    """Keep orchestration tests focused while their providers use marker bytes."""

    line_index = build_pdf_line_index(default_ocr_source_pdf())
    monkeypatch.setattr(
        "app.ingestion.ocr.build_pdf_line_index",
        lambda _source_pdf: line_index,
    )
    return line_index
