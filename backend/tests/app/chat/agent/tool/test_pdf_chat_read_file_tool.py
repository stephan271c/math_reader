from __future__ import annotations

import asyncio

import pymupdf
import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.agent.tool.errors import ModelToolInputError
from app.chat.agent.tool.read_file import (
    DOCUMENT_TEXT_UNAVAILABLE_MESSAGE,
    DocumentTextUnavailableError,
    MAX_READ_FILE_LINE_CHARS,
    MAX_READ_FILE_TOTAL_CHARS,
    read_file_impl,
    read_file_with_sources_impl,
)
from app.documents.alignment.reader import AlignmentInvariantError
from app.documents.alignment.resolver import ResolvedMarkdownGeometry
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.documents.regions import AppLineRegion, MAX_CITATION_TARGET_REGIONS
from app.rag.models import DocumentChunk
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLineIndexBuildError,
    build_pdf_line_index,
)
from tests.ocr_source_fixtures import one_page_pdf_with_text


def _pdf_with_page_lines(*pages: tuple[str, ...]) -> bytes:
    document = pymupdf.open()
    try:
        for lines in pages:
            page = document.new_page(width=360, height=400)
            for index, line in enumerate(lines):
                page.insert_text((48, 72 + index * 20), line, fontsize=12)
        return document.tobytes()
    finally:
        document.close()


def _line_span(markdown: str, start_line: int, end_line: int) -> tuple[int, int]:
    lines = markdown.splitlines(keepends=True)
    return (
        sum(len(line) for line in lines[: start_line - 1]),
        sum(len(line) for line in lines[:end_line]),
    )


class _OpenedPdfThatTracksClose:
    def __init__(self, *, close_error: Exception | None = None) -> None:
        self.close_calls = 0
        self.close_error = close_error

    def close(self) -> None:
        self.close_calls += 1
        if self.close_error is not None:
            raise self.close_error


class _DecodedPdfPage:
    rect = pymupdf.Rect(0, 0, 360, 400)

    def __init__(
        self,
        *,
        bbox: object = (10, 20, 100, 40),
        block_number: object = 0,
        line_number: object = 0,
    ) -> None:
        self.bbox = bbox
        self.block_number = block_number
        self.line_number = line_number

    def get_text(self, *_args, **_kwargs) -> dict[str, object]:
        return {
            "blocks": [
                {
                    "type": 0,
                    "number": self.block_number,
                    "lines": [
                        {
                            "number": self.line_number,
                            "bbox": self.bbox,
                            "spans": [
                                {
                                    "text": "Decoded text",
                                    "bbox": self.bbox,
                                }
                            ],
                        }
                    ],
                }
            ]
        }


def test_pdf_line_index_normalizes_page_traversal_failure_and_closes_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )

    def fail_page_traversal(_document):
        raise pymupdf.mupdf.FzErrorFormat("private cyclic page-tree details")

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        fail_page_traversal,
    )

    with pytest.raises(PdfLineIndexBuildError) as exc_info:
        build_pdf_line_index(b"%PDF-openable")

    assert isinstance(exc_info.value.__cause__, pymupdf.mupdf.FzErrorFormat)
    assert document.close_calls == 1


def test_pdf_line_index_normalizes_decoded_geometry_failure_and_closes_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )
    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        lambda _document: iter(
            [(0, _DecodedPdfPage(bbox=["not-a-number", 20, 100, 40]))]
        ),
    )

    with pytest.raises(PdfLineIndexBuildError) as exc_info:
        build_pdf_line_index(b"%PDF-openable")

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert document.close_calls == 1


def test_pdf_line_index_normalizes_decoded_geometry_overflow_and_closes_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )
    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        lambda _document: iter([(0, _DecodedPdfPage(bbox=[10**10_000, 20, 100, 40]))]),
    )

    with pytest.raises(PdfLineIndexBuildError) as exc_info:
        build_pdf_line_index(b"%PDF-openable")

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert isinstance(exc_info.value.__cause__.__cause__, OverflowError)
    assert document.close_calls == 1


def test_pdf_line_index_propagates_internal_geometry_type_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )
    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        lambda _document: iter([(0, _DecodedPdfPage())]),
    )

    def fail_geometry_conversion(*_args, **_kwargs):
        raise TypeError("internal geometry conversion failure")

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.PdfRect.from_bbox",
        fail_geometry_conversion,
    )

    with pytest.raises(TypeError, match="internal geometry conversion failure"):
        build_pdf_line_index(b"%PDF-openable")

    assert document.close_calls == 1


def test_pdf_line_index_normalizes_decoded_numeric_failure_at_conversion_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )
    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        lambda _document: iter([(0, _DecodedPdfPage(block_number=object()))]),
    )

    with pytest.raises(PdfLineIndexBuildError) as exc_info:
        build_pdf_line_index(b"%PDF-openable")

    assert isinstance(exc_info.value.__cause__, TypeError)
    assert document.close_calls == 1


@pytest.mark.parametrize(
    "error_type",
    (ValueError, TypeError, IndexError, OverflowError),
)
def test_pdf_line_index_propagates_builtin_page_index_programming_failures(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )
    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        lambda _document: iter([(0, object())]),
    )

    def fail_page_index(**_kwargs):
        raise error_type("page-index programming failure")

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.build_pdf_page_line_index",
        fail_page_index,
    )

    with pytest.raises(error_type, match="page-index programming failure"):
        build_pdf_line_index(b"%PDF-openable")

    assert document.close_calls == 1


@pytest.mark.parametrize(
    "error_type",
    (ValueError, TypeError, IndexError, OverflowError),
)
def test_pdf_line_index_propagates_builtin_geometry_helper_programming_failures(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )
    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        lambda _document: iter([(0, _DecodedPdfPage())]),
    )

    def fail_geometry(_line, _spans):
        raise error_type("geometry helper programming failure")

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index._line_bbox",
        fail_geometry,
    )

    with pytest.raises(error_type, match="geometry helper programming failure"):
        build_pdf_line_index(b"%PDF-openable")

    assert document.close_calls == 1


def test_pdf_line_index_propagates_text_normalization_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )
    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        lambda _document: iter([(0, _DecodedPdfPage())]),
    )

    def fail_normalization(_text):
        raise ValueError("normalization programming failure")

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.normalize_geometry_match_text",
        fail_normalization,
    )

    with pytest.raises(ValueError, match="normalization programming failure"):
        build_pdf_line_index(b"%PDF-openable")

    assert document.close_calls == 1


def test_pdf_line_index_propagates_page_local_validation_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )
    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        lambda _document: iter([(0, _DecodedPdfPage())]),
    )

    def fail_validation(**_kwargs):
        raise IndexError("page-local validation programming failure")

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index._validate_pdf_line_index_parts",
        fail_validation,
    )

    with pytest.raises(IndexError, match="page-local validation programming failure"):
        build_pdf_line_index(b"%PDF-openable")

    assert document.close_calls == 1


def test_pdf_line_index_propagates_page_index_assertion_and_closes_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )
    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        lambda _document: iter([(0, object())]),
    )

    def fail_page_index(**_kwargs):
        raise AssertionError("page-index invariant failed")

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.build_pdf_page_line_index",
        fail_page_index,
    )

    with pytest.raises(AssertionError, match="page-index invariant failed"):
        build_pdf_line_index(b"%PDF-openable")

    assert document.close_calls == 1


def test_pdf_line_index_propagates_unexpected_application_failure_and_closes_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )

    def fail_page_traversal(_document):
        raise RuntimeError("unexpected application failure")

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        fail_page_traversal,
    )

    with pytest.raises(RuntimeError, match="unexpected application failure"):
        build_pdf_line_index(b"%PDF-openable")

    assert document.close_calls == 1


def test_pdf_line_index_propagates_aggregate_validation_failure_and_closes_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )
    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        lambda _document: iter(()),
    )

    class AggregateInvariantError(ValueError):
        pass

    def reject_aggregate(**_kwargs):
        raise AggregateInvariantError("aggregate invariant failed")

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.PdfLineIndex",
        reject_aggregate,
    )

    with pytest.raises(AggregateInvariantError, match="aggregate invariant failed"):
        build_pdf_line_index(b"%PDF-openable")

    assert document.close_calls == 1


def test_pdf_line_index_preserves_cancellation_and_closes_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _OpenedPdfThatTracksClose(
        close_error=RuntimeError("ordinary close failure")
    )

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )

    def cancel_page_traversal(_document):
        raise asyncio.CancelledError

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        cancel_page_traversal,
    )

    with pytest.raises(asyncio.CancelledError):
        build_pdf_line_index(b"%PDF-openable")

    assert document.close_calls == 1


@pytest.mark.parametrize("control_error", (KeyboardInterrupt, SystemExit))
def test_pdf_line_index_preserves_nonordinary_control_flow_and_closes_document(
    monkeypatch: pytest.MonkeyPatch,
    control_error: type[BaseException],
) -> None:
    document = _OpenedPdfThatTracksClose(
        close_error=RuntimeError("ordinary close failure")
    )

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )

    def stop_page_traversal(_document):
        raise control_error("control flow")

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        stop_page_traversal,
    )

    with pytest.raises(control_error, match="control flow"):
        build_pdf_line_index(b"%PDF-openable")

    assert document.close_calls == 1


def test_pdf_line_index_closes_document_once_on_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document = _OpenedPdfThatTracksClose()

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.pymupdf.open",
        lambda **_kwargs: document,
    )
    monkeypatch.setattr(
        "doc_processing.layout.artifacts.pdf_line_index.iter_pdf_document_pages",
        lambda _document: iter(()),
    )

    line_index = build_pdf_line_index(b"%PDF-openable")

    assert line_index.pages == []
    assert line_index.lines == []
    assert document.close_calls == 1


async def test_read_file_reads_default_window(
    app_factory,
    session_factory,
) -> None:
    markdown = "\n".join(f"Line {index}" for index in range(1, 602))
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf", ocr_markdown=markdown
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
    )

    assert set(result) == {"source", "title", "text", "next_line"}
    assert result["next_line"] == 201
    assert result["text"].splitlines()[0] == "Line 1"
    assert result["text"].splitlines()[-1] == "Line 200"


async def test_read_file_allows_project_document(
    app_factory,
    session_factory,
) -> None:
    project_id, _ = await app_factory.create_project_with_document(title="first.pdf")
    second_document_id = await app_factory.add_project_document(
        project_id,
        title="second.pdf",
        with_ocr=True,
    )
    await app_factory.add_artifact(
        second_document_id, ocr_markdown="Second document markdown."
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(second_document_id),
    )

    assert set(result) == {"source", "title", "text", "next_line"}
    assert result["text"] == "Second document markdown."


async def test_read_file_exposes_one_exact_range_citation_source(
    app_factory,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown = "\n".join(f"Line {index}" for index in range(1, 13))
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf", ocr_markdown=markdown
    )
    expected_span = _line_span(markdown, 4, 8)
    observed_spans: list[tuple[int, int]] = []

    async def resolve_range(
        resolved_id,
        spans,
        *,
        session,
        expected_ocr_revision,
    ):
        del session
        assert resolved_id == document_id
        assert expected_ocr_revision == 1
        observed_spans.extend((span.start, span.end) for span in spans)
        return (
            ResolvedMarkdownGeometry(
                span=spans[0],
                pdf_regions=(),
                line_regions=(
                    AppLineRegion(page_index=1, bbox_2d=(1.0, 2.0, 3.0, 4.0)),
                ),
            ),
        )

    monkeypatch.setattr(
        "app.chat.agent.tool.read_file.resolve_geometry_for_markdown_spans",
        resolve_range,
    )

    result, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        start_line=4,
        limit=5,
    )

    assert set(result) == {"source", "title", "text", "next_line"}
    assert artifact["startLine"] == 4
    assert artifact["endLine"] == 8
    assert observed_spans == [expected_span]
    assert artifact["source"] == {
        "citationId": f"{document_id}:read:4-8",
        "documentId": str(document_id),
        "title": "paper.pdf",
        "startLine": 4,
        "endLine": 8,
        "snippet": markdown[expected_span[0] : expected_span[1]],
        "target": {
            "kind": "lines",
            "regions": [
                {
                    "page_index": 1,
                    "bbox_2d": [1.0, 2.0, 3.0, 4.0],
                }
            ],
        },
    }


async def test_read_file_bounds_exact_range_geometry(
    app_factory,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="large-source-set.pdf",
        ocr_markdown="Only line",
    )

    async def resolve_large_geometry(
        resolved_id,
        spans,
        *,
        session,
        expected_ocr_revision,
    ):
        del session
        assert resolved_id == document_id
        assert expected_ocr_revision == 1
        return (
            ResolvedMarkdownGeometry(
                span=spans[0],
                pdf_regions=(),
                line_regions=tuple(
                    AppLineRegion(
                        page_index=index,
                        bbox_2d=(1.0, 2.0, 3.0, 4.0),
                        global_line_index=index,
                    )
                    for index in range(MAX_CITATION_TARGET_REGIONS + 16)
                ),
            ),
        )

    monkeypatch.setattr(
        "app.chat.agent.tool.read_file.resolve_geometry_for_markdown_spans",
        resolve_large_geometry,
    )

    _, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
    )

    source = artifact["source"]
    assert source is not None
    assert source["target"]["kind"] == "lines"
    assert len(source["target"]["regions"]) == MAX_CITATION_TARGET_REGIONS


async def test_read_file_omits_source_when_alignment_is_unavailable(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf",
        ocr_markdown="Alpha\nBeta",
    )
    result, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
    )

    assert result["text"] == "Alpha\nBeta"
    assert artifact["source"] is None


@pytest.mark.parametrize("alignment_state", ["stale", "undrawable"])
async def test_read_file_omits_source_for_optional_alignment_state(
    app_factory,
    session_factory,
    alignment_state: str,
) -> None:
    (
        project_id,
        document_id,
    ) = await app_factory.create_project_with_alignment_ready_document(
        title=f"{alignment_state}-alignment.pdf",
        markdown_text="Mapped markdown.",
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=1,
                pipeline_generation_id=document.pipeline_generation_id,
                ocr_revision=(
                    artifact.ocr_revision + 1
                    if alignment_state == "stale"
                    else artifact.ocr_revision
                ),
                alignment_json=(
                    {
                        "mappings": [
                            {
                                "markdown_start": 0,
                                "markdown_end": 16,
                                "global_pdf_line_index": 0,
                            }
                        ]
                    }
                    if alignment_state == "stale"
                    else {"mappings": []}
                ),
            )
        )
        await session.commit()

    result, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
    )

    assert result["text"] == "Mapped markdown."
    assert artifact["source"] is None


async def test_read_file_propagates_malformed_current_alignment(
    app_factory,
    session_factory,
) -> None:
    (
        project_id,
        document_id,
    ) = await app_factory.create_project_with_alignment_ready_document(
        title="malformed-alignment.pdf",
        markdown_text="Mapped markdown.",
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=1,
                pipeline_generation_id=document.pipeline_generation_id,
                ocr_revision=artifact.ocr_revision,
                alignment_json={"mappings": [{"markdown_start": "malformed"}]},
            )
        )
        await session.commit()

    with pytest.raises(AlignmentInvariantError):
        await read_file_with_sources_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
        )


async def test_read_file_propagates_unexpected_geometry_failure(
    app_factory,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="geometry-defect.pdf",
        ocr_markdown="Mapped markdown.",
    )
    defect = RuntimeError("unexpected geometry repository failure")

    async def fail(*_args, **_kwargs):
        raise defect

    monkeypatch.setattr(
        "app.chat.agent.tool.read_file.resolve_geometry_for_markdown_spans",
        fail,
    )

    with pytest.raises(RuntimeError) as exc_info:
        await read_file_with_sources_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
        )

    assert exc_info.value is defect


async def test_read_file_honors_source_line_limit_and_preserves_canonical_long_line(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf",
        ocr_markdown="\n".join(
            ["Alpha", "Beta", "x" * (MAX_READ_FILE_LINE_CHARS + 1), "Delta"]
        ),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        start_line=3,
        limit=1,
    )

    lines = result["text"].splitlines()
    assert result["next_line"] == 4
    assert lines == ["x" * (MAX_READ_FILE_LINE_CHARS + 1)]


async def test_read_file_reports_line_limit_truncation(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf", ocr_markdown="\n".join(["Alpha", "Beta", "Gamma"])
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        limit=2,
    )

    assert result["next_line"] == 3
    assert result["text"].splitlines() == ["Alpha", "Beta"]


async def test_read_file_reports_total_char_truncation(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf",
        ocr_markdown="\n".join("x" * 2000 for _ in range(30)),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        limit=30,
    )

    text = result["text"]
    assert len(text) <= MAX_READ_FILE_TOTAL_CHARS
    assert result["next_line"] == 25
    assert len(text.splitlines()) == 24


async def test_read_file_truncates_single_line_that_exceeds_total_char_limit(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf",
        ocr_markdown="\n".join(["x" * (MAX_READ_FILE_TOTAL_CHARS + 1000), "Beta"]),
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        limit=2,
    )

    text = result["text"]
    assert len(text) <= MAX_READ_FILE_TOTAL_CHARS
    assert result["next_line"] == 2
    assert text.startswith("x")
    assert text.endswith("[line truncated to fit total character limit]")


@pytest.mark.parametrize(
    ("start_line", "next_line", "returned_line_count"),
    [(1, 2001, 2000), (2000, None, 102)],
)
async def test_read_file_clamps_limit(
    app_factory,
    session_factory,
    start_line: int,
    next_line: int | None,
    returned_line_count: int,
) -> None:
    markdown = "\n".join(f"Line {index}" for index in range(1, 2102))
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf", ocr_markdown=markdown
    )

    result, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        start_line=start_line,
        limit=9999,
    )

    assert result["next_line"] == next_line
    assert len(result["text"].splitlines()) == returned_line_count
    assert artifact["requestedStartLine"] == start_line
    assert artifact["effectiveLimit"] == 2000


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("start_line", 0, "start_line must be at least 1"),
        ("start_line", -1, "start_line must be at least 1"),
        ("limit", 0, "limit must be greater than or equal to 1"),
        ("limit", -1, "limit must be greater than or equal to 1"),
    ],
)
async def test_read_file_rejects_nonpositive_window_bounds(
    app_factory,
    session_factory,
    field: str,
    value: int,
    message: str,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf", ocr_markdown="Alpha"
    )

    kwargs = {field: value}
    with pytest.raises(ValueError, match=message):
        await read_file_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
            **kwargs,
        )


async def test_read_file_rejects_unlinked_document(
    app_factory,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, document_id = await app_factory.create_project_with_document(title="paper.pdf")
    await app_factory.add_artifact(
        document_id,
        source_pdf=one_page_pdf_with_text("Private raw text"),
    )
    second_project_id = await app_factory.create_project(name="Second")

    def reject_pdf_read(_source_pdf: bytes):
        raise AssertionError("unauthorized source PDF bytes must not be read")

    monkeypatch.setattr(
        "app.chat.agent.tool.read_file.build_pdf_line_index",
        reject_pdf_read,
    )

    with pytest.raises(
        ModelToolInputError,
        match="not linked to the configured project",
    ):
        await read_file_impl(
            session_factory=session_factory,
            project_id=second_project_id,
            document_id=str(document_id),
        )


async def test_read_file_reports_document_text_unavailable_without_any_source(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper.pdf"
    )

    with pytest.raises(
        DocumentTextUnavailableError,
        match="text-unavailable caveat",
    ):
        await read_file_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
        )


async def test_read_file_prefers_ocr_when_pdf_text_is_also_available(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf",
        source_pdf=one_page_pdf_with_text("Raw PDF line"),
        ocr_markdown="Canonical OCR line",
    )

    result = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
    )

    assert result["text"] == "Canonical OCR line"
    assert "content_type" not in result


async def test_read_file_falls_back_to_page_ordered_raw_pdf_lines(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper.pdf"
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=_pdf_with_page_lines(("Page one A", "Page one B"), ("Page two",)),
    )

    result, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        start_line=2,
        limit=2,
    )

    assert result["text"].splitlines() == [
        "Page one B",
        "Page two",
    ]
    assert result["next_line"] is None
    assert artifact == {
        "kind": "project",
        "documentId": str(document_id),
        "title": "paper.pdf",
        "requestedStartLine": 2,
        "effectiveLimit": 2,
        "totalLines": 3,
        "startLine": 2,
        "endLine": 3,
        "truncatedBy": None,
        "source": None,
    }


async def test_later_read_uses_new_ocr_after_raw_pdf_fallback(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper.pdf"
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=_pdf_with_page_lines(("Raw first", "Raw second")),
    )

    first = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        start_line=1,
        limit=1,
    )
    await app_factory.add_artifact(document_id, ocr_markdown="OCR first\nOCR second")
    continued = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        start_line=2,
        limit=1,
    )
    separate_run = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        start_line=2,
        limit=1,
    )

    assert first["text"] == "Raw first"
    assert continued["text"] == "OCR second"
    assert separate_run["text"] == "OCR second"


async def test_raw_pdf_fallback_skips_chunk_overlap_query_and_creates_no_chunks(
    app_factory,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper.pdf"
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=one_page_pdf_with_text("Raw line"),
    )

    async def reject_scalars(*args, **kwargs):
        del args, kwargs
        raise AssertionError("raw fallback must not execute a chunk overlap query")

    monkeypatch.setattr(AsyncSession, "scalars", reject_scalars)
    _result, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
    )
    assert artifact["documentId"] == str(document_id)
    assert artifact["startLine"] == 1
    assert artifact["endLine"] == 1
    assert artifact["source"] is None

    async with session_factory() as session:
        chunk_count = await session.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
        )
    assert chunk_count == 0


@pytest.mark.parametrize(
    "source_pdf",
    [None, b"not a pdf", _pdf_with_page_lines(())],
    ids=["missing", "invalid", "image-only"],
)
async def test_read_file_bounds_missing_or_invalid_pdf_as_unavailable(
    app_factory,
    session_factory,
    source_pdf: bytes | None,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper.pdf"
    )
    if source_pdf is not None:
        await app_factory.add_artifact(document_id, source_pdf=source_pdf)

    with pytest.raises(DocumentTextUnavailableError) as exc_info:
        await read_file_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
        )

    assert str(exc_info.value) == DOCUMENT_TEXT_UNAVAILABLE_MESSAGE
    assert len(str(exc_info.value)) <= 200


async def test_read_file_bounds_page_extraction_failure_as_unavailable(
    app_factory,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="paper.pdf"
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=one_page_pdf_with_text("Raw line"),
    )

    def fail_extraction(_source_pdf: bytes):
        raise PdfLineIndexBuildError("private cyclic page-tree details")

    monkeypatch.setattr(
        "app.chat.agent.tool.read_file.build_pdf_line_index",
        fail_extraction,
    )

    with pytest.raises(DocumentTextUnavailableError) as exc_info:
        await read_file_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
        )

    assert str(exc_info.value) == DOCUMENT_TEXT_UNAVAILABLE_MESSAGE
    assert "cyclic" not in str(exc_info.value)


async def test_read_file_rejects_start_line_beyond_document(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="paper.pdf", ocr_markdown="Alpha\nBeta"
    )

    with pytest.raises(ModelToolInputError, match="2 lines total"):
        await read_file_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
            start_line=3,
        )


async def test_current_content_can_shift_or_invalidate_continuation(
    app_factory,
    session_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="changing.pdf", ocr_markdown="First\nSecond\nThird"
    )
    first = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        limit=1,
    )
    assert first["next_line"] == 2
    await app_factory.add_artifact(
        document_id, ocr_markdown="Inserted\nFirst\nSecond\nThird"
    )
    continued = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        start_line=first["next_line"],
        limit=1,
    )
    assert continued["text"] == "First"
    await app_factory.add_artifact(document_id, ocr_markdown="Only line")
    with pytest.raises(ModelToolInputError, match="restart at 1"):
        await read_file_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
            start_line=continued["next_line"],
        )
    restarted = await read_file_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        start_line=1,
    )
    assert restarted == {
        "source": "project",
        "title": "changing.pdf",
        "text": "Only line",
        "next_line": None,
    }


async def test_shortened_long_line_does_not_claim_full_line_geometry(
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="long.pdf", ocr_markdown="x" * (MAX_READ_FILE_TOTAL_CHARS + 1)
    )

    async def unexpected_geometry(*args, **kwargs):
        raise AssertionError("An omitted line suffix cannot be full-line evidence")

    monkeypatch.setattr(
        "app.chat.agent.tool.read_file.resolve_geometry_for_markdown_spans",
        unexpected_geometry,
    )
    result, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
    )
    assert result["text"].endswith("[line truncated to fit total character limit]")
    assert len(result["text"]) <= MAX_READ_FILE_TOTAL_CHARS
    assert result["next_line"] is None
    assert artifact["source"] is None
