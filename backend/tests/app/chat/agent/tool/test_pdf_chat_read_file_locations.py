"""Explicit locations resolve in the same line space as continuation reads."""

from uuid import uuid4

import pymupdf
import pytest

from app.chat.agent.project_files.backends import (
    DocumentsBackend,
    read_file_at_location,
)
from app.chat.agent.tool.errors import ModelToolInputError, ModelToolUnavailableError
from app.chat.agent.tool.read_file import read_file_with_sources_impl
from app.chat.read_file_location import (
    CurrentReadingLocation,
    DocumentHeadingLocation,
    PdfPageLocation,
)
from app.chat.context.current_pdf import (
    CurrentPdfContext,
    CurrentPdfMarkdownLineWindow,
    CurrentPdfPage,
)
from app.chat.virtual_paths import document_virtual_path
from app.documents.models import DocumentAlignmentPage
from app.documents.repositories.documents import DocumentsRepository
from doc_processing.selection.alignment import ALIGNMENT_VERSION
from tests.app.chat_agent_helpers import _pdf_chat_model_call_context


def _pdf_with_pages(*pages: str) -> bytes:
    document = pymupdf.open()
    try:
        for text in pages:
            page = document.new_page()
            if text:
                page.insert_text((48, 72), text)
        return document.tobytes()
    finally:
        document.close()


async def test_raw_pdf_page_resolves_correct_line_and_continuation(
    app_factory, session_factory, monkeypatch
):
    project_id, document_id = await app_factory.create_project_with_document()
    await app_factory.add_artifact(
        document_id,
        source_pdf=_pdf_with_pages("Front matter", "", "Page three\nContinuation"),
    )
    monkeypatch.setattr(
        "app.chat.agent.project_files.backends._context",
        lambda: _pdf_chat_model_call_context(project_id=str(project_id)),
    )

    path, result = await read_file_at_location(
        session_factory=session_factory,
        file_path=document_virtual_path(document_id),
        location=PdfPageLocation(kind="page", page=3),
        limit=1,
    )

    assert path == document_virtual_path(document_id)
    assert result.file_data["content"] == "Page three"
    assert result.start_line == 2
    assert result.next_offset == 2
    continued = await DocumentsBackend(session_factory).aread(
        path.removeprefix("/documents"),
        offset=result.next_offset,
        limit=1,
    )
    assert continued.file_data["content"] == "Continuation"

    with pytest.raises(ModelToolUnavailableError, match="no readable text"):
        await read_file_at_location(
            session_factory=session_factory,
            file_path=path,
            location=PdfPageLocation(kind="page", page=2),
        )
    with pytest.raises(ModelToolInputError, match="outside"):
        await read_file_at_location(
            session_factory=session_factory,
            file_path=path,
            location=PdfPageLocation(kind="page", page=4),
        )


async def test_current_position_uses_current_page_mapping_and_rejects_another_document(
    app_factory, session_factory, monkeypatch
):
    markdown = (
        "# Introduction\nFront matter\n\n# Chapter 3 Sheaves\nMapped second page\nTail"
    )
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        ocr_markdown=markdown,
        source_pdf=_pdf_with_pages("Front matter", "Mapped second page"),
    )
    async with session_factory() as session:
        source = await DocumentsRepository(session).get_alignment_read_source(
            document_id
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=1,
                alignment_version=ALIGNMENT_VERSION,
                pipeline_generation_id=source.pipeline_generation_id,
                ocr_revision=source.ocr_revision,
                alignment_json={
                    "mappings": [
                        {
                            "markdown_start": markdown.index("Mapped second page"),
                            "markdown_end": markdown.index("Mapped second page")
                            + len("Mapped second page"),
                            "global_pdf_line_index": 1,
                        }
                    ]
                },
            )
        )
        await session.commit()
    context = _pdf_chat_model_call_context(
        project_id=str(project_id),
        current_pdf=CurrentPdfContext(
            document_id=str(document_id),
            page=CurrentPdfPage(
                page_index=1,
                markdown_window=CurrentPdfMarkdownLineWindow(
                    start_line=1, end_line=1, confidence="high"
                ),
            ),
        ),
    )
    monkeypatch.setattr(
        "app.chat.agent.project_files.backends._context", lambda: context
    )
    for file_path, location in (
        (None, CurrentReadingLocation(kind="current")),
        (document_virtual_path(document_id), PdfPageLocation(kind="page", page=2)),
    ):
        path, result = await read_file_at_location(
            session_factory=session_factory,
            file_path=file_path,
            location=location,
            limit=1,
        )
        assert path == document_virtual_path(document_id)
        assert result.file_data["content"] == "Mapped second page"
        assert result.start_line == 5
        assert result.next_offset == 5
    with pytest.raises(ModelToolInputError, match="different document"):
        await read_file_at_location(
            session_factory=session_factory,
            file_path=document_virtual_path(uuid4()),
            location=CurrentReadingLocation(kind="current"),
        )


@pytest.mark.parametrize(
    "location,expected_line,expected_text",
    [
        (
            DocumentHeadingLocation(kind="chapter", heading="3"),
            4,
            "# Chapter 3 Sheaves",
        ),
        (DocumentHeadingLocation(kind="section", heading="3.2"), 6, "## 3.2 Gluing"),
        (
            DocumentHeadingLocation(kind="section", heading="3.2 Gluing"),
            6,
            "## 3.2 Gluing",
        ),
    ],
)
async def test_chapter_and_section_headings_resolve_source_coordinates(
    app_factory, session_factory, location, expected_line, expected_text
):
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        ocr_markdown="# Chapter 1 Basics\nIntroduction\n\n# Chapter 3 Sheaves\nDefinitions\n## 3.2 Gluing\nProof"
    )
    content, artifact = await read_file_with_sources_impl(
        session_factory=session_factory,
        project_id=project_id,
        document_id=str(document_id),
        location=location,
        limit=1,
    )
    assert content["text"] == expected_text
    assert artifact["startLine"] == expected_line
    assert content["next_line"] == expected_line + 1


@pytest.mark.parametrize(
    "markdown,location,reason",
    [
        (
            "Introductory prose",
            DocumentHeadingLocation(kind="chapter", heading="3"),
            "unavailable",
        ),
        (
            "# Chapter 3 First\nFirst\n# Chapter 3 Second\nSecond",
            DocumentHeadingLocation(kind="chapter", heading="3"),
            "ambiguous",
        ),
        (
            "# Heading\nBody",
            PdfPageLocation(kind="page", page=1),
            "no current Markdown mapping",
        ),
    ],
)
async def test_unavailable_locations_do_not_fall_back_to_document_start(
    app_factory, session_factory, markdown, location, reason
):
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        ocr_markdown=markdown
    )
    with pytest.raises(ModelToolUnavailableError, match=reason):
        await read_file_with_sources_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
            location=location,
        )


async def test_location_reads_enforce_project_membership_before_resolution(
    app_factory, session_factory
):
    _, document_id = await app_factory.create_project_with_ocr_document(
        ocr_markdown="# Chapter 3 Private\nPrivate text"
    )
    project_id = await app_factory.create_project()
    with pytest.raises(ModelToolInputError, match="not linked"):
        await read_file_with_sources_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
            location=DocumentHeadingLocation(kind="chapter", heading="3"),
        )


async def test_location_rejects_offset_and_missing_current_position(
    app_factory, session_factory, monkeypatch
):
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        ocr_markdown="# Chapter 3 Sheaves\nDefinitions"
    )
    with pytest.raises(ModelToolInputError, match="not both"):
        await read_file_with_sources_impl(
            session_factory=session_factory,
            project_id=project_id,
            document_id=str(document_id),
            start_line=2,
            location=DocumentHeadingLocation(kind="chapter", heading="3"),
        )
    monkeypatch.setattr(
        "app.chat.agent.project_files.backends._context",
        lambda: _pdf_chat_model_call_context(project_id=str(project_id)),
    )
    with pytest.raises(
        ModelToolUnavailableError, match="reading position is unavailable"
    ):
        await read_file_at_location(
            session_factory=session_factory,
            file_path=None,
            location=CurrentReadingLocation(kind="current"),
        )
