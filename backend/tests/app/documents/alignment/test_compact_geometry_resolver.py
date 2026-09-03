from __future__ import annotations

from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
import pytest

from app.documents.alignment.reader import AlignmentUnavailableError
from app.documents.alignment.resolver import resolve_geometry_for_markdown_spans
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION
from tests.alignment_fixtures import alignment_source_fixture
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index


async def test_resolver_loads_one_current_document_alignment_for_multiple_spans(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fixture = alignment_source_fixture("First mapped. Second mapped.")
    line_index = build_pdf_line_index(fixture.source_pdf)
    assert line_index.lines
    markdown = fixture.markdown_text
    generation = uuid4()
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=generation,
            title="Compact alignment",
            original_filename="compact.pdf",
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                ocr_markdown=markdown,
                ocr_blocks_json=fixture.ocr_blocks,
                pdf_line_index_json=line_index.to_payload(),
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
                ocr_revision=4,
            )
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document.id,
                page_index=0,
                alignment_version=1,
                pipeline_generation_id=generation,
                ocr_revision=4,
                alignment_json={
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": len(markdown),
                            "global_pdf_line_index": line_index.lines[
                                0
                            ].global_line_index,
                        }
                    ],
                },
            )
        )
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        resolved = await resolve_geometry_for_markdown_spans(
            document_id,
            ((0, 5), (6, len(markdown))),
            session=session,
        )

    assert len(resolved) == 2
    assert resolved[0].line_regions[0].global_line_index == 0
    assert resolved[0].pdf_regions == resolved[1].pdf_regions


async def test_resolver_rejects_geometry_from_a_different_pinned_ocr_revision(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fixture = alignment_source_fixture("Mapped")
    line_index = build_pdf_line_index(fixture.source_pdf)
    generation = uuid4()
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=generation,
            title="Regenerated OCR",
            original_filename="regenerated.pdf",
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                ocr_markdown="Mapped",
                pdf_line_index_json=line_index.to_payload(),
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
                ocr_revision=2,
            )
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document.id,
                page_index=0,
                alignment_version=1,
                pipeline_generation_id=generation,
                ocr_revision=2,
                alignment_json={"mappings": []},
            )
        )
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError):
            await resolve_geometry_for_markdown_spans(
                document_id,
                ((0, 6),),
                session=session,
                expected_ocr_revision=1,
            )


async def test_resolver_reports_current_but_undrawable_span_as_unavailable(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fixture = alignment_source_fixture("Unmapped")
    line_index = build_pdf_line_index(fixture.source_pdf)
    generation = uuid4()
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=generation,
            title="Undrawable alignment",
            original_filename="undrawable.pdf",
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                ocr_markdown="Unmapped",
                pdf_line_index_json=line_index.to_payload(),
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
                ocr_revision=2,
            )
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document.id,
                page_index=0,
                alignment_version=1,
                pipeline_generation_id=generation,
                ocr_revision=2,
                alignment_json={"mappings": []},
            )
        )
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError):
            await resolve_geometry_for_markdown_spans(
                document_id,
                ((0, 8),),
                session=session,
            )


@pytest.mark.parametrize(
    ("generation_is_current", "row_revision"), [(False, 2), (True, 1)]
)
async def test_resolver_rejects_stale_generation_or_ocr_revision(
    session_factory: async_sessionmaker[AsyncSession],
    generation_is_current: bool,
    row_revision: int,
) -> None:
    fixture = alignment_source_fixture("Mapped")
    line_index = build_pdf_line_index(fixture.source_pdf)
    current_generation = uuid4()
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=current_generation,
            title="Stale alignment",
            original_filename="stale.pdf",
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                ocr_markdown="Mapped",
                pdf_line_index_json=line_index.to_payload(),
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
                ocr_revision=2,
            )
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document.id,
                page_index=0,
                alignment_version=1,
                pipeline_generation_id=(
                    current_generation if generation_is_current else uuid4()
                ),
                ocr_revision=row_revision,
                alignment_json={"mappings": []},
            )
        )
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError) as exc_info:
            await resolve_geometry_for_markdown_spans(
                document_id,
                ((0, 6),),
                session=session,
            )

    assert exc_info.value.details["stale_page_indices"] == [0]
