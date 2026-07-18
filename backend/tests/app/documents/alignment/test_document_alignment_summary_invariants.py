"""Current page-alignment summary invariant tests."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.documents.alignment.service import (
    AlignmentIndexService,
    AlignmentInvariantError,
)
from app.documents.alignment.sources import (
    PageAlignmentSummaryReadSource,
    page_alignment_summary_read_source_from_document,
)
from app.documents.repositories.artifacts import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from doc_processing.selection.shards import AlignmentPageSummary
from doc_processing.selection.source_hashes import AlignmentSourceHashes
from tests.alignment_fixtures import alignment_source_fixture
from tests.app.documents.alignment.factories import (
    current_alignment_page,
    current_alignment_source_hashes,
)


def _summary_source(
    document_id: Any,
    *,
    source_hashes: AlignmentSourceHashes | None = None,
) -> PageAlignmentSummaryReadSource:
    return PageAlignmentSummaryReadSource(
        document_id=document_id,
        source_hashes=source_hashes or current_alignment_source_hashes(),
    )


async def test_get_current_page_summary_returns_none_without_alignment_build_or_replace(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_alignment_build_or_replace(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise AssertionError("page summary reads should not build or replace alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_from_source",
        fail_alignment_build_or_replace,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "build_or_replace_all_alignment_pages_for_document",
        fail_alignment_build_or_replace,
    )
    source_fixture = alignment_source_fixture("Mapped markdown.")
    document = Document(
        id=uuid4(),
        title="Missing Summary",
        original_filename="missing-summary.pdf",
        file_size=3,
        checksum_sha256="0" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = DocumentArtifact(
        source_pdf=source_fixture.source_pdf,
        ocr_markdown=source_fixture.markdown_text,
        ocr_blocks_json=source_fixture.ocr_blocks,
    )
    set_artifact_source_hashes(document.artifact)
    source = page_alignment_summary_read_source_from_document(document)

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_summary(
            source=source,
            page_index=0,
            session=session,
        )

    assert result is None


async def test_get_current_page_summary_returns_none_for_valid_unmapped_current_row(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Unmapped Summary",
            original_filename="unmapped-summary.pdf",
            file_size=3,
            checksum_sha256="d" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        source = _summary_source(document_id)
        session.add(
            current_alignment_page(
                document_id=document_id,
                source_hashes=source.source_hashes,
                mapped_line_count=0,
                markdown_start_offset=None,
                markdown_end_offset=None,
                markdown_start_line=None,
                markdown_end_line=None,
                confidence=None,
            )
        )
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_summary(
            source=source,
            page_index=0,
            session=session,
        )

    assert result is None


async def test_get_current_page_summary_uses_materialized_columns_without_shard_json(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Summary Ignores Line JSON",
            original_filename="summary-ignores-line-json.pdf",
            file_size=3,
            checksum_sha256="c" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        source = _summary_source(document_id)
        session.add(
            current_alignment_page(
                document_id=document_id,
                source_hashes=source.source_hashes,
                markdown_start_offset=0,
                markdown_end_offset=16,
                markdown_start_line=1,
                markdown_end_line=1,
                confidence="high",
                alignment_json={
                    "lines": [
                        {
                            "page_index": 0,
                            "bbox_2d": [0.0, 0.0, 100.0],
                        }
                    ],
                },
            )
        )
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_summary(
            source=source,
            page_index=0,
            session=session,
        )

    assert result == AlignmentPageSummary(
        page_index=0,
        mapped_line_count=1,
        markdown_start_offset=0,
        markdown_end_offset=16,
        markdown_start_line=1,
        markdown_end_line=1,
        confidence="high",
    )


@pytest.mark.parametrize(
    "summary_fields",
    [
        {"markdown_start_line": 1, "markdown_end_line": None},
        {"markdown_start_offset": 0, "markdown_end_offset": None},
        {"markdown_start_offset": 2, "markdown_end_offset": 2},
        {"markdown_start_offset": 3, "markdown_end_offset": 2},
        {"markdown_start_line": 2, "markdown_end_line": 1},
        {"markdown_start_line": 0, "markdown_end_line": 1},
        {"markdown_start_line": -2, "markdown_end_line": -1},
        {"confidence": None},
        {"confidence": ""},
        {"confidence": "custom"},
        {"confidence": "unavailable"},
    ],
)
async def test_get_current_page_summary_raises_for_corrupt_current_summary(
    session_factory: async_sessionmaker[AsyncSession],
    summary_fields: dict[str, Any],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Corrupt Summary",
            original_filename="corrupt-summary.pdf",
            file_size=3,
            checksum_sha256="e" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        source = _summary_source(document_id)
        defaults = {
            "markdown_start_offset": 0,
            "markdown_end_offset": 16,
            "markdown_start_line": 1,
            "markdown_end_line": 1,
            "confidence": "high",
        }
        defaults.update(summary_fields)
        session.add(
            current_alignment_page(
                document_id=document_id,
                source_hashes=source.source_hashes,
                **defaults,
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError):
            await AlignmentIndexService().get_current_page_summary(
                source=source,
                page_index=0,
                session=session,
            )


@pytest.mark.parametrize("confidence", ["high", "medium"])
async def test_get_current_page_summary_preserves_builder_confidence(
    session_factory: async_sessionmaker[AsyncSession],
    confidence: str,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Mapped Summary",
            original_filename="mapped-summary.pdf",
            file_size=3,
            checksum_sha256="f" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        source = _summary_source(document_id)
        session.add(
            current_alignment_page(
                document_id=document_id,
                source_hashes=source.source_hashes,
                markdown_start_offset=0,
                markdown_end_offset=16,
                markdown_start_line=1,
                markdown_end_line=1,
                confidence=confidence,
            )
        )
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_summary(
            source=source,
            page_index=0,
            session=session,
        )

    assert result == AlignmentPageSummary(
        page_index=0,
        mapped_line_count=1,
        markdown_start_offset=0,
        markdown_end_offset=16,
        markdown_start_line=1,
        markdown_end_line=1,
        confidence=confidence,
    )
