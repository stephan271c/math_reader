"""Current page-alignment summary invariant tests."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.documents.alignment import (
    AlignmentIndexService,
    SelectionAlignmentInvariantError,
)
from app.documents.alignment_read_source import (
    PageAlignmentSummaryReadSource,
    page_alignment_summary_read_source_from_document,
)
from app.documents.artifact_repository import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from doc_processing.selection.alignment import SELECTION_ALIGNMENT_VERSION
from doc_processing.selection.source_hashes import AlignmentSourceHashes


def _current_source_hashes() -> AlignmentSourceHashes:
    return AlignmentSourceHashes(
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256=None,
    )


def _valid_alignment_line(page_index: int = 0) -> dict[str, Any]:
    return {
        "global_line_index": 0,
        "page_index": page_index,
        "block_index": 0,
        "line_index": 0,
        "bbox_2d": [0.0, 0.0, 100.0, 20.0],
        "text": "Mapped markdown.",
        "markdown_fragments": [
            {
                "markdown_offsets": {"start": 0, "end": 16},
                "sentence_indices": [0],
            }
        ],
    }


def _valid_alignment_json(page_index: int = 0) -> dict[str, Any]:
    return {
        "source_alignment_version": SELECTION_ALIGNMENT_VERSION,
        "page_index": page_index,
        "lines": [_valid_alignment_line(page_index)],
    }


def _current_alignment_page(
    *,
    document_id: Any,
    page_index: int = 0,
    source_hashes: AlignmentSourceHashes | None = None,
    markdown_start_offset: int | None = 0,
    markdown_end_offset: int | None = 16,
    markdown_start_line: int | None = 1,
    markdown_end_line: int | None = 1,
    confidence: str | None = "high",
) -> DocumentAlignmentPage:
    source_hashes = source_hashes or _current_source_hashes()
    return DocumentAlignmentPage(
        document_id=document_id,
        page_index=page_index,
        alignment_version=SELECTION_ALIGNMENT_VERSION,
        source_ocr_markdown_sha256=source_hashes.ocr_markdown_sha256,
        source_ocr_blocks_sha256=source_hashes.ocr_blocks_sha256,
        source_pdf_sha256=source_hashes.source_pdf_sha256,
        pdf_line_count=1,
        mapped_line_count=1 if markdown_start_offset is not None else 0,
        markdown_start_offset=markdown_start_offset,
        markdown_end_offset=markdown_end_offset,
        markdown_start_line=markdown_start_line,
        markdown_end_line=markdown_end_line,
        confidence=confidence,
        alignment_json=_valid_alignment_json(page_index),
    )


def _summary_source(
    document_id: Any,
    *,
    source_hashes: AlignmentSourceHashes | None = None,
) -> PageAlignmentSummaryReadSource:
    return PageAlignmentSummaryReadSource(
        document_id=document_id,
        source_hashes=source_hashes or _current_source_hashes(),
    )


async def test_get_current_page_summary_returns_none_without_rebuild(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_rebuild(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise AssertionError("page summary reads should not rebuild alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_all_alignment_pages_from_source",
        fail_rebuild,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_all_alignment_pages_for_document",
        fail_rebuild,
    )
    document = Document(
        id=uuid4(),
        title="Missing Summary",
        original_filename="missing-summary.pdf",
        content_type="application/pdf",
        file_size=3,
        checksum_sha256="0" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = DocumentArtifact(
        source_pdf=b"pdf",
        ocr_markdown="Mapped markdown.",
        ocr_blocks_json=[],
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
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="d" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        source = _summary_source(document_id)
        session.add(
            _current_alignment_page(
                document_id=document_id,
                source_hashes=source.source_hashes,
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


@pytest.mark.parametrize(
    "summary_fields",
    [
        {"markdown_start_line": 1, "markdown_end_line": None},
        {"markdown_start_offset": 0, "markdown_end_offset": None},
        {"markdown_start_offset": 2, "markdown_end_offset": 2},
        {"markdown_start_offset": 3, "markdown_end_offset": 2},
        {"markdown_start_line": 2, "markdown_end_line": 1},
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
            content_type="application/pdf",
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
            _current_alignment_page(
                document_id=document_id,
                source_hashes=source.source_hashes,
                **defaults,
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(SelectionAlignmentInvariantError):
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
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="f" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        source = _summary_source(document_id)
        session.add(
            _current_alignment_page(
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

    assert result == {
        "page_index": 0,
        "markdown_start_offset": 0,
        "markdown_end_offset": 16,
        "markdown_start_line": 1,
        "markdown_end_line": 1,
        "confidence": confidence,
    }
