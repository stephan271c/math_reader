"""Strict alignment shard availability tests."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.documents.alignment import (
    AlignmentIndexService,
    SelectionAlignmentInvariantError,
    SelectionAlignmentUnavailableError,
)
from app.documents.alignment_read_source import (
    AlignmentReadSourceOcrNotReadyError,
    SelectionAlignmentReadSource,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage
from doc_processing.selection.alignment import SELECTION_ALIGNMENT_VERSION
from doc_processing.selection.source_hashes import AlignmentSourceHashes


async def test_require_current_page_shards_allows_empty_page_indices(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = SelectionAlignmentReadSource(
        document_id=uuid4(),
        ocr_markdown="",
        source_hashes=AlignmentSourceHashes(
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
            source_pdf_sha256=None,
        ),
    )

    async with session_factory() as session:
        result = await AlignmentIndexService().require_current_page_shards(
            source=source,
            page_indices=set(),
            session=session,
        )

    assert result == []


async def test_require_current_page_shards_requires_ocr_hashes_for_non_empty_read(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = SelectionAlignmentReadSource(
        document_id=uuid4(),
        ocr_markdown="",
        source_hashes=AlignmentSourceHashes(
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
            source_pdf_sha256=None,
        ),
    )

    async with session_factory() as session:
        with pytest.raises(
            AlignmentReadSourceOcrNotReadyError,
            match=(
                "required selection alignment page shard read source "
                "requires OCR source hashes"
            ),
        ):
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0},
                session=session,
            )


async def test_require_current_page_shards_raises_for_missing_pages(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = _selection_read_source(uuid4())

    async with session_factory() as session:
        with pytest.raises(SelectionAlignmentUnavailableError) as exc_info:
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0},
                session=session,
            )

    assert exc_info.value.details == {
        "requested_page_indices": [0],
        "missing_page_indices": [0],
        "stale_page_indices": [],
    }


async def test_require_current_page_shards_raises_for_partial_coverage(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Partial Alignment",
            original_filename="partial-alignment.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="c" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = _selection_read_source(document.id)
        session.add(
            _alignment_page(
                document_id=document.id,
                page_index=0,
                source_hashes=source.source_hashes,
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(SelectionAlignmentUnavailableError) as exc_info:
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0, 1},
                session=session,
            )

    assert exc_info.value.details == {
        "requested_page_indices": [0, 1],
        "missing_page_indices": [1],
        "stale_page_indices": [],
    }


async def test_require_current_page_shards_validates_current_rows_before_partial_miss(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Partial Corrupt Alignment",
            original_filename="partial-corrupt-alignment.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="9" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = _selection_read_source(document.id)
        session.add(
            _alignment_page(
                document_id=document.id,
                page_index=0,
                source_hashes=source.source_hashes,
                alignment_json={
                    "page_index": 0,
                    "lines": [
                        {
                            "global_line_index": 0,
                            "page_index": 0,
                            "block_index": 0,
                            "line_index": 0,
                            "bbox_2d": [0.0, 0.0, 100.0],
                            "text": "Mapped markdown.",
                        }
                    ],
                },
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(SelectionAlignmentInvariantError, match="bbox_2d"):
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0, 1},
                session=session,
            )


async def test_require_current_page_shards_raises_for_stale_pages(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Stale Alignment",
            original_filename="stale-alignment.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="d" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = _selection_read_source(document.id)
        stale_hashes = AlignmentSourceHashes(
            ocr_markdown_sha256="0" * 64,
            ocr_blocks_sha256=source.source_hashes.ocr_blocks_sha256,
            source_pdf_sha256=source.source_hashes.source_pdf_sha256,
        )
        session.add(
            _alignment_page(
                document_id=document.id,
                page_index=0,
                source_hashes=stale_hashes,
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(SelectionAlignmentUnavailableError) as exc_info:
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0},
                session=session,
            )

    assert exc_info.value.details == {
        "requested_page_indices": [0],
        "missing_page_indices": [],
        "stale_page_indices": [0],
    }


async def test_require_current_page_shards_returns_current_page_json(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Current Alignment",
            original_filename="current-alignment.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="e" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = _selection_read_source(document.id)
        page = _alignment_page(
            document_id=document.id,
            page_index=0,
            source_hashes=source.source_hashes,
        )
        session.add(page)
        expected_json = page.alignment_json
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().require_current_page_shards(
            source=source,
            page_indices={0},
            session=session,
        )

    assert result == [expected_json]


async def test_require_current_page_shards_raises_for_malformed_current_page_json(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Corrupt Current Alignment",
            original_filename="corrupt-current-alignment.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="f" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = _selection_read_source(document.id)
        session.add(
            _alignment_page(
                document_id=document.id,
                page_index=0,
                source_hashes=source.source_hashes,
                alignment_json={"lines": [{"page_index": 0}]},
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(SelectionAlignmentInvariantError):
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0},
                session=session,
            )


def _selection_read_source(
    document_id: Any,
    *,
    markdown_text: str = "Mapped markdown.",
) -> SelectionAlignmentReadSource:
    return SelectionAlignmentReadSource(
        document_id=document_id,
        ocr_markdown=markdown_text,
        source_hashes=AlignmentSourceHashes(
            ocr_markdown_sha256="a" * 64,
            ocr_blocks_sha256="b" * 64,
            source_pdf_sha256=None,
        ),
    )


def _alignment_page(
    *,
    document_id: Any,
    page_index: int,
    source_hashes: AlignmentSourceHashes,
    alignment_version: int = SELECTION_ALIGNMENT_VERSION,
    alignment_json: dict[str, Any] | None = None,
) -> DocumentAlignmentPage:
    return DocumentAlignmentPage(
        document_id=document_id,
        page_index=page_index,
        alignment_version=alignment_version,
        source_ocr_markdown_sha256=source_hashes.ocr_markdown_sha256,
        source_ocr_blocks_sha256=source_hashes.ocr_blocks_sha256,
        source_pdf_sha256=source_hashes.source_pdf_sha256,
        pdf_line_count=1,
        mapped_line_count=1,
        markdown_start_offset=0,
        markdown_end_offset=16,
        markdown_start_line=1,
        markdown_end_line=1,
        confidence="high",
        alignment_json=alignment_json
        if alignment_json is not None
        else {
            "source_alignment_version": alignment_version,
            "page_index": page_index,
            "lines": [
                {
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
            ],
        },
    )
