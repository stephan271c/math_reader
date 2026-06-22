"""Strict alignment shard availability tests."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.documents.alignment.service import (
    AlignmentIndexService,
    AlignmentInvariantError,
    AlignmentUnavailableError,
)
from app.documents.alignment.sources import AlignmentReadSource
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    compute_ocr_markdown_sha256,
)
from tests.app.documents.alignment.factories import (
    current_alignment_page,
    valid_alignment_line_json,
)


async def test_require_current_page_shards_allows_empty_page_indices(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = _selection_read_source(uuid4())

    async with session_factory() as session:
        result = await AlignmentIndexService().require_current_page_shards(
            source=source,
            page_indices=set(),
            session=session,
        )

    assert result == []


async def test_require_current_alignment_index_allows_empty_page_indices(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = _selection_read_source(uuid4())

    async with session_factory() as session:
        result = await AlignmentIndexService().require_current_alignment_index(
            source=source,
            page_indices=set(),
            session=session,
        )

    assert result.lines == ()


def test_require_current_page_shards_source_rejects_not_ready_hashes() -> None:
    with pytest.raises(ValueError, match="ocr_markdown_sha256"):
        AlignmentSourceHashes(
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
            source_pdf_sha256=None,  # type: ignore[arg-type]
        )


async def test_require_current_page_shards_raises_for_missing_pages(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = _selection_read_source(uuid4())

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError) as exc_info:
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


async def test_require_current_alignment_index_raises_for_missing_pages(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = _selection_read_source(uuid4())

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError) as exc_info:
            await AlignmentIndexService().require_current_alignment_index(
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
            file_size=3,
            checksum_sha256="c" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                source_hashes=source.source_hashes,
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError) as exc_info:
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
            file_size=3,
            checksum_sha256="9" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                source_hashes=source.source_hashes,
                alignment_json={
                    "page_index": 0,
                    "lines": [
                        {
                            **valid_alignment_line_json(),
                            "bbox_2d": [0.0, 0.0, 100.0],
                        }
                    ],
                },
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError, match="bbox_2d"):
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
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                source_hashes=stale_hashes,
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError) as exc_info:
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


async def test_require_current_alignment_index_raises_for_stale_pages(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Stale Alignment Index",
            original_filename="stale-alignment-index.pdf",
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
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                source_hashes=stale_hashes,
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError) as exc_info:
            await AlignmentIndexService().require_current_alignment_index(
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
            file_size=3,
            checksum_sha256="e" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = _selection_read_source(document.id)
        page = current_alignment_page(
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


async def test_require_current_alignment_index_returns_typed_current_lines(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Current Alignment Index",
            original_filename="current-alignment-index.pdf",
            file_size=3,
            checksum_sha256="e" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                source_hashes=source.source_hashes,
            )
        )
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().require_current_alignment_index(
            source=source,
            page_indices={0},
            session=session,
        )

    assert len(result.lines) == 1
    line = result.lines[0]
    assert line.page_index == 0
    assert line.global_line_index == 0
    assert line.markdown_fragments[0].markdown_start == 0
    assert line.markdown_fragments[0].markdown_end == 16


async def test_require_current_page_shards_raises_for_malformed_current_page_json(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Corrupt Current Alignment",
            original_filename="corrupt-current-alignment.pdf",
            file_size=3,
            checksum_sha256="f" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                source_hashes=source.source_hashes,
                alignment_json={"lines": [{"page_index": 0}]},
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError):
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0},
                session=session,
            )


async def test_require_current_alignment_index_raises_for_malformed_current_page_json(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Corrupt Current Alignment Index",
            original_filename="corrupt-current-alignment-index.pdf",
            file_size=3,
            checksum_sha256="f" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = _selection_read_source(document.id)
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                source_hashes=source.source_hashes,
                alignment_json={"lines": [{"page_index": 0}]},
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError):
            await AlignmentIndexService().require_current_alignment_index(
                source=source,
                page_indices={0},
                session=session,
            )


async def test_require_current_page_shards_requires_pdf_line_identity_fields(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Incomplete Current Alignment Line",
            original_filename="incomplete-current-alignment-line.pdf",
            file_size=3,
            checksum_sha256="7" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        source = _selection_read_source(document.id)
        line = valid_alignment_line_json()
        del line["global_line_index"]
        session.add(
            current_alignment_page(
                document_id=document.id,
                page_index=0,
                source_hashes=source.source_hashes,
                alignment_json={"lines": [line]},
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError, match="global_line_index"):
            await AlignmentIndexService().require_current_page_shards(
                source=source,
                page_indices={0},
                session=session,
            )


def _selection_read_source(
    document_id: Any,
    *,
    markdown_text: str = "Mapped markdown.",
) -> AlignmentReadSource:
    return AlignmentReadSource(
        document_id=document_id,
        ocr_markdown=markdown_text,
        source_hashes=AlignmentSourceHashes(
            ocr_markdown_sha256=compute_ocr_markdown_sha256(markdown_text),
            ocr_blocks_sha256="b" * 64,
            source_pdf_sha256="c" * 64,
        ),
    )
