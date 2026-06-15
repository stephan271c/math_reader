"""Current selection-alignment shard invariant tests."""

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
    SelectionAlignmentReadSource,
    selection_alignment_read_source_from_document,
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
    alignment_json: Any | None = None,
    alignment_version: int = SELECTION_ALIGNMENT_VERSION,
) -> DocumentAlignmentPage:
    source_hashes = source_hashes or _current_source_hashes()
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
        alignment_json=(
            _valid_alignment_json(page_index)
            if alignment_json is None
            else alignment_json
        ),
    )


def _selection_source(
    document_id: Any,
    *,
    source_hashes: AlignmentSourceHashes | None = None,
) -> SelectionAlignmentReadSource:
    return SelectionAlignmentReadSource(
        document_id=document_id,
        ocr_markdown="Mapped markdown.",
        source_hashes=source_hashes or _current_source_hashes(),
    )


@pytest.mark.parametrize(
    ("alignment_json", "match"),
    [
        ([], "must be a mapping"),
        ({}, "lines must be a list"),
        ({"lines": {}}, "lines must be a list"),
        ({"page_index": True, "lines": []}, "alignment_json.page_index"),
        ({"page_index": 1, "lines": []}, "must match row page_index"),
        ({"page_index": 0, "lines": [None]}, "line 0 must be a mapping"),
        (
            {
                "page_index": 0,
                "lines": [{**_valid_alignment_line(), "page_index": True}],
            },
            "page_index",
        ),
        (
            {
                "page_index": 0,
                "lines": [{**_valid_alignment_line(), "page_index": 1}],
            },
            "must match row page_index",
        ),
        (
            {
                "page_index": 0,
                "lines": [{**_valid_alignment_line(), "bbox_2d": [0, 0, 1]}],
            },
            "bbox_2d",
        ),
        (
            {
                "page_index": 0,
                "lines": [
                    {
                        **_valid_alignment_line(),
                        "bbox_2d": [0, 0, float("inf"), 1],
                    }
                ],
            },
            "bbox_2d",
        ),
        (
            {
                "page_index": 0,
                "lines": [
                    {
                        key: value
                        for key, value in _valid_alignment_line().items()
                        if key != "text"
                    }
                ],
            },
            "text or text_excerpt",
        ),
        (
            {
                "page_index": 0,
                "lines": [{**_valid_alignment_line(), "markdown_fragments": {}}],
            },
            "markdown_fragments must be a list",
        ),
        (
            {
                "page_index": 0,
                "lines": [{**_valid_alignment_line(), "markdown_fragments": [None]}],
            },
            "fragment 0 must be a mapping",
        ),
        (
            {
                "page_index": 0,
                "lines": [
                    {
                        **_valid_alignment_line(),
                        "markdown_fragments": [{"markdown_offsets": {"start": 0}}],
                    }
                ],
            },
            "integer start and end",
        ),
        (
            {
                "page_index": 0,
                "lines": [
                    {
                        **_valid_alignment_line(),
                        "markdown_fragments": [
                            {"markdown_offsets": {"start": 2, "end": 2}}
                        ],
                    }
                ],
            },
            "start < end",
        ),
        (
            {
                "page_index": 0,
                "lines": [
                    {
                        **_valid_alignment_line(),
                        "markdown_fragments": [
                            {
                                "markdown_offsets": {"start": 0, "end": 1},
                                "sentence_indices": [True],
                            }
                        ],
                    }
                ],
            },
            "sentence_indices",
        ),
    ],
)
async def test_get_current_page_shards_raises_for_malformed_current_shards(
    session_factory: async_sessionmaker[AsyncSession],
    alignment_json: Any,
    match: str,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Malformed Alignment",
            original_filename="malformed-alignment.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="a" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        source = _selection_source(document_id)
        session.add(
            _current_alignment_page(
                document_id=document_id,
                source_hashes=source.source_hashes,
                alignment_json=alignment_json,
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(SelectionAlignmentInvariantError, match=match):
            await AlignmentIndexService().get_current_page_shards(
                source=source,
                page_indices={0},
                session=session,
            )


async def test_get_current_page_shards_does_not_validate_stale_malformed_shard(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Stale Malformed Alignment",
            original_filename="stale-malformed-alignment.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="b" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        source = _selection_source(document_id)
        session.add(
            _current_alignment_page(
                document_id=document_id,
                source_hashes=source.source_hashes,
                alignment_version=0,
                alignment_json=[],
            )
        )
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_shards(
            source=source,
            page_indices={0},
            session=session,
        )

    assert result == []


async def test_get_current_page_shards_validates_current_rows_before_partial_miss(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Partial Corrupt Alignment",
            original_filename="partial-corrupt-alignment.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="f" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        source = _selection_source(document_id)
        session.add(
            _current_alignment_page(
                document_id=document_id,
                source_hashes=source.source_hashes,
                alignment_json={
                    "page_index": 0,
                    "lines": [
                        {
                            **_valid_alignment_line(),
                            "bbox_2d": [0.0, 0.0, 100.0],
                        }
                    ],
                },
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(SelectionAlignmentInvariantError, match="bbox_2d"):
            await AlignmentIndexService().get_current_page_shards(
                source=source,
                page_indices={0, 1},
                session=session,
            )


async def test_get_current_page_shards_returns_valid_current_shard_unchanged(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Valid Alignment",
            original_filename="valid-alignment.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="c" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        source = _selection_source(document_id)
        page = _current_alignment_page(
            document_id=document_id,
            source_hashes=source.source_hashes,
        )
        session.add(page)
        expected_json = page.alignment_json
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_shards(
            source=source,
            page_indices={0},
            session=session,
        )

    assert result == [expected_json]


async def test_get_current_page_shards_returns_empty_without_rebuild(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_rebuild(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise AssertionError("page shard reads should not rebuild alignment")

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
        title="Missing Shards",
        original_filename="missing-shards.pdf",
        content_type="application/pdf",
        file_size=3,
        checksum_sha256="f" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = DocumentArtifact(
        source_pdf=b"pdf",
        ocr_markdown="Mapped markdown.",
        ocr_blocks_json=[],
    )
    set_artifact_source_hashes(document.artifact)
    source = selection_alignment_read_source_from_document(document)

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_shards(
            source=source,
            page_indices={0},
            session=session,
        )

    assert result == []
