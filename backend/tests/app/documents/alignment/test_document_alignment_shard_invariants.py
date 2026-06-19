"""Current selection-alignment shard invariant tests."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.documents.alignment.service import (
    AlignmentIndexService,
    SelectionAlignmentInvariantError,
)
from app.documents.alignment.sources import (
    SelectionAlignmentReadSource,
    selection_alignment_source_from_document,
)
from app.documents.repositories.artifacts import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from doc_processing.selection.source_hashes import AlignmentSourceHashes
from tests.alignment_fixtures import alignment_source_fixture
from tests.app.documents.alignment.factories import (
    current_alignment_page,
    current_alignment_source_hashes,
    valid_alignment_line_json,
)


def _selection_source(
    document_id: Any,
    *,
    source_hashes: AlignmentSourceHashes | None = None,
) -> SelectionAlignmentReadSource:
    return SelectionAlignmentReadSource(
        document_id=document_id,
        ocr_markdown="Mapped markdown.",
        source_hashes=source_hashes or current_alignment_source_hashes(),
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
                "lines": [{**valid_alignment_line_json(), "page_index": True}],
            },
            "page_index",
        ),
        (
            {
                "page_index": 0,
                "lines": [{**valid_alignment_line_json(), "page_index": 1}],
            },
            "must match row page_index",
        ),
        (
            {
                "page_index": 0,
                "lines": [{**valid_alignment_line_json(), "bbox_2d": [0, 0, 1]}],
            },
            "bbox_2d",
        ),
        (
            {
                "page_index": 0,
                "lines": [
                    {
                        **valid_alignment_line_json(),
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
                        for key, value in valid_alignment_line_json().items()
                        if key != "text"
                    }
                ],
            },
            "text or text_excerpt",
        ),
        (
            {
                "page_index": 0,
                "lines": [{**valid_alignment_line_json(), "markdown_fragments": {}}],
            },
            "markdown_fragments must be a list",
        ),
        (
            {
                "page_index": 0,
                "lines": [
                    {**valid_alignment_line_json(), "markdown_fragments": [None]}
                ],
            },
            "fragment 0 must be a mapping",
        ),
        (
            {
                "page_index": 0,
                "lines": [
                    {
                        **valid_alignment_line_json(),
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
                        **valid_alignment_line_json(),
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
                        **valid_alignment_line_json(),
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
            current_alignment_page(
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
            current_alignment_page(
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
            current_alignment_page(
                document_id=document_id,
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
        page = current_alignment_page(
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


async def test_get_current_page_shards_returns_empty_without_alignment_build_or_replace(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_alignment_build_or_replace(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise AssertionError("page shard reads should not build or replace alignment")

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
        title="Missing Shards",
        original_filename="missing-shards.pdf",
        content_type="application/pdf",
        file_size=3,
        checksum_sha256="f" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = DocumentArtifact(
        source_pdf=source_fixture.source_pdf,
        ocr_markdown=source_fixture.markdown_text,
        ocr_blocks_json=source_fixture.ocr_blocks,
    )
    set_artifact_source_hashes(document.artifact)
    source = selection_alignment_source_from_document(document)

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_shards(
            source=source,
            page_indices={0},
            session=session,
        )

    assert result == []
