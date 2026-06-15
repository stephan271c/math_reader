"""Alignment index service tests.

Scenario map:
- page shard production lifecycle;
- source-hash currentness/rebuild ownership remains in AlignmentIndexService.
"""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import inspect, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.documents.alignment as document_alignment_module
from app.documents.alignment import (
    AlignmentIndexService,
    SelectionAlignmentInvariantError,
)
from app.documents.alignment_read_source import (
    AlignmentRebuildSource,
    AlignmentReadSourceInvariantError,
    AlignmentReadSourceOcrNotReadyError,
    PageAlignmentSummaryReadSource,
    SelectionAlignmentReadSource,
    page_alignment_summary_read_source_from_document,
    selection_alignment_read_source_from_document,
)
from app.documents.artifact_repository import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.documents.repository import DocumentsRepository
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_VERSION,
    SelectionAlignmentPageShard,
)
from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    AlignmentSourceSnapshot,
    build_alignment_source_hashes,
)


async def _assert_single_current_alignment_page(
    *,
    session: AsyncSession,
    document_id: Any,
    markdown_text: str,
    source_hashes: AlignmentSourceHashes,
) -> DocumentAlignmentPage:
    pages = list(
        (
            await session.scalars(
                select(DocumentAlignmentPage)
                .where(DocumentAlignmentPage.document_id == document_id)
                .order_by(DocumentAlignmentPage.page_index.asc())
            )
        ).all()
    )
    assert len(pages) == 1
    page = pages[0]
    assert page.page_index == 0
    assert page.source_ocr_markdown_sha256 == source_hashes.ocr_markdown_sha256
    assert page.source_ocr_blocks_sha256 == source_hashes.ocr_blocks_sha256
    assert page.source_pdf_sha256 == source_hashes.source_pdf_sha256
    assert page.alignment_json["source_hashes"] == source_hashes.as_alignment_json()

    read_source = SelectionAlignmentReadSource(
        document_id=document_id,
        ocr_markdown=markdown_text,
        source_hashes=source_hashes,
    )
    assert await AlignmentIndexService().get_current_page_shards(
        source=read_source,
        page_indices={0},
        session=session,
    ) == [page.alignment_json]

    mismatched_hashes = AlignmentSourceHashes(
        ocr_markdown_sha256=source_hashes.ocr_markdown_sha256,
        ocr_blocks_sha256="0" * 64,
        source_pdf_sha256=source_hashes.source_pdf_sha256,
    )
    assert (
        await AlignmentIndexService().get_current_page_shards(
            source=SelectionAlignmentReadSource(
                document_id=document_id,
                ocr_markdown=markdown_text,
                source_hashes=mismatched_hashes,
            ),
            page_indices={0},
            session=session,
        )
        == []
    )
    return page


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
        alignment_version=alignment_version,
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


def _summary_source(
    document_id: Any,
    *,
    source_hashes: AlignmentSourceHashes | None = None,
) -> PageAlignmentSummaryReadSource:
    return PageAlignmentSummaryReadSource(
        document_id=document_id,
        source_hashes=source_hashes or _current_source_hashes(),
    )


async def test_get_current_page_shards_allows_empty_page_indices_without_artifact(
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
        result = await AlignmentIndexService().get_current_page_shards(
            source=source,
            page_indices=set(),
            session=session,
        )

    assert result == []


async def test_get_current_page_shards_requires_ocr_hashes_for_non_empty_read(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = _selection_source(
        uuid4(),
        source_hashes=AlignmentSourceHashes(
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
            source_pdf_sha256=None,
        ),
    )

    async with session_factory() as session:
        with pytest.raises(AlignmentReadSourceOcrNotReadyError):
            await AlignmentIndexService().get_current_page_shards(
                source=source,
                page_indices={0},
                session=session,
            )


async def test_get_current_page_summary_requires_ocr_hashes(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = _summary_source(
        uuid4(),
        source_hashes=AlignmentSourceHashes(
            ocr_markdown_sha256=None,
            ocr_blocks_sha256=None,
            source_pdf_sha256=None,
        ),
    )

    async with session_factory() as session:
        with pytest.raises(AlignmentReadSourceOcrNotReadyError):
            await AlignmentIndexService().get_current_page_summary(
                source=source,
                page_index=0,
                session=session,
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


def test_selection_read_source_rejects_raw_source_hash_dict() -> None:
    with pytest.raises(TypeError, match="AlignmentSourceHashes"):
        SelectionAlignmentReadSource(
            document_id=uuid4(),
            ocr_markdown="Mapped markdown.",
            source_hashes={  # type: ignore[arg-type]
                "ocr_markdown_sha256": "a" * 64,
                "ocr_blocks_sha256": "b" * 64,
                "source_pdf_sha256": None,
            },
        )


def test_page_summary_read_source_rejects_raw_source_hash_dict() -> None:
    with pytest.raises(TypeError, match="AlignmentSourceHashes"):
        PageAlignmentSummaryReadSource(
            document_id=uuid4(),
            source_hashes={  # type: ignore[arg-type]
                "ocr_markdown_sha256": "a" * 64,
                "ocr_blocks_sha256": "b" * 64,
                "source_pdf_sha256": None,
            },
        )


def test_alignment_page_shard_rejects_raw_source_hash_dict() -> None:
    with pytest.raises(TypeError, match="AlignmentSourceHashes"):
        SelectionAlignmentPageShard(
            page_index=0,
            alignment_json={},
            source_hashes={  # type: ignore[arg-type]
                "ocr_markdown_sha256": "a" * 64,
                "ocr_blocks_sha256": "b" * 64,
                "source_pdf_sha256": None,
            },
            pdf_line_count=0,
            mapped_line_count=0,
            markdown_start_offset=None,
            markdown_end_offset=None,
            markdown_start_line=None,
            markdown_end_line=None,
            confidence=None,
        )


def _test_alignment_shard(
    *,
    source_hashes: AlignmentSourceHashes,
) -> SelectionAlignmentPageShard:
    return SelectionAlignmentPageShard(
        page_index=0,
        alignment_json={
            "source_alignment_version": SELECTION_ALIGNMENT_VERSION,
            "source_hashes": source_hashes.as_alignment_json(),
        },
        source_hashes=source_hashes,
        pdf_line_count=0,
        mapped_line_count=0,
        markdown_start_offset=None,
        markdown_end_offset=None,
        markdown_start_line=None,
        markdown_end_line=None,
        confidence=None,
    )


def test_selection_read_source_requires_loaded_artifact() -> None:
    document = Document(
        id=uuid4(),
        title="Missing Artifact",
        original_filename="missing-artifact.pdf",
        content_type="application/pdf",
        file_size=3,
        checksum_sha256="b" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = None

    with pytest.raises(AlignmentReadSourceOcrNotReadyError):
        selection_alignment_read_source_from_document(document)


@pytest.mark.parametrize("ocr_markdown", [None, 123, "", " \n\t"])
def test_selection_read_source_requires_ocr_markdown(ocr_markdown: object) -> None:
    document = Document(
        id=uuid4(),
        title="Missing OCR Markdown",
        original_filename="missing-ocr-markdown.pdf",
        content_type="application/pdf",
        file_size=3,
        checksum_sha256="d" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = DocumentArtifact(
        source_pdf=b"pdf",
        ocr_markdown=ocr_markdown,  # type: ignore[arg-type]
        ocr_blocks_json=[],
        ocr_markdown_sha256=None,
        ocr_blocks_sha256="0" * 64,
        source_pdf_sha256="1" * 64,
    )

    with pytest.raises(AlignmentReadSourceOcrNotReadyError):
        selection_alignment_read_source_from_document(document)


def test_page_summary_read_source_requires_loaded_artifact() -> None:
    document = Document(
        id=uuid4(),
        title="Missing Artifact",
        original_filename="missing-artifact.pdf",
        content_type="application/pdf",
        file_size=3,
        checksum_sha256="e" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = None

    with pytest.raises(AlignmentReadSourceOcrNotReadyError):
        page_alignment_summary_read_source_from_document(document)


async def test_read_source_requires_artifact_relationship_loaded_without_lazy_load(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Unloaded Artifact",
            original_filename="unloaded-artifact.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="2" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        session.add(
            DocumentArtifact(
                document_id=document_id,
                ocr_markdown="Mapped markdown.",
                ocr_markdown_sha256="3" * 64,
                ocr_blocks_sha256="4" * 64,
                source_pdf_sha256=None,
            )
        )
        await session.commit()

    async with session_factory() as session:
        document = await DocumentsRepository(session).get_basic(document_id)
        assert document is not None
        assert "artifact" in inspect(document).unloaded

        with pytest.raises(AlignmentReadSourceInvariantError):
            selection_alignment_read_source_from_document(document)

        assert "artifact" in inspect(document).unloaded


async def test_read_source_requires_hash_fields_loaded_without_lazy_load(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Unloaded Hashes",
            original_filename="unloaded-hashes.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="5" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=b"pdf",
            ocr_markdown="Mapped markdown.",
            ocr_blocks_json=[],
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        document = await DocumentsRepository(session).get(document_id)
        assert document is not None
        assert document.artifact is not None
        # Public repository loaders intentionally return complete read shapes.
        # Expire one field to exercise extractor fail-fast behavior for a broken
        # ORM shape without reintroducing the generic artifact-field loader in tests.
        session.expire(document.artifact, ["ocr_markdown_sha256"])
        assert "ocr_markdown_sha256" in inspect(document.artifact).unloaded

        with pytest.raises(AlignmentReadSourceInvariantError):
            selection_alignment_read_source_from_document(document)

        assert "ocr_markdown_sha256" in inspect(document.artifact).unloaded


def test_selection_read_source_copies_explicit_source_hashes() -> None:
    document = Document(
        id=uuid4(),
        title="Loaded Artifact",
        original_filename="loaded-artifact.pdf",
        content_type="application/pdf",
        file_size=3,
        checksum_sha256="6" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = DocumentArtifact(
        ocr_markdown="Mapped markdown.",
        ocr_markdown_sha256="7" * 64,
        ocr_blocks_sha256="8" * 64,
        source_pdf_sha256=None,
    )

    source = selection_alignment_read_source_from_document(document)

    assert source.document_id == document.id
    assert source.ocr_markdown == "Mapped markdown."
    assert source.source_hashes.as_alignment_json() == {
        "ocr_markdown_sha256": "7" * 64,
        "ocr_blocks_sha256": "8" * 64,
        "source_pdf_sha256": None,
    }


@pytest.mark.parametrize(
    "missing_hash_field", ["ocr_markdown_sha256", "ocr_blocks_sha256"]
)
def test_read_sources_require_ocr_currentness_hashes(
    missing_hash_field: str,
) -> None:
    document = Document(
        id=uuid4(),
        title="Missing Source Hash",
        original_filename="missing-source-hash.pdf",
        content_type="application/pdf",
        file_size=3,
        checksum_sha256="9" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = DocumentArtifact(
        ocr_markdown="Mapped markdown.",
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256=None,
    )
    setattr(document.artifact, missing_hash_field, None)

    with pytest.raises(AlignmentReadSourceOcrNotReadyError):
        selection_alignment_read_source_from_document(document)

    with pytest.raises(AlignmentReadSourceOcrNotReadyError):
        page_alignment_summary_read_source_from_document(document)


async def test_repository_selection_read_source_returns_none_for_missing_document(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        source = await DocumentsRepository(session).get_selection_alignment_read_source(
            uuid4()
        )

    assert source is None


async def test_repository_selection_read_source_returns_loaded_dto(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Selection Source",
            original_filename="selection-source.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="a" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=b"pdf",
            ocr_markdown="Mapped markdown.",
            ocr_blocks_json=[],
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        document_id = document.id
        expected_hashes = {
            "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
            "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
            "source_pdf_sha256": artifact.source_pdf_sha256,
        }
        await session.commit()

    async with session_factory() as session:
        source = await DocumentsRepository(session).get_selection_alignment_read_source(
            document_id
        )

    assert source is not None
    assert source.document_id == document_id
    assert source.ocr_markdown == "Mapped markdown."
    assert source.source_hashes.as_alignment_json() == expected_hashes


async def test_repository_selection_read_source_raises_for_missing_artifact(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="No Artifact",
            original_filename="no-artifact.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="b" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentReadSourceOcrNotReadyError):
            await DocumentsRepository(session).get_selection_alignment_read_source(
                document_id
            )


async def test_repository_selection_read_source_raises_for_missing_ocr_markdown(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Missing OCR Markdown",
            original_filename="missing-ocr-markdown.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="c" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                source_pdf=b"pdf",
                ocr_markdown=None,
                ocr_blocks_json=[],
                ocr_markdown_sha256=None,
                ocr_blocks_sha256="d" * 64,
                source_pdf_sha256=None,
            )
        )
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentReadSourceOcrNotReadyError):
            await DocumentsRepository(session).get_selection_alignment_read_source(
                document_id
            )


async def test_repository_alignment_rebuild_source_returns_none_for_missing_document(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        source = await DocumentsRepository(session).get_alignment_rebuild_source(
            uuid4()
        )

    assert source is None


async def test_repository_alignment_rebuild_source_returns_loaded_dto(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    blocks = []
    async with session_factory() as session:
        document = Document(
            title="Rebuild Source",
            original_filename="rebuild-source.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="d" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                source_pdf=b"pdf",
                ocr_markdown="Mapped markdown.",
                ocr_blocks_json=blocks,
            )
        )
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        source = await DocumentsRepository(session).get_alignment_rebuild_source(
            document_id
        )

    assert source == AlignmentRebuildSource(
        document_id=document_id,
        source=AlignmentSourceSnapshot(
            markdown_text="Mapped markdown.",
            ocr_blocks=blocks,
            source_pdf=b"pdf",
        ),
    )


@pytest.mark.parametrize(
    ("ocr_markdown", "ocr_blocks_json"),
    [
        (None, []),
        ("", []),
        ("Mapped markdown.", None),
    ],
)
async def test_repository_alignment_rebuild_source_raises_without_ocr_source(
    session_factory: async_sessionmaker[AsyncSession],
    ocr_markdown: str | None,
    ocr_blocks_json: object | None,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Incomplete Rebuild Source",
            original_filename="incomplete-rebuild-source.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="1" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                source_pdf=b"pdf",
                ocr_markdown=ocr_markdown,
                ocr_blocks_json=ocr_blocks_json,  # type: ignore[arg-type]
            )
        )
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentReadSourceOcrNotReadyError):
            await DocumentsRepository(session).get_alignment_rebuild_source(document_id)


async def test_repository_alignment_rebuild_source_raises_for_missing_artifact(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="No Rebuild Artifact",
            original_filename="no-rebuild-artifact.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="2" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentReadSourceOcrNotReadyError):
            await DocumentsRepository(session).get_alignment_rebuild_source(document_id)


async def test_repository_page_summary_read_source_returns_none_for_missing_document(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        source = await DocumentsRepository(
            session
        ).get_page_alignment_summary_read_source(uuid4())

    assert source is None


async def test_repository_page_summary_read_source_returns_loaded_hashes(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Page Summary Source",
            original_filename="page-summary-source.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="e" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=b"pdf",
            ocr_markdown="Mapped markdown.",
            ocr_blocks_json=[],
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        document_id = document.id
        expected_hashes = {
            "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
            "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
            "source_pdf_sha256": artifact.source_pdf_sha256,
        }
        await session.commit()

    async with session_factory() as session:
        source = await DocumentsRepository(
            session
        ).get_page_alignment_summary_read_source(document_id)

    assert source is not None
    assert source.document_id == document_id
    assert source.source_hashes.as_alignment_json() == expected_hashes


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


async def test_get_current_page_summary_preserves_stored_confidence(
    session_factory: async_sessionmaker[AsyncSession],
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
                confidence="custom",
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
        "confidence": "custom",
    }


async def test_rebuild_all_alignment_pages_from_source_replaces_stale_pages(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    markdown_text = "Mapped markdown."
    ocr_blocks: OcrBlocksPayload = [[]]
    source_hashes = build_alignment_source_hashes(
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=None,
    )
    async with session_factory() as session:
        document = Document(
            title="Source Rebuild",
            original_filename="source-rebuild.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="1" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=99,
                alignment_version=0,
                source_ocr_markdown_sha256="a" * 64,
                source_ocr_blocks_sha256="b" * 64,
                source_pdf_sha256="c" * 64,
                pdf_line_count=1,
                mapped_line_count=0,
                alignment_json={"stale": True},
            )
        )
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().rebuild_all_alignment_pages_from_source(
            source=AlignmentRebuildSource(
                document_id=document_id,
                source=AlignmentSourceSnapshot(
                    markdown_text=markdown_text,
                    ocr_blocks=ocr_blocks,
                    source_pdf=None,
                ),
            ),
            session=session,
            commit_on_rebuild=False,
        )

        assert result.rebuilt is True
        assert session.in_transaction()
        page = await _assert_single_current_alignment_page(
            session=session,
            document_id=document_id,
            markdown_text=markdown_text,
            source_hashes=source_hashes,
        )
        assert page.alignment_json["document_id"] == str(document_id)
        assert page.alignment_json.get("stale") is None
        await session.commit()

    async with session_factory() as session:
        await _assert_single_current_alignment_page(
            session=session,
            document_id=document_id,
            markdown_text=markdown_text,
            source_hashes=source_hashes,
        )


async def test_rebuild_all_alignment_pages_for_document_uses_loaded_source(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    markdown_text = "Wrapper markdown."
    ocr_blocks: OcrBlocksPayload = [[]]
    source_hashes = build_alignment_source_hashes(
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=None,
    )
    async with session_factory() as session:
        document = Document(
            title="Wrapper Rebuild",
            original_filename="wrapper-rebuild.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="2" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=None,
                ocr_markdown=markdown_text,
                ocr_blocks_json=ocr_blocks,
                ocr_markdown_sha256="a" * 64,
                ocr_blocks_sha256="b" * 64,
                source_pdf_sha256="c" * 64,
            )
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=99,
                alignment_version=0,
                source_ocr_markdown_sha256="a" * 64,
                source_ocr_blocks_sha256="b" * 64,
                source_pdf_sha256="c" * 64,
                pdf_line_count=1,
                mapped_line_count=0,
                alignment_json={"stale": True},
            )
        )
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().rebuild_all_alignment_pages_for_document(
            document_id=document_id,
            session=session,
        )

    assert result.rebuilt is True

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.ocr_markdown_sha256 == source_hashes.ocr_markdown_sha256
        assert artifact.ocr_blocks_sha256 == source_hashes.ocr_blocks_sha256
        assert artifact.source_pdf_sha256 == source_hashes.source_pdf_sha256
        await _assert_single_current_alignment_page(
            session=session,
            document_id=document_id,
            markdown_text=markdown_text,
            source_hashes=source_hashes,
        )


async def test_rebuild_all_alignment_pages_for_document_rolls_back_artifact_hash_update_failure(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown_text = "Wrapper markdown."
    ocr_blocks: OcrBlocksPayload = [[]]
    async with session_factory() as session:
        document = Document(
            title="Artifact Hash Failure",
            original_filename="artifact-hash-failure.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="4" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=None,
                ocr_markdown=markdown_text,
                ocr_blocks_json=ocr_blocks,
                ocr_markdown_sha256="a" * 64,
                ocr_blocks_sha256="b" * 64,
                source_pdf_sha256="c" * 64,
            )
        )
        await session.commit()

    events: list[str] = []
    original_rollback = AsyncSession.rollback

    async def fail_update_artifact_source_hashes(self, **kwargs: Any) -> None:
        del self, kwargs
        events.append("update")
        raise RuntimeError("hash flush broke")

    async def record_rollback(self) -> None:
        events.append("rollback")
        await original_rollback(self)

    monkeypatch.setattr(
        document_alignment_module.DocumentArtifactRepository,
        "update_artifact_source_hashes",
        fail_update_artifact_source_hashes,
    )
    monkeypatch.setattr(AsyncSession, "rollback", record_rollback)

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="hash flush broke"):
            await AlignmentIndexService().rebuild_all_alignment_pages_for_document(
                document_id=document_id,
                session=session,
            )

    assert events == ["update", "rollback"]


async def test_rebuild_all_alignment_pages_from_source_raises_for_invalid_source(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        with pytest.raises(AlignmentReadSourceOcrNotReadyError):
            await AlignmentIndexService().rebuild_all_alignment_pages_from_source(
                source=AlignmentRebuildSource(
                    document_id=uuid4(),
                    source=AlignmentSourceSnapshot(
                        markdown_text="",
                        ocr_blocks=[],
                        source_pdf=None,
                    ),
                ),
                session=session,
            )


async def test_rebuild_all_alignment_pages_from_source_propagates_builder_failure(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingProducer:
        instances: list["FailingProducer"] = []

        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.stopped = False
            self.joined = False
            FailingProducer.instances.append(self)

        def start(self) -> None:
            return None

        async def next(self) -> None:
            raise RuntimeError("builder broke")

        def stop(self) -> None:
            self.stopped = True

        async def join(self) -> None:
            self.joined = True

    monkeypatch.setattr(
        document_alignment_module,
        "_PageShardProducer",
        FailingProducer,
    )

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="builder broke"):
            await AlignmentIndexService().rebuild_all_alignment_pages_from_source(
                source=AlignmentRebuildSource(
                    document_id=uuid4(),
                    source=AlignmentSourceSnapshot(
                        markdown_text="Mapped markdown.",
                        ocr_blocks=[],
                        source_pdf=None,
                    ),
                ),
                session=session,
                commit_on_rebuild=False,
            )

    assert len(FailingProducer.instances) == 1
    assert FailingProducer.instances[0].stopped is True
    assert FailingProducer.instances[0].joined is True


async def test_rebuild_all_alignment_pages_from_source_propagates_insert_failure(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SingleShardProducer:
        def __init__(self, **kwargs: Any) -> None:
            self.source = kwargs["source"]
            self.sent = False

        def start(self) -> None:
            return None

        async def next(self) -> SelectionAlignmentPageShard | None:
            if self.sent:
                return None
            self.sent = True
            return _test_alignment_shard(source_hashes=self.source.source_hashes)

        def stop(self) -> None:
            return None

        async def join(self) -> None:
            return None

    async def fail_add_alignment_page(self, **kwargs: Any) -> None:
        del self, kwargs
        raise RuntimeError("insert broke")

    monkeypatch.setattr(
        document_alignment_module,
        "_PageShardProducer",
        SingleShardProducer,
    )
    monkeypatch.setattr(
        document_alignment_module.DocumentAlignmentRepository,
        "add_alignment_page",
        fail_add_alignment_page,
    )

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="insert broke"):
            await AlignmentIndexService().rebuild_all_alignment_pages_from_source(
                source=AlignmentRebuildSource(
                    document_id=uuid4(),
                    source=AlignmentSourceSnapshot(
                        markdown_text="Mapped markdown.",
                        ocr_blocks=[],
                        source_pdf=None,
                    ),
                ),
                session=session,
                commit_on_rebuild=False,
            )


async def test_rebuild_all_alignment_pages_from_source_rolls_back_owned_commit_failure(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SingleShardProducer:
        def __init__(self, **kwargs: Any) -> None:
            self.source = kwargs["source"]
            self.sent = False

        def start(self) -> None:
            return None

        async def next(self) -> SelectionAlignmentPageShard | None:
            if self.sent:
                return None
            self.sent = True
            return _test_alignment_shard(source_hashes=self.source.source_hashes)

        def stop(self) -> None:
            return None

        async def join(self) -> None:
            return None

    async with session_factory() as session:
        document = Document(
            title="Commit Failure",
            original_filename="commit-failure.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="d" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.commit()
        document_id = document.id

    events: list[str] = []
    original_rollback = AsyncSession.rollback

    async def fail_commit(self) -> None:
        del self
        events.append("commit")
        raise RuntimeError("commit broke")

    async def record_rollback(self) -> None:
        events.append("rollback")
        await original_rollback(self)

    monkeypatch.setattr(
        document_alignment_module,
        "_PageShardProducer",
        SingleShardProducer,
    )
    monkeypatch.setattr(AsyncSession, "commit", fail_commit)
    monkeypatch.setattr(AsyncSession, "rollback", record_rollback)

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="commit broke"):
            await AlignmentIndexService().rebuild_all_alignment_pages_from_source(
                source=AlignmentRebuildSource(
                    document_id=document_id,
                    source=AlignmentSourceSnapshot(
                        markdown_text="Mapped markdown.",
                        ocr_blocks=[],
                        source_pdf=None,
                    ),
                ),
                session=session,
            )

    assert events == ["commit", "rollback"]


async def test_rebuild_from_source_preserves_caller_transaction_on_failure(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingProducer:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def start(self) -> None:
            return None

        async def next(self) -> None:
            raise RuntimeError("builder broke")

        def stop(self) -> None:
            return None

        async def join(self) -> None:
            return None

    events: list[str] = []
    original_rollback = AsyncSession.rollback

    async def record_commit(self) -> None:
        del self
        events.append("commit")

    async def record_rollback(self) -> None:
        events.append("rollback")
        await original_rollback(self)

    monkeypatch.setattr(
        document_alignment_module,
        "_PageShardProducer",
        FailingProducer,
    )
    monkeypatch.setattr(AsyncSession, "commit", record_commit)
    monkeypatch.setattr(AsyncSession, "rollback", record_rollback)

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="builder broke"):
            await AlignmentIndexService().rebuild_all_alignment_pages_from_source(
                source=AlignmentRebuildSource(
                    document_id=uuid4(),
                    source=AlignmentSourceSnapshot(
                        markdown_text="Mapped markdown.",
                        ocr_blocks=[],
                        source_pdf=None,
                    ),
                ),
                session=session,
                commit_on_rebuild=False,
            )

        assert events == []
        assert session.in_transaction()


async def test_rebuild_all_alignment_pages_stops_producer_on_cancellation(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Cancellation Test",
            original_filename="cancel.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="c" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=b"pdf",
            ocr_markdown="Mapped markdown.",
            ocr_blocks_json=[],
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        await session.commit()

        class BlockingProducer:
            instances: list["BlockingProducer"] = []

            def __init__(self, **kwargs: Any) -> None:
                del kwargs
                self.started = asyncio.Event()
                self.stopped = asyncio.Event()
                BlockingProducer.instances.append(self)

            def start(self) -> None:
                self.started.set()

            async def next(self) -> None:
                await self.started.wait()
                await asyncio.Event().wait()

            def stop(self) -> None:
                self.stopped.set()

            async def join(self) -> None:
                await asyncio.wait_for(self.stopped.wait(), timeout=1)

        monkeypatch.setattr(
            document_alignment_module,
            "_PageShardProducer",
            BlockingProducer,
        )

        task = asyncio.create_task(
            AlignmentIndexService().rebuild_all_alignment_pages_from_source(
                source=AlignmentRebuildSource(
                    document_id=document.id,
                    source=AlignmentSourceSnapshot(
                        markdown_text="Mapped markdown.",
                        ocr_blocks=[],
                        source_pdf=b"pdf",
                    ),
                ),
                session=session,
                commit_on_rebuild=False,
            )
        )
        while (
            not BlockingProducer.instances
            or not BlockingProducer.instances[0].started.is_set()
        ):
            await asyncio.sleep(0)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)

        assert BlockingProducer.instances[0].stopped.is_set()
