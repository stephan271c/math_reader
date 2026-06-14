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
from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.documents.alignment as document_alignment_module
from app.documents.alignment import AlignmentIndexService
from app.documents.alignment_read_source import (
    AlignmentRebuildSource,
    AlignmentReadSourceInvariantError,
    AlignmentReadSourceOcrNotReadyError,
    SelectionAlignmentReadSource,
    page_alignment_summary_read_source_from_document,
    selection_alignment_read_source_from_document,
)
from app.documents.artifact_repository import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.repository import DocumentsRepository


async def test_get_current_page_shards_allows_empty_page_indices_without_artifact(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = SelectionAlignmentReadSource(
        document_id=uuid4(),
        ocr_markdown="",
        source_hashes={
            "ocr_markdown_sha256": None,
            "ocr_blocks_sha256": None,
            "source_pdf_sha256": None,
        },
    )

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_shards(
            source=source,
            page_indices=set(),
            session=session,
        )

    assert result == []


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

    with pytest.raises(AlignmentReadSourceInvariantError):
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
    assert source.source_hashes == {
        "ocr_markdown_sha256": "7" * 64,
        "ocr_blocks_sha256": "8" * 64,
        "source_pdf_sha256": None,
    }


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
    assert source.source_hashes == expected_hashes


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
        markdown_text="Mapped markdown.",
        ocr_blocks=blocks,
        source_pdf=b"pdf",
    )


@pytest.mark.parametrize(
    ("ocr_markdown", "ocr_blocks_json"),
    [
        (None, []),
        ("", []),
        ("Mapped markdown.", None),
    ],
)
async def test_repository_alignment_rebuild_source_returns_none_without_ocr_source(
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
        source = await DocumentsRepository(session).get_alignment_rebuild_source(
            document_id
        )

    assert source is None


async def test_repository_alignment_rebuild_source_returns_none_for_missing_artifact(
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
        source = await DocumentsRepository(session).get_alignment_rebuild_source(
            document_id
        )

    assert source is None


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
    assert source.source_hashes == expected_hashes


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
                    markdown_text="Mapped markdown.",
                    ocr_blocks=[],
                    source_pdf=b"pdf",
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
