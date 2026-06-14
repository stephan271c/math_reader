"""Alignment index service tests.

Scenario map:
- page shard production lifecycle;
- source-hash currentness/rebuild ownership remains in AlignmentIndexService.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.documents.alignment as document_alignment_module
from app.documents.alignment import AlignmentIndexService
from app.documents.artifact_repository import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact


async def test_get_current_page_shards_allows_empty_page_indices_without_artifact(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = Document(
        title="No Artifact",
        original_filename="no-artifact.pdf",
        content_type="application/pdf",
        file_size=3,
        checksum_sha256="a" * 64,
        status=DocumentStatus.uploaded,
    )

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_shards(
            document=document,
            page_indices=set(),
            session=session,
        )

    assert result == []


async def test_get_current_page_shards_requires_loaded_artifact(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = Document(
        title="Missing Artifact",
        original_filename="missing-artifact.pdf",
        content_type="application/pdf",
        file_size=3,
        checksum_sha256="b" * 64,
        status=DocumentStatus.ocr_ready,
    )

    async with session_factory() as session:
        with pytest.raises(
            ValueError,
            match="requires a document loaded for selection resolution",
        ):
            await AlignmentIndexService().get_current_page_shards(
                document=document,
                page_indices={0},
                session=session,
            )


async def test_get_current_page_shards_requires_ocr_markdown(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = Document(
        title="Missing OCR Markdown",
        original_filename="missing-ocr-markdown.pdf",
        content_type="application/pdf",
        file_size=3,
        checksum_sha256="d" * 64,
        status=DocumentStatus.ocr_ready,
    )
    document.artifact = DocumentArtifact(
        source_pdf=b"pdf",
        ocr_markdown=None,
        ocr_blocks_json=[],
    )

    async with session_factory() as session:
        with pytest.raises(
            ValueError,
            match="requires a document loaded for selection resolution",
        ):
            await AlignmentIndexService().get_current_page_shards(
                document=document,
                page_indices={0},
                session=session,
            )


async def test_get_current_page_summary_requires_loaded_artifact(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = Document(
        title="Missing Artifact",
        original_filename="missing-artifact.pdf",
        content_type="application/pdf",
        file_size=3,
        checksum_sha256="e" * 64,
        status=DocumentStatus.ocr_ready,
    )

    async with session_factory() as session:
        with pytest.raises(
            ValueError,
            match="requires a document loaded for page summary",
        ):
            await AlignmentIndexService().get_current_page_summary(
                document=document,
                page_index=0,
                session=session,
            )


async def test_get_current_page_shards_returns_empty_without_rebuild(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_rebuild(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise AssertionError("page shard reads should not rebuild alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_all_alignment_pages",
        fail_rebuild,
    )
    document = Document(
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

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_shards(
            document=document,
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
        "rebuild_all_alignment_pages",
        fail_rebuild,
    )
    document = Document(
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

    async with session_factory() as session:
        result = await AlignmentIndexService().get_current_page_summary(
            document=document,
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
            AlignmentIndexService().rebuild_all_alignment_pages(
                document=document,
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
