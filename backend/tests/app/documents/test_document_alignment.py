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


async def test_rebuild_alignment_pages_stops_producer_on_cancellation(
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
            AlignmentIndexService().rebuild_alignment_pages(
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
