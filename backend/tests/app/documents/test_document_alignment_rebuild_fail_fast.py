"""Alignment rebuild lifecycle and fail-fast tests."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.documents.alignment as document_alignment_module
from app.documents.alignment import AlignmentIndexService
from app.documents.alignment_read_source import (
    AlignmentReadSourceOcrNotReadyError,
    AlignmentRebuildSource,
    SelectionAlignmentReadSource,
)
from app.documents.artifact_repository import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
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


async def _artifact_hash_tuple(
    session: AsyncSession,
    document_id: Any,
) -> tuple[str | None, str | None, str | None]:
    artifact = await session.get(DocumentArtifact, document_id)
    assert artifact is not None
    return (
        artifact.ocr_markdown_sha256,
        artifact.ocr_blocks_sha256,
        artifact.source_pdf_sha256,
    )


async def _alignment_page_payloads(
    session: AsyncSession,
    document_id: Any,
) -> list[dict[str, Any]]:
    pages = list(
        (
            await session.scalars(
                select(DocumentAlignmentPage)
                .where(DocumentAlignmentPage.document_id == document_id)
                .order_by(DocumentAlignmentPage.page_index.asc())
            )
        ).all()
    )
    return [page.alignment_json for page in pages]


async def test_rebuild_all_alignment_pages_from_source_replaces_stale_pages(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    markdown_text = "Mapped markdown."
    ocr_blocks: OcrBlocksPayload = [[]]
    stale_artifact_hashes = ("a" * 64, "b" * 64, "c" * 64)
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
            DocumentArtifact(
                document_id=document_id,
                source_pdf=None,
                ocr_markdown="Stale artifact markdown.",
                ocr_blocks_json=[[{"text": "stale"}]],
                ocr_markdown_sha256=stale_artifact_hashes[0],
                ocr_blocks_sha256=stale_artifact_hashes[1],
                source_pdf_sha256=stale_artifact_hashes[2],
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
        assert await _artifact_hash_tuple(session, document_id) == stale_artifact_hashes
        await session.commit()

    async with session_factory() as session:
        assert await _artifact_hash_tuple(session, document_id) == stale_artifact_hashes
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


async def test_rebuild_for_document_caller_owned_failure_rolls_back_hashes_and_pages(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown_text = "Caller owned atomic markdown."
    ocr_blocks: OcrBlocksPayload = [[]]
    original_hashes = ("a" * 64, "b" * 64, "c" * 64)

    async with session_factory() as session:
        document = Document(
            title="Caller Owned Atomic Failure",
            original_filename="caller-owned-atomic-failure.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="5" * 64,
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
                ocr_markdown_sha256=original_hashes[0],
                ocr_blocks_sha256=original_hashes[1],
                source_pdf_sha256=original_hashes[2],
            )
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=99,
                alignment_version=0,
                source_ocr_markdown_sha256=original_hashes[0],
                source_ocr_blocks_sha256=original_hashes[1],
                source_pdf_sha256=original_hashes[2],
                pdf_line_count=1,
                mapped_line_count=0,
                alignment_json={"stale": True},
            )
        )
        await session.commit()

    class FailingProducer:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def start(self) -> None:
            return None

        async def next(self) -> None:
            raise RuntimeError("builder broke after hash update")

        def stop(self) -> None:
            return None

        async def join(self) -> None:
            return None

    events: list[str] = []
    original_rollback = AsyncSession.rollback

    async def record_rollback(self) -> None:
        events.append("rollback")
        await original_rollback(self)

    monkeypatch.setattr(
        document_alignment_module,
        "_PageShardProducer",
        FailingProducer,
    )
    monkeypatch.setattr(AsyncSession, "rollback", record_rollback)

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="builder broke after hash update"):
            await AlignmentIndexService().rebuild_all_alignment_pages_for_document(
                document_id=document_id,
                session=session,
                commit_on_rebuild=False,
            )

        assert events == []
        assert session.in_transaction()
        assert await _artifact_hash_tuple(session, document_id) == original_hashes
        assert await _alignment_page_payloads(session, document_id) == [{"stale": True}]
        await session.commit()

    async with session_factory() as session:
        assert await _artifact_hash_tuple(session, document_id) == original_hashes
        assert await _alignment_page_payloads(session, document_id) == [{"stale": True}]


async def test_rebuild_for_document_owned_failure_rolls_back_hashes_and_pages(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown_text = "Owned atomic markdown."
    ocr_blocks: OcrBlocksPayload = [[]]
    original_hashes = ("d" * 64, "e" * 64, "f" * 64)

    async with session_factory() as session:
        document = Document(
            title="Owned Atomic Failure",
            original_filename="owned-atomic-failure.pdf",
            content_type="application/pdf",
            file_size=3,
            checksum_sha256="6" * 64,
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
                ocr_markdown_sha256=original_hashes[0],
                ocr_blocks_sha256=original_hashes[1],
                source_pdf_sha256=original_hashes[2],
            )
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=99,
                alignment_version=0,
                source_ocr_markdown_sha256=original_hashes[0],
                source_ocr_blocks_sha256=original_hashes[1],
                source_pdf_sha256=original_hashes[2],
                pdf_line_count=1,
                mapped_line_count=0,
                alignment_json={"stale": True},
            )
        )
        await session.commit()

    class FailingProducer:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def start(self) -> None:
            return None

        async def next(self) -> None:
            raise RuntimeError("owned builder broke after hash update")

        def stop(self) -> None:
            return None

        async def join(self) -> None:
            return None

    events: list[str] = []
    original_rollback = AsyncSession.rollback

    async def record_rollback(self) -> None:
        events.append("rollback")
        await original_rollback(self)

    monkeypatch.setattr(
        document_alignment_module,
        "_PageShardProducer",
        FailingProducer,
    )
    monkeypatch.setattr(AsyncSession, "rollback", record_rollback)

    async with session_factory() as session:
        with pytest.raises(
            RuntimeError,
            match="owned builder broke after hash update",
        ):
            await AlignmentIndexService().rebuild_all_alignment_pages_for_document(
                document_id=document_id,
                session=session,
            )

    assert events == ["rollback"]

    async with session_factory() as session:
        assert await _artifact_hash_tuple(session, document_id) == original_hashes
        assert await _alignment_page_payloads(session, document_id) == [{"stale": True}]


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
