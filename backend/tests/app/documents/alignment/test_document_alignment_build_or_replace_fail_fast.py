"""Alignment build-or-replace lifecycle and fail-fast tests."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.documents.alignment.service as document_alignment_module
from app.documents.alignment.service import (
    AlignmentBuildSourceStaleError,
    AlignmentIndexService,
    AlignmentInvariantError,
)
from app.documents.alignment.sources import (
    AlignmentPageBuildSource,
    AlignmentReadSource,
)
from app.documents.repositories.artifacts import set_artifact_source_hashes
from app.documents.repositories.documents import DocumentsRepository
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload
from doc_processing.layout.alignment.alignment_policy import (
    ALIGNMENT_POLICY_PROVENANCE_VERSION,
    ALIGNMENT_POLICY_ID,
    ALIGNMENT_POLICY_IMPLEMENTATION_VERSION,
    ALIGNMENT_NORMALIZATION_PROFILE_ID,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from doc_processing.selection.alignment import (
    ALIGNMENT_SHARD_VERSION,
    ALIGNMENT_VERSION,
    AlignmentPageShard,
)
from doc_processing.selection.shards import AlignmentLineJson
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot
from tests.alignment_fixtures import alignment_source_fixture

_GENERATION_ID = UUID("00000000-0000-4000-8000-000000000002")


def _current_ocr_artifact(
    *,
    document_id: UUID,
    markdown_text: str,
    ocr_blocks: OcrBlocksPayload,
    source_pdf: bytes,
) -> DocumentArtifact:
    return DocumentArtifact(
        document_id=document_id,
        source_pdf=source_pdf,
        ocr_markdown=markdown_text,
        ocr_blocks_json=ocr_blocks,
        pdf_line_index_json=build_pdf_line_index(source_pdf).to_payload(),
        pdf_line_index_version=PDF_LINE_INDEX_VERSION,
        ocr_revision=0,
    )


async def _assert_single_current_alignment_page(
    *,
    session: AsyncSession,
    document_id: Any,
    markdown_text: str,
    pipeline_generation_id: UUID,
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
    assert page.pipeline_generation_id == pipeline_generation_id
    assert page.alignment_json["pipeline_generation_id"] == str(pipeline_generation_id)
    assert page.alignment_json["alignment_policy_id"] == ALIGNMENT_POLICY_ID
    assert page.alignment_json["alignment_policy_implementation_version"] == (
        ALIGNMENT_POLICY_IMPLEMENTATION_VERSION
    )
    assert page.alignment_json["normalization_profile_id"] == (
        ALIGNMENT_NORMALIZATION_PROFILE_ID
    )

    read_source = AlignmentReadSource(
        ocr_revision=0,
        document_id=document_id,
        ocr_markdown=markdown_text,
        pipeline_generation_id=pipeline_generation_id,
    )
    assert await AlignmentIndexService().get_current_page_shards(
        source=read_source,
        page_indices={0},
        session=session,
    ) == [page.alignment_json]

    stale_generation_id = uuid4()
    assert (
        await AlignmentIndexService().get_current_page_shards(
            source=AlignmentReadSource(
                ocr_revision=0,
                document_id=document_id,
                ocr_markdown=markdown_text,
                pipeline_generation_id=stale_generation_id,
            ),
            page_indices={0},
            session=session,
        )
        == []
    )
    return page


async def _create_document_artifact_with_stale_alignment_page(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    title: str,
    original_filename: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksPayload,
    source_pdf: bytes,
    original_hashes: tuple[str, str, str],
    checksum_sha256: str,
) -> Any:
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title=title,
            original_filename=original_filename,
            file_size=3,
            checksum_sha256=checksum_sha256,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=source_pdf,
                ocr_markdown=markdown_text,
                ocr_blocks_json=ocr_blocks,
                ocr_markdown_sha256=original_hashes[0],
                ocr_blocks_sha256=original_hashes[1],
                source_pdf_sha256=original_hashes[2],
                pdf_line_index_json=build_pdf_line_index(source_pdf).to_payload(),
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
            )
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=99,
                alignment_version=0,
                pipeline_generation_id=uuid4(),
                pdf_line_count=1,
                mapped_line_count=0,
                alignment_json={"stale": True},
            )
        )
        await session.commit()
        return document_id


def _test_alignment_shard(
    *,
    pipeline_generation_id: UUID,
    generated_text: str | None = None,
) -> AlignmentPageShard:
    lines: list[AlignmentLineJson] = []
    if generated_text is not None:
        lines.append(
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0.0, 0.0, 100.0, 20.0],
                "text": generated_text,
                "markdown_fragments": [],
                "match_modes": [],
            }
        )
    return AlignmentPageShard(
        page_index=0,
        alignment_json={
            "version": ALIGNMENT_SHARD_VERSION,
            "source_alignment_version": ALIGNMENT_VERSION,
            "alignment_policy_id": ALIGNMENT_POLICY_ID,
            "alignment_policy_provenance_version": ALIGNMENT_POLICY_PROVENANCE_VERSION,
            "alignment_policy_implementation_version": ALIGNMENT_POLICY_IMPLEMENTATION_VERSION,
            "normalization_profile_id": ALIGNMENT_NORMALIZATION_PROFILE_ID,
            "pdf_line_index_version": PDF_LINE_INDEX_VERSION,
            "pipeline_generation_id": str(pipeline_generation_id),
            "page_index": 0,
            "page": {"page_index": 0, "width": 360.0, "height": 400.0},
            "lines": lines,
        },
        pipeline_generation_id=pipeline_generation_id,
        pdf_line_count=len(lines),
        mapped_line_count=0,
        markdown_start_offset=None,
        markdown_end_offset=None,
        markdown_start_line=None,
        markdown_end_line=None,
        confidence=None,
    )


def _failing_page_shard_producer_factory(
    *,
    message: str,
) -> tuple[Any, list[Any]]:
    instances: list[Any] = []

    class Producer:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.stopped = False
            self.joined = False
            instances.append(self)

        def start(self) -> None:
            return None

        async def next(self) -> None:
            raise RuntimeError(message)

        def stop(self) -> None:
            self.stopped = True

        async def join(self) -> None:
            self.joined = True

    return Producer, instances


def _single_shard_page_shard_producer_factory(
    *,
    generated_text: str | None = None,
) -> Any:
    class Producer:
        def __init__(self, **kwargs: Any) -> None:
            self.source = kwargs["source"]
            self.sent = False

        def start(self) -> None:
            return None

        async def next(self) -> AlignmentPageShard | None:
            if self.sent:
                return None
            self.sent = True
            return _test_alignment_shard(
                pipeline_generation_id=self.source.pipeline_generation_id,
                generated_text=generated_text,
            )

        def stop(self) -> None:
            return None

        async def join(self) -> None:
            return None

    return Producer


def _empty_page_shard_producer_factory() -> tuple[Any, list[Any]]:
    instances: list[Any] = []

    class Producer:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.stopped = False
            self.joined = False
            instances.append(self)

        def start(self) -> None:
            return None

        async def next(self) -> None:
            return None

        def stop(self) -> None:
            self.stopped = True

        async def join(self) -> None:
            self.joined = True

    return Producer, instances


def _blocking_page_shard_producer_factory() -> tuple[Any, list[Any]]:
    instances: list[Any] = []

    class Producer:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.started = asyncio.Event()
            self.stopped = asyncio.Event()
            instances.append(self)

        def start(self) -> None:
            self.started.set()

        async def next(self) -> None:
            await self.started.wait()
            await asyncio.Event().wait()

        def stop(self) -> None:
            self.stopped.set()

        async def join(self) -> None:
            await asyncio.wait_for(self.stopped.wait(), timeout=1)

    return Producer, instances


def _patch_page_shard_producer(
    monkeypatch: pytest.MonkeyPatch,
    producer_factory: Any,
) -> None:
    monkeypatch.setattr(
        document_alignment_module,
        "_PageShardProducer",
        producer_factory,
    )


def _record_async_session_rollback(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
) -> None:
    original_rollback = AsyncSession.rollback

    async def record_rollback(self) -> None:
        events.append("rollback")
        await original_rollback(self)

    monkeypatch.setattr(AsyncSession, "rollback", record_rollback)


def _record_async_session_commit(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
) -> None:
    async def record_commit(self) -> None:
        del self
        events.append("commit")

    monkeypatch.setattr(AsyncSession, "commit", record_commit)


def _fail_async_session_commit(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
    *,
    message: str,
) -> None:
    async def fail_commit(self) -> None:
        del self
        events.append("commit")
        raise RuntimeError(message)

    monkeypatch.setattr(AsyncSession, "commit", fail_commit)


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


async def _alignment_payloads(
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


async def test_build_or_replace_all_alignment_pages_from_source_replaces_stale_pages(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source_fixture = alignment_source_fixture("Mapped markdown.")
    markdown_text = source_fixture.markdown_text
    ocr_blocks = source_fixture.ocr_blocks
    source_pdf = source_fixture.source_pdf
    stale_artifact_hashes = ("a" * 64, "b" * 64, "c" * 64)
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Source Build",
            original_filename="source-build.pdf",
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
                pipeline_generation_id=uuid4(),
                pdf_line_count=1,
                mapped_line_count=0,
                alignment_json={"stale": True},
            )
        )
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().build_or_replace_all_alignment_pages_from_source(
            source=AlignmentPageBuildSource(
                document_id=document_id,
                ocr_revision=0,
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=markdown_text,
                        blocks=ocr_blocks,
                    ),
                    source_pdf=source_pdf,
                ),
                pdf_line_index=build_pdf_line_index(source_pdf),
            ),
            session=session,
            commit_on_success=False,
        )

        assert result.cache_replaced is True
        assert result.page_count == 1
        assert result.has_pages is True
        assert bool(result) is True
        assert session.in_transaction()
        page = await _assert_single_current_alignment_page(
            session=session,
            document_id=document_id,
            markdown_text=markdown_text,
            pipeline_generation_id=_GENERATION_ID,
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
            pipeline_generation_id=_GENERATION_ID,
        )


async def test_alignment_json_db_boundary_strips_nul_from_generated_line_text(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_fixture = alignment_source_fixture("Generated text.")
    source = AlignmentSourceSnapshot(
        pipeline_generation_id=_GENERATION_ID,
        content=CanonicalOcrContent(
            markdown=source_fixture.markdown_text,
            blocks=source_fixture.ocr_blocks,
        ),
        source_pdf=source_fixture.source_pdf,
    )
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="NUL boundary",
            original_filename="nul-boundary.pdf",
            file_size=len(source_fixture.source_pdf),
            checksum_sha256="9" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        session.add(
            _current_ocr_artifact(
                document_id=document_id,
                markdown_text=source_fixture.markdown_text,
                ocr_blocks=source_fixture.ocr_blocks,
                source_pdf=source_fixture.source_pdf,
            )
        )
        await session.commit()

    _patch_page_shard_producer(
        monkeypatch,
        _single_shard_page_shard_producer_factory(generated_text="Generated\x00 text"),
    )
    async with session_factory() as session:
        await AlignmentIndexService().build_or_replace_all_alignment_pages_from_source(
            source=AlignmentPageBuildSource(
                document_id=document_id,
                ocr_revision=0,
                source=source,
                pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
            ),
            session=session,
        )

    async with session_factory() as session:
        page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 0},
        )

    assert page is not None
    assert page.alignment_json["lines"][0]["text"] == "Generated text"


async def test_build_or_replace_all_alignment_pages_for_document_uses_loaded_source(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source_fixture = alignment_source_fixture("Wrapper markdown.")
    markdown_text = source_fixture.markdown_text
    ocr_blocks = source_fixture.ocr_blocks
    source_pdf = source_fixture.source_pdf
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Wrapper Build",
            original_filename="wrapper-build.pdf",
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
                source_pdf=source_pdf,
                ocr_markdown=markdown_text,
                ocr_blocks_json=ocr_blocks,
                ocr_markdown_sha256="a" * 64,
                ocr_blocks_sha256="b" * 64,
                source_pdf_sha256="c" * 64,
                pdf_line_index_json=build_pdf_line_index(
                    source_fixture.source_pdf
                ).to_payload(),
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
            )
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=99,
                alignment_version=0,
                pipeline_generation_id=uuid4(),
                pdf_line_count=1,
                mapped_line_count=0,
                alignment_json={"stale": True},
            )
        )
        await session.commit()

    async with session_factory() as session:
        result = await AlignmentIndexService().build_or_replace_all_alignment_pages_for_document(
            document_id=document_id,
            session=session,
        )

    assert result.cache_replaced is True
    assert result.page_count == 1
    assert result.has_pages is True
    assert bool(result) is True

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        assert artifact.ocr_markdown_sha256 == "a" * 64
        assert artifact.ocr_blocks_sha256 == "b" * 64
        assert artifact.source_pdf_sha256 == "c" * 64
        await _assert_single_current_alignment_page(
            session=session,
            document_id=document_id,
            markdown_text=markdown_text,
            pipeline_generation_id=_GENERATION_ID,
        )


async def test_build_or_replace_all_alignment_pages_for_document_returns_noop_result_for_missing_document(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        result = await AlignmentIndexService().build_or_replace_all_alignment_pages_for_document(
            document_id=uuid4(),
            session=session,
        )

    assert result.cache_replaced is False
    assert result.page_count == 0
    assert result.has_pages is False
    assert bool(result) is False


async def test_build_or_replace_for_document_caller_owned_failure_rolls_back_hashes_and_pages(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_fixture = alignment_source_fixture("Caller owned atomic markdown.")
    markdown_text = source_fixture.markdown_text
    ocr_blocks = source_fixture.ocr_blocks
    original_hashes = ("a" * 64, "b" * 64, "c" * 64)
    document_id = await _create_document_artifact_with_stale_alignment_page(
        session_factory=session_factory,
        title="Caller Owned Atomic Failure",
        original_filename="caller-owned-atomic-failure.pdf",
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_fixture.source_pdf,
        original_hashes=original_hashes,
        checksum_sha256="5" * 64,
    )

    events: list[str] = []
    producer_factory, _ = _failing_page_shard_producer_factory(
        message="builder broke after hash update",
    )
    _patch_page_shard_producer(monkeypatch, producer_factory)
    _record_async_session_rollback(monkeypatch, events)

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="builder broke after hash update"):
            await AlignmentIndexService().build_or_replace_all_alignment_pages_for_document(
                document_id=document_id,
                session=session,
                commit_on_success=False,
            )

        assert events == []
        assert session.in_transaction()
        assert await _artifact_hash_tuple(session, document_id) == original_hashes
        assert await _alignment_payloads(session, document_id) == [{"stale": True}]
        await session.commit()

    async with session_factory() as session:
        assert await _artifact_hash_tuple(session, document_id) == original_hashes
        assert await _alignment_payloads(session, document_id) == [{"stale": True}]


async def test_build_or_replace_for_document_owned_failure_rolls_back_hashes_and_pages(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_fixture = alignment_source_fixture("Owned atomic markdown.")
    markdown_text = source_fixture.markdown_text
    ocr_blocks = source_fixture.ocr_blocks
    original_hashes = ("d" * 64, "e" * 64, "f" * 64)
    document_id = await _create_document_artifact_with_stale_alignment_page(
        session_factory=session_factory,
        title="Owned Atomic Failure",
        original_filename="owned-atomic-failure.pdf",
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_fixture.source_pdf,
        original_hashes=original_hashes,
        checksum_sha256="6" * 64,
    )

    events: list[str] = []
    producer_factory, _ = _failing_page_shard_producer_factory(
        message="owned builder broke after hash update",
    )
    _patch_page_shard_producer(monkeypatch, producer_factory)
    _record_async_session_rollback(monkeypatch, events)

    async with session_factory() as session:
        with pytest.raises(
            RuntimeError,
            match="owned builder broke after hash update",
        ):
            await AlignmentIndexService().build_or_replace_all_alignment_pages_for_document(
                document_id=document_id,
                session=session,
            )

    assert events == ["rollback"]

    async with session_factory() as session:
        assert await _artifact_hash_tuple(session, document_id) == original_hashes
        assert await _alignment_payloads(session, document_id) == [{"stale": True}]


@pytest.mark.parametrize(
    ("commit_on_success", "expected_rollback_events"),
    [(False, []), (True, ["rollback"])],
    ids=["caller-owned", "owned"],
)
async def test_build_or_replace_for_document_zero_pages_rolls_back_hashes_and_pages(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    commit_on_success: bool,
    expected_rollback_events: list[str],
) -> None:
    source_fixture = alignment_source_fixture("Empty markdown.")
    markdown_text = source_fixture.markdown_text
    ocr_blocks = source_fixture.ocr_blocks
    original_hashes = ("1" * 64, "2" * 64, "3" * 64)
    document_id = await _create_document_artifact_with_stale_alignment_page(
        session_factory=session_factory,
        title="Empty Build",
        original_filename="empty-build.pdf",
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        source_pdf=source_fixture.source_pdf,
        original_hashes=original_hashes,
        checksum_sha256="7" * 64,
    )

    events: list[str] = []
    producer_factory, producer_instances = _empty_page_shard_producer_factory()
    _patch_page_shard_producer(monkeypatch, producer_factory)
    _record_async_session_rollback(monkeypatch, events)

    async with session_factory() as session:
        with pytest.raises(
            AlignmentInvariantError,
            match=f"Alignment build for document {document_id} produced no page shards.",
        ):
            await AlignmentIndexService().build_or_replace_all_alignment_pages_for_document(
                document_id=document_id,
                session=session,
                commit_on_success=commit_on_success,
            )

        assert events == expected_rollback_events
        if not commit_on_success:
            assert session.in_transaction()
            assert await _artifact_hash_tuple(session, document_id) == original_hashes
            assert await _alignment_payloads(session, document_id) == [{"stale": True}]
            await session.commit()

    assert len(producer_instances) == 1
    assert producer_instances[0].stopped is True
    assert producer_instances[0].joined is True

    async with session_factory() as session:
        assert await _artifact_hash_tuple(session, document_id) == original_hashes
        assert await _alignment_payloads(session, document_id) == [{"stale": True}]


async def test_build_or_replace_all_alignment_pages_from_source_propagates_builder_failure(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_fixture = alignment_source_fixture("Mapped markdown.")
    producer_factory, producer_instances = _failing_page_shard_producer_factory(
        message="builder broke",
    )
    _patch_page_shard_producer(monkeypatch, producer_factory)

    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Builder failure",
            original_filename="builder-failure.pdf",
            file_size=3,
            checksum_sha256="a" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            _current_ocr_artifact(
                document_id=document.id,
                markdown_text=source_fixture.markdown_text,
                ocr_blocks=source_fixture.ocr_blocks,
                source_pdf=source_fixture.source_pdf,
            )
        )
        with pytest.raises(RuntimeError, match="builder broke"):
            await AlignmentIndexService().build_or_replace_all_alignment_pages_from_source(
                source=AlignmentPageBuildSource(
                    document_id=document.id,
                    ocr_revision=0,
                    source=AlignmentSourceSnapshot(
                        pipeline_generation_id=_GENERATION_ID,
                        content=CanonicalOcrContent(
                            markdown=source_fixture.markdown_text,
                            blocks=source_fixture.ocr_blocks,
                        ),
                        source_pdf=source_fixture.source_pdf,
                    ),
                    pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
                ),
                session=session,
                commit_on_success=False,
            )

    assert len(producer_instances) == 1
    assert producer_instances[0].stopped is True
    assert producer_instances[0].joined is True


async def test_build_or_replace_all_alignment_pages_from_source_propagates_insert_failure(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_fixture = alignment_source_fixture("Mapped markdown.")

    async def fail_add_alignment_page(self, **kwargs: Any) -> None:
        del self, kwargs
        raise RuntimeError("insert broke")

    producer_factory = _single_shard_page_shard_producer_factory()
    _patch_page_shard_producer(monkeypatch, producer_factory)
    monkeypatch.setattr(
        document_alignment_module.DocumentAlignmentRepository,
        "add_alignment_page",
        fail_add_alignment_page,
    )

    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Insert failure",
            original_filename="insert-failure.pdf",
            file_size=3,
            checksum_sha256="b" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            _current_ocr_artifact(
                document_id=document.id,
                markdown_text=source_fixture.markdown_text,
                ocr_blocks=source_fixture.ocr_blocks,
                source_pdf=source_fixture.source_pdf,
            )
        )
        with pytest.raises(RuntimeError, match="insert broke"):
            await AlignmentIndexService().build_or_replace_all_alignment_pages_from_source(
                source=AlignmentPageBuildSource(
                    document_id=document.id,
                    ocr_revision=0,
                    source=AlignmentSourceSnapshot(
                        pipeline_generation_id=_GENERATION_ID,
                        content=CanonicalOcrContent(
                            markdown=source_fixture.markdown_text,
                            blocks=source_fixture.ocr_blocks,
                        ),
                        source_pdf=source_fixture.source_pdf,
                    ),
                    pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
                ),
                session=session,
                commit_on_success=False,
            )


async def test_build_or_replace_all_alignment_pages_from_source_rolls_back_owned_commit_failure(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_fixture = alignment_source_fixture("Mapped markdown.")

    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Commit Failure",
            original_filename="commit-failure.pdf",
            file_size=3,
            checksum_sha256="d" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        session.add(
            _current_ocr_artifact(
                document_id=document_id,
                markdown_text=source_fixture.markdown_text,
                ocr_blocks=source_fixture.ocr_blocks,
                source_pdf=source_fixture.source_pdf,
            )
        )
        await session.commit()

    events: list[str] = []
    producer_factory = _single_shard_page_shard_producer_factory()
    _patch_page_shard_producer(monkeypatch, producer_factory)
    _fail_async_session_commit(monkeypatch, events, message="commit broke")
    _record_async_session_rollback(monkeypatch, events)

    async with session_factory() as session:
        with pytest.raises(RuntimeError, match="commit broke"):
            await AlignmentIndexService().build_or_replace_all_alignment_pages_from_source(
                source=AlignmentPageBuildSource(
                    document_id=document_id,
                    ocr_revision=0,
                    source=AlignmentSourceSnapshot(
                        pipeline_generation_id=_GENERATION_ID,
                        content=CanonicalOcrContent(
                            markdown=source_fixture.markdown_text,
                            blocks=source_fixture.ocr_blocks,
                        ),
                        source_pdf=source_fixture.source_pdf,
                    ),
                    pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
                ),
                session=session,
            )

    assert events == ["commit", "rollback"]


async def test_build_or_replace_from_source_preserves_caller_transaction_on_failure(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_fixture = alignment_source_fixture("Mapped markdown.")
    events: list[str] = []
    producer_factory, _ = _failing_page_shard_producer_factory(
        message="builder broke",
    )
    _patch_page_shard_producer(monkeypatch, producer_factory)
    _record_async_session_commit(monkeypatch, events)
    _record_async_session_rollback(monkeypatch, events)

    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Caller failure",
            original_filename="caller-failure.pdf",
            file_size=3,
            checksum_sha256="c" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            _current_ocr_artifact(
                document_id=document.id,
                markdown_text=source_fixture.markdown_text,
                ocr_blocks=source_fixture.ocr_blocks,
                source_pdf=source_fixture.source_pdf,
            )
        )
        with pytest.raises(RuntimeError, match="builder broke"):
            await AlignmentIndexService().build_or_replace_all_alignment_pages_from_source(
                source=AlignmentPageBuildSource(
                    document_id=document.id,
                    ocr_revision=0,
                    source=AlignmentSourceSnapshot(
                        pipeline_generation_id=_GENERATION_ID,
                        content=CanonicalOcrContent(
                            markdown=source_fixture.markdown_text,
                            blocks=source_fixture.ocr_blocks,
                        ),
                        source_pdf=source_fixture.source_pdf,
                    ),
                    pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
                ),
                session=session,
                commit_on_success=False,
            )

        assert events == []
        assert session.in_transaction()


async def test_repair_rejects_source_loaded_before_same_generation_ocr_republication(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_fixture = alignment_source_fixture("Original markdown.")

    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Stale repair source",
            original_filename="stale-repair-source.pdf",
            file_size=len(source_fixture.source_pdf),
            checksum_sha256="e" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        session.add(
            _current_ocr_artifact(
                document_id=document_id,
                markdown_text=source_fixture.markdown_text,
                ocr_blocks=source_fixture.ocr_blocks,
                source_pdf=source_fixture.source_pdf,
            )
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                pipeline_generation_id=_GENERATION_ID,
                alignment_json={"original": True},
            )
        )
        await session.commit()

    async with session_factory() as session:
        stale_source = await DocumentsRepository(
            session
        ).get_alignment_page_build_source(document_id)
        assert stale_source is not None
        assert stale_source.ocr_revision == 0

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.ocr_revision = 1
        artifact.ocr_markdown = "Republished markdown."
        await session.commit()

    def fail_if_producer_is_constructed(**kwargs: Any) -> None:
        del kwargs
        raise AssertionError("stale repair must fail before starting the producer")

    _patch_page_shard_producer(monkeypatch, fail_if_producer_is_constructed)
    async with session_factory() as session:
        with pytest.raises(AlignmentBuildSourceStaleError, match="revision 0"):
            await AlignmentIndexService().build_or_replace_all_alignment_pages_from_source(
                source=stale_source,
                session=session,
            )

    async with session_factory() as session:
        pages = list(
            (
                await session.scalars(
                    select(DocumentAlignmentPage).where(
                        DocumentAlignmentPage.document_id == document_id
                    )
                )
            ).all()
        )
        assert [page.alignment_json for page in pages] == [{"original": True}]


async def test_build_or_replace_all_alignment_pages_stops_producer_on_cancellation(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_fixture = alignment_source_fixture("Mapped markdown.")

    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=_GENERATION_ID,
            title="Cancellation Test",
            original_filename="cancel.pdf",
            file_size=3,
            checksum_sha256="c" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=source_fixture.source_pdf,
            ocr_markdown=source_fixture.markdown_text,
            ocr_blocks_json=source_fixture.ocr_blocks,
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        await session.commit()

        producer_factory, producer_instances = _blocking_page_shard_producer_factory()
        _patch_page_shard_producer(monkeypatch, producer_factory)

        task = asyncio.create_task(
            AlignmentIndexService().build_or_replace_all_alignment_pages_from_source(
                source=AlignmentPageBuildSource(
                    document_id=document.id,
                    ocr_revision=0,
                    source=AlignmentSourceSnapshot(
                        pipeline_generation_id=_GENERATION_ID,
                        content=CanonicalOcrContent(
                            markdown=source_fixture.markdown_text,
                            blocks=source_fixture.ocr_blocks,
                        ),
                        source_pdf=source_fixture.source_pdf,
                    ),
                    pdf_line_index=build_pdf_line_index(source_fixture.source_pdf),
                ),
                session=session,
                commit_on_success=False,
            )
        )
        while not producer_instances or not producer_instances[0].started.is_set():
            await asyncio.sleep(0)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)

        assert producer_instances[0].stopped.is_set()
