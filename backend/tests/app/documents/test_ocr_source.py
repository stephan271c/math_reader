from __future__ import annotations

import asyncio
from typing import cast
from uuid import UUID, uuid4

import pytest
from sqlalchemy import null, update
from sqlalchemy.exc import InvalidRequestError

import doc_processing.layout.resolution.resolver as layout_regions_module
import app.documents.ocr_source as ocr_source_module
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
    StatementPublicationSourceStaleError,
)
from app.documents.alignment.service import (
    AlignmentInvariantError,
    AlignmentUnavailableError,
)
from app.documents.repositories.artifacts import (
    DocumentPdfLineIndexInvariantError,
    DocumentPdfLineIndexStaleError,
    DocumentPdfLineIndexUnavailableError,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.documents.repositories.documents import DocumentsRepository
from app.documents.ocr_source import (
    build_pdf_backed_ocr_layout_source,
    clear_ocr_layout_source_cache,
    load_document_ocr_source,
    load_pdf_backed_ocr_layout_source,
)
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.layout.artifacts.ocr_blocks import (
    OcrBlocksPayload,
)
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from doc_processing.selection.shards import ALIGNMENT_VERSION, SelectionAlignmentIndex
from doc_processing.selection.source_hashes import ArtifactSourceDigests
from tests.app.factories import default_ocr_source_pdf
from tests.ocr_fixtures import canonical_ocr_block


async def test_load_document_ocr_source_carries_canonical_content_and_hashes(
    session_factory,
) -> None:
    document_id = uuid4()
    source_pdf = default_ocr_source_pdf()
    blocks: OcrBlocksPayload = [[canonical_ocr_block("Theorem 1.", index=1)], []]
    await _seed_document(
        session_factory,
        document_id=document_id,
        source_pdf=source_pdf,
        markdown="Theorem 1.",
        blocks=blocks,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
    )

    async with session_factory() as session:
        source = await load_document_ocr_source(session, document_id=document_id)

    assert source.document_id == document_id
    assert source.content.markdown == "Theorem 1."
    assert source.content.copy_blocks() == blocks
    assert source.content.page_count == 2
    assert source.content.block_count == 1
    assert source.source_pdf_byte_count == len(source_pdf)
    assert source.ocr_markdown_sha256 == "a" * 64
    assert source.ocr_blocks_sha256 == "b" * 64
    assert source.source_pdf_sha256 == "c" * 64
    assert source.pdf_line_index == build_pdf_line_index(source_pdf)

    copied_blocks = source.content.copy_blocks()
    copied_blocks[0][0]["content"] = "mutated"

    assert source.content.copy_blocks() == blocks


async def test_downstream_ocr_source_projection_raises_on_source_pdf_load(
    session_factory,
) -> None:
    document_id = uuid4()
    source_pdf = default_ocr_source_pdf()
    await _seed_document(
        session_factory,
        document_id=document_id,
        source_pdf=source_pdf,
    )

    async with session_factory() as session:
        document = await DocumentsRepository(session).get_for_ocr_source_load(
            document_id
        )
        assert document is not None
        assert document.artifact is not None
        with pytest.raises(InvalidRequestError, match="raiseload"):
            _ = document.artifact.source_pdf

    async with session_factory() as session:
        source = await load_document_ocr_source(session, document_id=document_id)

    assert source.source_pdf_byte_count == len(source_pdf)
    assert not hasattr(source, "source_pdf")


async def test_pdf_backed_layout_source_uses_hydrated_canonical_content(
    session_factory,
) -> None:
    document_id = uuid4()
    blocks: OcrBlocksPayload = [[canonical_ocr_block("Document text.")]]
    await _seed_document(
        session_factory,
        document_id=document_id,
        blocks=blocks,
    )
    async with session_factory() as session:
        source = await load_document_ocr_source(session, document_id=document_id)

    layout_source = build_pdf_backed_ocr_layout_source(source)

    assert layout_source.ocr_source.content.markdown == "Document text."
    assert layout_source.ocr_source.content.page_count == 1
    assert layout_source.ocr_source.content.block_count == 1
    assert layout_source.layout_context.bbox_index is not None
    assert [
        block["content"] for block in layout_source.layout_context.bbox_index["blocks"]
    ] == ["Document text."]
    assert layout_source.alignment_mode == "dynamic"
    assert layout_source.alignment_fallback_reason is None


async def test_layout_source_loads_one_complete_persisted_alignment_index(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )
    expected_index = SelectionAlignmentIndex(lines=())
    calls: list[tuple[set[int], UUID]] = []

    class FakeAlignmentIndexService:
        async def require_current_alignment_index(
            self,
            *,
            source,
            page_indices: set[int],
            session,
        ) -> SelectionAlignmentIndex:
            calls.append((page_indices, source.document_id))
            return expected_index

    def fail_dynamic_builder(*_args: object, **_kwargs: object) -> list:
        raise AssertionError("current persisted alignment must skip dynamic build")

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexService",
        FakeAlignmentIndexService,
    )
    monkeypatch.setattr(
        layout_regions_module,
        "_build_layout_document_fragment_spans",
        fail_dynamic_builder,
    )

    layout_source = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )

    expected_pages = {
        page.page_index for page in layout_source.ocr_source.pdf_line_index.pages
    }
    assert calls == [(expected_pages, document_id)]
    assert layout_source.alignment_mode == "persisted"
    assert layout_source.alignment_fallback_reason is None
    assert (
        layout_source.layout_context.region_resolver.alignment_index is expected_index
    )


@pytest.mark.parametrize(
    ("missing_pages", "stale_pages"),
    [([1], []), ([], [1])],
)
async def test_layout_source_uses_all_or_none_dynamic_alignment_fallback(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    missing_pages: list[int],
    stale_pages: list[int],
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )
    dynamic_build_calls = 0

    class UnavailableAlignmentIndexService:
        async def require_current_alignment_index(self, **_kwargs):
            raise AlignmentUnavailableError(
                requested_page_indices=[0, 1],
                missing_page_indices=missing_pages,
                stale_page_indices=stale_pages,
            )

    def count_dynamic_builder(*_args: object, **_kwargs: object) -> list:
        nonlocal dynamic_build_calls
        dynamic_build_calls += 1
        return []

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexService",
        UnavailableAlignmentIndexService,
    )
    monkeypatch.setattr(
        layout_regions_module,
        "_build_layout_document_fragment_spans",
        count_dynamic_builder,
    )

    layout_source = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )

    assert dynamic_build_calls == 1
    assert layout_source.alignment_mode == "dynamic"
    assert layout_source.alignment_fallback_reason == "alignment_unavailable"
    assert layout_source.layout_context.region_resolver.alignment_index is None


async def test_layout_source_falls_back_when_required_alignment_hashes_are_missing(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    dynamic_build_calls = 0

    class FailIfCalledAlignmentIndexService:
        async def require_current_alignment_index(self, **_kwargs):
            raise AssertionError("missing hashes must not query alignment shards")

    def count_dynamic_builder(*_args: object, **_kwargs: object) -> list:
        nonlocal dynamic_build_calls
        dynamic_build_calls += 1
        return []

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexService",
        FailIfCalledAlignmentIndexService,
    )
    monkeypatch.setattr(
        layout_regions_module,
        "_build_layout_document_fragment_spans",
        count_dynamic_builder,
    )

    layout_source = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )

    assert dynamic_build_calls == 1
    assert layout_source.alignment_fallback_reason == "missing_source_hashes"


async def test_layout_source_propagates_current_alignment_invariant_errors(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )

    class InvalidAlignmentIndexService:
        async def require_current_alignment_index(self, **_kwargs):
            raise AlignmentInvariantError("malformed current alignment")

    monkeypatch.setattr(
        ocr_source_module,
        "AlignmentIndexService",
        InvalidAlignmentIndexService,
    )

    with pytest.raises(AlignmentInvariantError, match="malformed current alignment"):
        await load_pdf_backed_ocr_layout_source(
            session_factory,
            document_id=document_id,
        )


async def test_statement_and_rag_style_loads_reuse_one_context_then_invalidate_source(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_ocr_layout_source_cache()
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )

    original_load = ocr_source_module.load_document_ocr_source
    original_build = ocr_source_module.build_pdf_backed_ocr_layout_source
    artifact_hydrations = 0
    context_builds = 0

    async def counted_load(*args, **kwargs):
        nonlocal artifact_hydrations
        artifact_hydrations += 1
        return await original_load(*args, **kwargs)

    def counted_build(*args, **kwargs):
        nonlocal context_builds
        context_builds += 1
        return original_build(*args, **kwargs)

    monkeypatch.setattr(ocr_source_module, "load_document_ocr_source", counted_load)
    monkeypatch.setattr(
        ocr_source_module, "build_pdf_backed_ocr_layout_source", counted_build
    )

    statement_load = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
        collect_diagnostics=True,
    )
    rag_load = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
        collect_diagnostics=True,
    )

    assert artifact_hydrations == 1
    assert context_builds == 1
    assert statement_load.load_metrics.cache_hit is False
    assert rag_load.load_metrics.cache_hit is True
    assert rag_load.load_metrics.alignment_hydration_ms == 0
    assert rag_load.load_metrics.layout_context_construction_ms == 0
    assert rag_load.load_metrics.cache_build_duration_ms == 0
    assert rag_load.load_metrics.cache_entry_count == 1
    assert rag_load.layout_context is statement_load.layout_context

    async with session_factory() as session:
        await session.execute(
            update(DocumentArtifact)
            .where(DocumentArtifact.document_id == document_id)
            .values(
                ocr_blocks_json=[[canonical_ocr_block("Replacement document text.")]],
                ocr_blocks_sha256="e" * 64,
            )
        )
        await session.commit()

    replacement = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
        collect_diagnostics=True,
    )
    assert artifact_hydrations == 2
    assert context_builds == 2
    assert replacement.load_metrics.cache_hit is False
    assert replacement.layout_context is not statement_load.layout_context
    assert replacement.ocr_source.content.copy_blocks()[0][0]["content"] == (
        "Replacement document text."
    )
    clear_ocr_layout_source_cache()


async def test_non_verbose_layout_cache_preserves_hits_without_detail_work(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_ocr_layout_source_cache()
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )
    monkeypatch.setattr(
        ocr_source_module,
        "perf_counter",
        lambda: pytest.fail("non-verbose cache loads must not start detail timers"),
    )

    first = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )
    cached = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_id,
    )

    assert first.load_metrics.to_fields() == {"ocr_layout_cache_hit": False}
    assert cached.load_metrics.to_fields() == {"ocr_layout_cache_hit": True}
    assert cached.layout_context is first.layout_context
    clear_ocr_layout_source_cache()


async def test_cached_layout_snapshot_cannot_bypass_statement_source_fence(
    session_factory,
) -> None:
    clear_ocr_layout_source_cache()
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )
    cached = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )
    stale_source = ArtifactSourceDigests(
        ocr_markdown_sha256=cached.ocr_source.ocr_markdown_sha256,
        ocr_blocks_sha256=cached.ocr_source.ocr_blocks_sha256,
        source_pdf_sha256=cached.ocr_source.source_pdf_sha256,
    )

    async with session_factory() as session:
        await session.execute(
            update(DocumentArtifact)
            .where(DocumentArtifact.document_id == document_id)
            .values(
                ocr_blocks_json=[[canonical_ocr_block("Replacement document text.")]],
                ocr_blocks_sha256="e" * 64,
            )
        )
        await session.commit()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        with pytest.raises(StatementPublicationSourceStaleError):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                    {"statements": []}
                ),
                ocr_markdown=cached.ocr_source.content.markdown,
                expected_source=stale_source,
                expected_pipeline_generation_id=document.pipeline_generation_id,
            )

    assert cached.ocr_source.content.markdown == "Document text."
    clear_ocr_layout_source_cache()


async def test_layout_source_cache_coalesces_concurrent_misses(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_ocr_layout_source_cache()
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )
    original_load = ocr_source_module.load_document_ocr_source
    entered = asyncio.Event()
    release = asyncio.Event()
    build_calls = 0

    async def counted_load(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        entered.set()
        await release.wait()
        return await original_load(*args, **kwargs)

    monkeypatch.setattr(ocr_source_module, "load_document_ocr_source", counted_load)
    first_task = asyncio.create_task(
        load_pdf_backed_ocr_layout_source(session_factory, document_id=document_id)
    )
    await entered.wait()
    second_task = asyncio.create_task(
        load_pdf_backed_ocr_layout_source(session_factory, document_id=document_id)
    )
    await asyncio.sleep(0)
    release.set()
    first, second = await asyncio.gather(first_task, second_task)

    assert build_calls == 1
    assert first.layout_context is second.layout_context
    clear_ocr_layout_source_cache()


async def test_dynamic_layout_cache_misses_when_persisted_alignment_appears(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_ocr_layout_source_cache()
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )
    dynamic = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )
    assert dynamic.alignment_mode == "dynamic"

    async with session_factory() as session:
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                source_ocr_markdown_sha256="a" * 64,
                source_ocr_blocks_sha256="b" * 64,
                source_pdf_sha256="c" * 64,
                alignment_json={},
            )
        )
        await session.commit()

    expected_index = SelectionAlignmentIndex(lines=())

    class PersistedAlignmentIndexService:
        async def require_current_alignment_index(self, **_kwargs):
            return expected_index

    monkeypatch.setattr(
        ocr_source_module, "AlignmentIndexService", PersistedAlignmentIndexService
    )
    persisted = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )

    assert persisted.load_metrics.cache_hit is False
    assert persisted.alignment_mode == "persisted"
    assert persisted.layout_context is not dynamic.layout_context
    clear_ocr_layout_source_cache()


async def test_layout_source_cache_evicts_least_recently_used_entry(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_ocr_layout_source_cache()
    monkeypatch.setattr(ocr_source_module, "_OCR_LAYOUT_SOURCE_CACHE_MAX_ENTRIES", 2)
    document_ids = [uuid4(), uuid4(), uuid4()]
    for index, document_id in enumerate(document_ids):
        await _seed_document(
            session_factory,
            document_id=document_id,
            ocr_markdown_sha256=f"{index + 1:x}" * 64,
            ocr_blocks_sha256=f"{index + 4:x}" * 64,
            source_pdf_sha256="c" * 64,
            pdf_line_index_source_pdf_sha256="c" * 64,
        )

    first = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_ids[0]
    )
    second = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_ids[1]
    )
    refreshed_first = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_ids[0]
    )
    await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_ids[2]
    )

    retained_first = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_ids[0]
    )
    rebuilt_second = await load_pdf_backed_ocr_layout_source(
        session_factory,
        document_id=document_ids[1],
        collect_diagnostics=True,
    )

    assert refreshed_first.load_metrics.cache_hit is True
    assert retained_first.load_metrics.cache_hit is True
    assert retained_first.layout_context is first.layout_context
    assert rebuilt_second.load_metrics.cache_hit is False
    assert rebuilt_second.layout_context is not second.layout_context
    assert rebuilt_second.load_metrics.cache_eviction_count == 2
    clear_ocr_layout_source_cache()


async def test_persisted_layout_cache_invalidates_alignment_version_and_source(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_ocr_layout_source_cache()
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )
    async with session_factory() as session:
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                source_ocr_markdown_sha256="a" * 64,
                source_ocr_blocks_sha256="b" * 64,
                source_pdf_sha256="c" * 64,
                alignment_json={},
            )
        )
        await session.commit()

    persisted_available = True
    expected_index = SelectionAlignmentIndex(lines=())

    class ControlledAlignmentIndexService:
        async def require_current_alignment_index(self, **_kwargs):
            if persisted_available:
                return expected_index
            raise AlignmentUnavailableError(
                requested_page_indices=[0],
                missing_page_indices=[],
                stale_page_indices=[0],
            )

    monkeypatch.setattr(
        ocr_source_module, "AlignmentIndexService", ControlledAlignmentIndexService
    )
    persisted = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )
    assert persisted.alignment_mode == "persisted"

    persisted_available = False
    async with session_factory() as session:
        await session.execute(
            update(DocumentAlignmentPage)
            .where(DocumentAlignmentPage.document_id == document_id)
            .values(alignment_version=ALIGNMENT_VERSION - 1)
        )
        await session.commit()
    stale_version = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )
    assert stale_version.load_metrics.cache_hit is False
    assert stale_version.alignment_mode == "dynamic"
    assert stale_version.layout_context is not persisted.layout_context

    persisted_available = True
    async with session_factory() as session:
        await session.execute(
            update(DocumentAlignmentPage)
            .where(DocumentAlignmentPage.document_id == document_id)
            .values(
                alignment_version=ALIGNMENT_VERSION,
                source_ocr_blocks_sha256="b" * 64,
            )
        )
        await session.commit()
    restored = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )
    assert restored.load_metrics.cache_hit is True
    assert restored.alignment_mode == "persisted"
    assert restored.layout_context is persisted.layout_context

    persisted_available = False
    async with session_factory() as session:
        await session.execute(
            update(DocumentAlignmentPage)
            .where(DocumentAlignmentPage.document_id == document_id)
            .values(source_ocr_blocks_sha256="e" * 64)
        )
        await session.commit()
    stale_source = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )
    assert stale_source.load_metrics.cache_hit is False
    assert stale_source.alignment_mode == "dynamic"
    assert stale_source.layout_context is not restored.layout_context
    clear_ocr_layout_source_cache()


async def test_cancelled_waiter_does_not_cancel_shared_layout_build(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_ocr_layout_source_cache()
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )
    original_load = ocr_source_module.load_document_ocr_source
    entered = asyncio.Event()
    release = asyncio.Event()
    build_calls = 0

    async def blocked_load(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        entered.set()
        await release.wait()
        return await original_load(*args, **kwargs)

    monkeypatch.setattr(ocr_source_module, "load_document_ocr_source", blocked_load)
    cancelled_waiter = asyncio.create_task(
        load_pdf_backed_ocr_layout_source(session_factory, document_id=document_id)
    )
    await entered.wait()
    surviving_waiter = asyncio.create_task(
        load_pdf_backed_ocr_layout_source(session_factory, document_id=document_id)
    )
    await asyncio.sleep(0)
    cancelled_waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled_waiter
    release.set()
    shared = await surviving_waiter

    assert build_calls == 1
    assert ocr_source_module._OCR_LAYOUT_SOURCE_INFLIGHT == {}
    cached = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )
    assert cached.load_metrics.cache_hit is True
    assert cached.layout_context is shared.layout_context
    clear_ocr_layout_source_cache()


async def test_failed_layout_build_is_not_cached(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_ocr_layout_source_cache()
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )
    original_build = ocr_source_module.build_document_layout_context
    build_calls = 0

    def fail_once(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        if build_calls == 1:
            raise ValueError("layout build failed")
        return original_build(*args, **kwargs)

    monkeypatch.setattr(ocr_source_module, "build_document_layout_context", fail_once)
    with pytest.raises(ValueError, match="layout build failed"):
        await load_pdf_backed_ocr_layout_source(
            session_factory, document_id=document_id
        )

    assert ocr_source_module._OCR_LAYOUT_SOURCE_CACHE == {}
    assert ocr_source_module._OCR_LAYOUT_SOURCE_INFLIGHT == {}
    recovered = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )
    cached = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )
    assert build_calls == 2
    assert recovered.load_metrics.cache_hit is False
    assert cached.load_metrics.cache_hit is True
    clear_ocr_layout_source_cache()


async def test_cache_clear_during_build_prevents_late_snapshot_promotion(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clear_ocr_layout_source_cache()
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
        pdf_line_index_source_pdf_sha256="c" * 64,
    )
    original_load = ocr_source_module.load_document_ocr_source
    entered = asyncio.Event()
    second_entered = asyncio.Event()
    release = asyncio.Event()
    build_calls = 0

    async def blocked_load(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        entered.set()
        if build_calls == 2:
            second_entered.set()
        await release.wait()
        return await original_load(*args, **kwargs)

    monkeypatch.setattr(ocr_source_module, "load_document_ocr_source", blocked_load)
    active_build = asyncio.create_task(
        load_pdf_backed_ocr_layout_source(session_factory, document_id=document_id)
    )
    await entered.wait()
    clear_ocr_layout_source_cache()
    after_clear_build = asyncio.create_task(
        load_pdf_backed_ocr_layout_source(session_factory, document_id=document_id)
    )
    await second_entered.wait()
    assert build_calls == 2
    release.set()
    before_clear, after_clear = await asyncio.gather(active_build, after_clear_build)

    assert len(ocr_source_module._OCR_LAYOUT_SOURCE_CACHE) == 1
    assert build_calls == 2
    assert after_clear.load_metrics.cache_hit is False
    assert after_clear.layout_context is not before_clear.layout_context
    cached_after_clear = await load_pdf_backed_ocr_layout_source(
        session_factory, document_id=document_id
    )
    assert cached_after_clear.load_metrics.cache_hit is True
    assert cached_after_clear.layout_context is after_clear.layout_context
    clear_ocr_layout_source_cache()


async def test_document_ocr_source_rejects_pages_without_retained_blocks(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        blocks=[[]],
    )

    async with session_factory() as session:
        with pytest.raises(ValueError, match="retained text block"):
            await load_document_ocr_source(session, document_id=document_id)


async def test_document_ocr_source_mechanically_hydrates_canonical_persisted_blocks(
    session_factory,
) -> None:
    document_id = uuid4()
    blocks = _provider_rejected_persisted_blocks("Document text.")

    await _seed_document(
        session_factory,
        document_id=document_id,
        blocks=blocks,
    )

    async with session_factory() as session:
        source = await load_document_ocr_source(session, document_id=document_id)

    assert source.content.copy_blocks() == blocks


async def test_load_document_ocr_source_missing_document_raises_pipeline_missing(
    session_factory,
) -> None:
    async with session_factory() as session:
        with pytest.raises(DocumentPipelineDocumentMissing):
            await load_document_ocr_source(session, document_id=uuid4())


async def test_load_document_ocr_source_requires_one_time_ocr_repair_for_old_row(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        include_pdf_line_index=False,
    )

    async with session_factory() as session:
        with pytest.raises(DocumentPdfLineIndexUnavailableError, match="retry OCR"):
            await load_document_ocr_source(session, document_id=document_id)


@pytest.mark.parametrize("stale_field", ["version", "source_digest"])
async def test_load_document_ocr_source_rejects_stale_pdf_line_index(
    session_factory,
    stale_field: str,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
        pdf_line_index_version=(
            PDF_LINE_INDEX_VERSION + 1 if stale_field == "version" else None
        ),
        pdf_line_index_source_pdf_sha256=(
            "f" * 64 if stale_field == "source_digest" else None
        ),
    )

    async with session_factory() as session:
        with pytest.raises(DocumentPdfLineIndexStaleError):
            await load_document_ocr_source(session, document_id=document_id)


async def test_load_document_ocr_source_rejects_partial_pdf_line_index_metadata(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id=document_id,
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.pdf_line_index_version = None
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(DocumentPdfLineIndexInvariantError, match="partially"):
            await load_document_ocr_source(session, document_id=document_id)


async def _seed_document(
    session_factory,
    *,
    document_id: UUID,
    source_pdf: bytes | None = None,
    markdown: str = "Document text.",
    blocks: OcrBlocksPayload | None = None,
    ocr_markdown_sha256: str | None = None,
    ocr_blocks_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    include_pdf_line_index: bool = True,
    pdf_line_index_version: int | None = None,
    pdf_line_index_source_pdf_sha256: str | None = None,
) -> None:
    stored_source_pdf = (
        source_pdf if source_pdf is not None else default_ocr_source_pdf()
    )
    stored_source_pdf_sha256 = source_pdf_sha256 or "d" * 64
    line_index = build_pdf_line_index(stored_source_pdf)
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=len(stored_source_pdf),
                checksum_sha256="a" * 64,
                status=DocumentStatus.ocr_ready,
            )
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=stored_source_pdf,
            ocr_markdown=markdown,
            ocr_blocks_json=blocks
            if blocks is not None
            else [[canonical_ocr_block(markdown)]],
            ocr_markdown_sha256=ocr_markdown_sha256,
            ocr_blocks_sha256=ocr_blocks_sha256,
            source_pdf_sha256=stored_source_pdf_sha256,
        )
        if include_pdf_line_index:
            artifact.pdf_line_index_json = line_index.to_payload()
            artifact.pdf_line_index_version = (
                pdf_line_index_version
                if pdf_line_index_version is not None
                else PDF_LINE_INDEX_VERSION
            )
            artifact.pdf_line_index_source_pdf_sha256 = (
                pdf_line_index_source_pdf_sha256 or stored_source_pdf_sha256
            )
        session.add(artifact)
        await session.flush()
        if not include_pdf_line_index:
            await session.execute(
                update(DocumentArtifact)
                .where(DocumentArtifact.document_id == document_id)
                .values(
                    pdf_line_index_json=null(),
                    pdf_line_index_version=null(),
                    pdf_line_index_source_pdf_sha256=null(),
                )
            )
        await session.commit()


def _provider_rejected_persisted_blocks(content: str) -> OcrBlocksPayload:
    block = dict(canonical_ocr_block(content))
    block["persisted_app_metadata"] = {"trusted_artifact": True}
    return cast(OcrBlocksPayload, [[block]])
