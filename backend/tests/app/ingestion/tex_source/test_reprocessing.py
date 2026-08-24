from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

import app.ingestion.tex_source as tex_source_module
import doc_processing.tex_source.extraction as tex_extraction_module
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.document_pipeline.state import (
    DocumentPipelineGenerationStaleError,
    DocumentPipelineStateService,
    StatementExtractionOwnershipLostError,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentTexSourceCheckpoint
from app.ingestion.tex_source import OptionalTexSourceFailure, load_document_tex_result
from doc_processing.arxiv import ArxivSourceFetch, ArxivSourceMagicType
from tests.app.ingestion.tex_source.scenarios import _seed_arxiv_source
from tests.ocr_fixtures import canonical_ocr_payload


async def test_checkpoint_read_holds_statement_owner_lock(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="True.",
        ocr_blocks_json=canonical_ocr_payload("True.", index=1),
    )
    await _seed_arxiv_source(
        session_factory,
        document_id,
        payload=(
            rb"\documentclass{article}\begin{document}"
            rb"\begin{theorem}True.\end{theorem}\end{document}"
        ),
    )
    original_require_authority = tex_source_module._require_checkpoint_authority
    observed_locks: list[bool] = []

    async def require_authority(*args, **kwargs):
        observed_locks.append(kwargs.get("lock", False))
        return await original_require_authority(*args, **kwargs)

    monkeypatch.setattr(
        tex_source_module,
        "_require_checkpoint_authority",
        require_authority,
    )

    assert await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_compilation_enabled=False,
    )
    assert observed_locks == [True]


async def test_deliberate_second_load_reprocesses_the_document(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    source_payload = (
        rb"\documentclass{article}\begin{document}"
        rb"\begin{theorem}Stable theorem.\end{theorem}\end{document}"
    )
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Stable theorem.",
        ocr_blocks_json=canonical_ocr_payload("Stable theorem.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=source_payload)
    analysis_calls = 0
    original_analyze = tex_extraction_module._analyze_source_tree

    def counted_analyze(*args, **kwargs):
        nonlocal analysis_calls
        analysis_calls += 1
        return original_analyze(*args, **kwargs)

    monkeypatch.setattr(tex_extraction_module, "_analyze_source_tree", counted_analyze)

    first = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_compilation_enabled=False,
    )
    second = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_compilation_enabled=False,
    )

    assert first is not None and second is not None
    assert [statement.raw_tex for statement in first.statements] == ["Stable theorem."]
    assert second.statements == first.statements
    assert analysis_calls == 2


async def test_fresh_generation_discards_source_then_refetches_exact_identity(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_payload = (
        rb"\documentclass{article}\begin{document}"
        rb"\begin{theorem}Stable theorem.\end{theorem}\end{document}"
    )
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Stable theorem.",
        ocr_blocks_json=canonical_ocr_payload("Stable theorem.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=source_payload)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        original_generation = document.pipeline_generation_id

    result = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        expected_generation_id=original_generation,
        aux_compilation_enabled=False,
    )
    assert result is not None

    async with session_factory() as session:
        next_generation = await DocumentPipelineStateService(
            session
        ).begin_fresh_pipeline_generation(document_id)
        await session.commit()

    assert next_generation != original_generation
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.statements_pending
        assert (
            await session.scalar(
                select(DocumentTexSourceCheckpoint).where(
                    DocumentTexSourceCheckpoint.document_id == document_id
                )
            )
            is None
        )
        await session.commit()

    fetched_identifiers = []

    async def fetch_once(identifier, *, settings):
        del settings
        fetched_identifiers.append(identifier)
        return ArxivSourceFetch.downloaded(
            source_payload,
            magic_type=ArxivSourceMagicType.tex,
        )

    monkeypatch.setattr("app.ingestion.tex_source.fetch_arxiv_source_once", fetch_once)
    reprocessed = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        expected_generation_id=next_generation,
        aux_compilation_enabled=False,
    )
    assert reprocessed is not None
    assert [statement.raw_tex for statement in reprocessed.statements] == [
        "Stable theorem."
    ]
    assert [identifier.source_url for identifier in fetched_identifiers] == [
        "https://arxiv.org/e-print/2012.40012v1"
    ]
    async with session_factory() as session:
        checkpoint = await session.scalar(
            select(DocumentTexSourceCheckpoint).where(
                DocumentTexSourceCheckpoint.document_id == document_id
            )
        )
        assert checkpoint is not None
        assert checkpoint.pipeline_generation_id == next_generation
        assert await ArxivDocumentSourceRepository(session).get(document_id) is not None


async def test_expired_checkpoint_is_replaced_by_one_exact_source_fetch(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Replacement theorem.",
        ocr_blocks_json=canonical_ocr_payload("Replacement theorem.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=b"expired-source")
    replacement = (
        rb"\documentclass{article}\begin{document}"
        rb"\begin{theorem}Replacement theorem.\end{theorem}\end{document}"
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        generation_id = document.pipeline_generation_id
        checkpoint = await session.get(
            DocumentTexSourceCheckpoint,
            {
                "document_id": document_id,
                "pipeline_generation_id": generation_id,
            },
        )
        assert checkpoint is not None
        checkpoint.expires_at = datetime.now(UTC) - timedelta(seconds=1)
        await session.commit()

    fetch_count = 0

    async def fetch_once(identifier, *, settings):
        nonlocal fetch_count
        del identifier, settings
        fetch_count += 1
        return ArxivSourceFetch.downloaded(
            replacement,
            magic_type=ArxivSourceMagicType.tex,
        )

    monkeypatch.setattr("app.ingestion.tex_source.fetch_arxiv_source_once", fetch_once)
    result = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        expected_generation_id=generation_id,
        aux_compilation_enabled=False,
    )

    assert result is not None
    assert fetch_count == 1
    assert [statement.raw_tex for statement in result.statements] == [
        "Replacement theorem."
    ]
    async with session_factory() as session:
        checkpoint = await session.get(
            DocumentTexSourceCheckpoint,
            {
                "document_id": document_id,
                "pipeline_generation_id": generation_id,
            },
        )
        assert checkpoint is not None
        assert checkpoint.source_archive == replacement


@pytest.mark.parametrize(
    "source",
    [
        ArxivSourceFetch.unavailable("source_http_404"),
        ArxivSourceFetch.unavailable("source_archive_invalid_or_oversized"),
        ArxivSourceFetch.transient("source_request_failed"),
    ],
    ids=("not_found", "invalid_archive", "timeout"),
)
async def test_source_refetch_failure_falls_back_without_retry_state(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
    source: ArxivSourceFetch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="PDF-only statement.",
        ocr_blocks_json=canonical_ocr_payload("PDF-only statement.", index=1),
    )
    await _seed_arxiv_source(
        session_factory,
        document_id,
        source=source,
        stage_checkpoint=False,
    )
    fetch_count = 0

    async def fetch_once(identifier, *, settings):
        nonlocal fetch_count
        del identifier, settings
        fetch_count += 1
        return source

    monkeypatch.setattr("app.ingestion.tex_source.fetch_arxiv_source_once", fetch_once)
    with pytest.raises(OptionalTexSourceFailure) as raised:
        await load_document_tex_result(session_factory, document_id=document_id)

    assert fetch_count == 1
    assert raised.value.reason == "unavailable_source"
    async with session_factory() as session:
        assert (
            await session.scalar(
                select(DocumentTexSourceCheckpoint).where(
                    DocumentTexSourceCheckpoint.document_id == document_id
                )
            )
            is None
        )


async def test_generation_change_fences_in_flight_source_fetch_publication(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement.",
        ocr_blocks_json=canonical_ocr_payload("Statement.", index=1),
    )
    await _seed_arxiv_source(
        session_factory,
        document_id,
        stage_checkpoint=False,
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        stale_generation_id = document.pipeline_generation_id

    async def replace_generation_then_finish(identifier, *, settings):
        del identifier, settings
        async with session_factory() as session:
            await DocumentPipelineStateService(session).begin_fresh_pipeline_generation(
                document_id
            )
            await session.commit()
        return ArxivSourceFetch.downloaded(
            rb"\documentclass{article}",
            magic_type=ArxivSourceMagicType.tex,
        )

    monkeypatch.setattr(
        "app.ingestion.tex_source.fetch_arxiv_source_once",
        replace_generation_then_finish,
    )
    with pytest.raises(DocumentPipelineGenerationStaleError):
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            expected_generation_id=stale_generation_id,
            aux_compilation_enabled=False,
        )

    async with session_factory() as session:
        assert (
            await session.scalar(
                select(DocumentTexSourceCheckpoint).where(
                    DocumentTexSourceCheckpoint.document_id == document_id
                )
            )
            is None
        )


async def test_replaced_worker_cannot_publish_in_flight_source_fetch(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement.",
        ocr_blocks_json=canonical_ocr_payload("Statement.", index=1),
    )
    await _seed_arxiv_source(
        session_factory,
        document_id,
        stage_checkpoint=False,
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        generation_id = document.pipeline_generation_id
        document.status = DocumentStatus.statements_pending
        document.statement_extraction_task_id = "stale-task"
        document.statement_extraction_lease_expires_at = datetime.now(UTC) + timedelta(
            minutes=5
        )
        await session.commit()

    async def replace_owner_then_finish(identifier, *, settings):
        del identifier, settings
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            document.statement_extraction_task_id = "replacement-task"
            await session.commit()
        return ArxivSourceFetch.downloaded(
            rb"\documentclass{article}",
            magic_type=ArxivSourceMagicType.tex,
        )

    monkeypatch.setattr(
        "app.ingestion.tex_source.fetch_arxiv_source_once",
        replace_owner_then_finish,
    )
    with pytest.raises(StatementExtractionOwnershipLostError):
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            expected_generation_id=generation_id,
            expected_task_id="stale-task",
            aux_compilation_enabled=False,
        )

    async with session_factory() as session:
        assert (
            await session.scalar(
                select(DocumentTexSourceCheckpoint).where(
                    DocumentTexSourceCheckpoint.document_id == document_id
                )
            )
            is None
        )
