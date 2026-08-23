from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import select

from app.documents.enums import DocumentStatus
from app.documents.models import (
    Document,
    DocumentStatementExtractionCheckpoint,
    DocumentTexSourceCheckpoint,
)
from app.ingestion.maintenance import prune_expired_processing_checkpoints


async def test_processing_checkpoint_prune_deletes_only_expired_rows(
    session_factory,
    app_factory,
) -> None:
    expired_document_id = await app_factory.create_document()
    live_document_id = await app_factory.create_document()
    active_document_id = await app_factory.create_document()
    cutoff = datetime.now(UTC)
    async with session_factory() as session:
        expired_document = await session.get(Document, expired_document_id)
        live_document = await session.get(Document, live_document_id)
        active_document = await session.get(Document, active_document_id)
        assert expired_document is not None
        assert live_document is not None
        assert active_document is not None
        active_document.status = DocumentStatus.statements_pending
        active_document.statement_extraction_task_id = "active-task"
        active_document.statement_extraction_lease_expires_at = cutoff + timedelta(
            minutes=1
        )
        session.add_all(
            [
                DocumentStatementExtractionCheckpoint(
                    document_id=expired_document_id,
                    pipeline_generation_id=expired_document.pipeline_generation_id,
                    chunk_id="chunk_expired",
                    input_fingerprint="a" * 64,
                    normalized_result_json={"response": []},
                    expires_at=cutoff - timedelta(seconds=1),
                ),
                DocumentStatementExtractionCheckpoint(
                    document_id=live_document_id,
                    pipeline_generation_id=live_document.pipeline_generation_id,
                    chunk_id="chunk_live",
                    input_fingerprint="b" * 64,
                    normalized_result_json={"response": []},
                    expires_at=cutoff + timedelta(hours=1),
                ),
                DocumentStatementExtractionCheckpoint(
                    document_id=active_document_id,
                    pipeline_generation_id=active_document.pipeline_generation_id,
                    chunk_id="chunk_active_expired",
                    input_fingerprint="e" * 64,
                    normalized_result_json={"response": []},
                    expires_at=cutoff - timedelta(hours=1),
                ),
                DocumentTexSourceCheckpoint(
                    document_id=expired_document_id,
                    pipeline_generation_id=expired_document.pipeline_generation_id,
                    input_fingerprint="c" * 64,
                    source_archive=b"expired",
                    source_magic_type="tex",
                    expires_at=cutoff - timedelta(seconds=1),
                ),
                DocumentTexSourceCheckpoint(
                    document_id=live_document_id,
                    pipeline_generation_id=live_document.pipeline_generation_id,
                    input_fingerprint="d" * 64,
                    source_archive=b"live",
                    source_magic_type="tex",
                    expires_at=cutoff + timedelta(hours=1),
                ),
                DocumentTexSourceCheckpoint(
                    document_id=active_document_id,
                    pipeline_generation_id=active_document.pipeline_generation_id,
                    input_fingerprint="f" * 64,
                    source_archive=b"active",
                    source_magic_type="tex",
                    expires_at=cutoff - timedelta(hours=1),
                ),
            ]
        )
        await session.commit()

    result = await prune_expired_processing_checkpoints(
        session_factory,
        cutoff=cutoff,
    )

    assert result.extraction_checkpoints_deleted == 1
    assert result.tex_source_checkpoints_deleted == 1
    async with session_factory() as session:
        statement_rows = list(
            await session.scalars(select(DocumentStatementExtractionCheckpoint))
        )
        tex_rows = list(await session.scalars(select(DocumentTexSourceCheckpoint)))
    assert {row.chunk_id for row in statement_rows} == {
        "chunk_live",
        "chunk_active_expired",
    }
    assert {row.document_id for row in tex_rows} == {
        live_document_id,
        active_document_id,
    }
