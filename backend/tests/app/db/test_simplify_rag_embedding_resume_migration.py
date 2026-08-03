from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from alembic import command
import sqlalchemy as sa
from sqlalchemy import inspect

from tests.app.db.migration_test_support import migration_database


def test_simplified_rag_migration_invalidates_only_incomplete_checkpoints(
    tmp_path: Path,
    monkeypatch,
) -> None:
    with migration_database(tmp_path, monkeypatch, "simplified-rag.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0062_generation_owned_ocr_alignment")
        metadata = sa.MetaData()
        documents = sa.Table("documents", metadata, autoload_with=engine)
        artifacts = sa.Table("document_artifacts", metadata, autoload_with=engine)
        chunks = sa.Table("document_chunks", metadata, autoload_with=engine)

        interrupted_id = uuid4().hex
        completed_id = uuid4().hex
        statement_id = uuid4().hex
        statement_progress = {
            "phase": "statement_extraction",
            "completed": 10,
            "total": 20,
            "unit": "parts",
        }
        now = datetime.now(UTC)
        with engine.begin() as connection:
            connection.execute(
                documents.insert(),
                [
                    _document_row(
                        document_id=interrupted_id,
                        generation_id=uuid4().hex,
                        status="indexing_pending",
                        rag_state="active",
                        now=now,
                    ),
                    _document_row(
                        document_id=completed_id,
                        generation_id=uuid4().hex,
                        status="indexed",
                        rag_state="completed",
                        now=now,
                    ),
                    _document_row(
                        document_id=statement_id,
                        generation_id=uuid4().hex,
                        status="statement_extraction_failed",
                        rag_state=None,
                        progress=statement_progress,
                        now=now,
                    ),
                ],
            )
            connection.execute(
                artifacts.insert().values(document_id=completed_id, ocr_revision=0)
            )
            connection.execute(
                chunks.insert(),
                [
                    _chunk_row(
                        document_id=interrupted_id,
                        chunk_id="partial",
                        now=now,
                    ),
                    _chunk_row(
                        document_id=completed_id,
                        chunk_id="published",
                        now=now,
                    ),
                ],
            )

        command.upgrade(config, "head")

        document_columns = {
            column["name"] for column in inspect(engine).get_columns("documents")
        }
        assert "rag_embedding_plan_key" in document_columns
        assert "rag_indexing_plan_sha256" not in document_columns
        assert "accepts_legacy_pipeline_tasks" not in document_columns
        assert (
            not {
                "rag_indexing_owner_task_id",
                "rag_indexing_celery_task_id",
                "rag_indexing_dispatch_token",
                "rag_indexing_request_id",
            }
            & document_columns
        )

        with engine.connect() as connection:
            remaining_chunks = set(
                connection.execute(sa.select(chunks.c.chunk_id)).scalars()
            )
            completed_artifact = connection.scalar(
                sa.select(artifacts.c.document_id).where(
                    artifacts.c.document_id == completed_id
                )
            )
            interrupted = connection.execute(
                sa.select(
                    documents.c.status,
                    documents.c.rag_indexing_state,
                    documents.c.rag_indexing_lease_expires_at,
                ).where(documents.c.id == interrupted_id)
            ).one()
            preserved_statement_progress = connection.scalar(
                sa.select(documents.c.processing_progress_json).where(
                    documents.c.id == statement_id
                )
            )

        assert remaining_chunks == {"published"}
        assert completed_artifact == completed_id
        assert interrupted.status == "indexing_failed"
        assert interrupted.rag_indexing_state == "interrupted"
        assert interrupted.rag_indexing_lease_expires_at is None
        assert preserved_statement_progress == statement_progress


def _document_row(
    *,
    document_id,
    generation_id,
    status: str,
    rag_state: str | None,
    progress: dict[str, object] | None = None,
    now: datetime,
) -> dict[str, object]:
    return {
        "id": document_id,
        "title": status,
        "original_filename": f"{status}.pdf",
        "file_size": 1,
        "checksum_sha256": "a" * 64,
        "pipeline_generation_id": generation_id,
        "status": status,
        "rag_indexing_state": rag_state,
        "rag_indexing_run_token": uuid4().hex,
        "rag_indexing_plan_sha256": "b" * 64,
        "rag_indexing_lease_expires_at": now,
        "processing_progress_json": progress,
        "created_at": now,
        "updated_at": now,
    }


def _chunk_row(
    *,
    document_id,
    chunk_id: str,
    now: datetime,
) -> dict[str, object]:
    return {
        "id": uuid4().hex,
        "document_id": document_id,
        "chunk_id": chunk_id,
        "text": chunk_id,
        "search_text": chunk_id,
        "is_oversized": False,
        "created_at": now,
        "updated_at": now,
    }
