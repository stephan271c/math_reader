"""Temporary, generation-fenced statement extraction checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
import json
from typing import cast
from uuid import UUID

from sqlalchemy import delete, exists, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.upsert import postgres_upsert_insert
from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.models import DocumentStatementExtractionCheckpoint
from doc_processing.extraction.chunks import MarkdownChunk
from doc_processing.extraction.contracts import (
    ExtractedStatementPayload,
    NormalizedExtractionPayload,
)
from doc_processing.llm_io.api_protocol import admit_api_protocol
from doc_processing.llm_io.text_generation import TextGenerationResult
from core.digests import canonical_json_sha256


class DocumentStatementExtractionCheckpointInvariantError(RuntimeError):
    """Raised when an app-written normalized result cannot be hydrated."""


def extraction_checkpoint_input_fingerprint(
    *,
    extraction_config_fingerprint: str,
    chunk: MarkdownChunk,
) -> str:
    """Hash the exact chunk bytes, offsets, and result-affecting config hash."""

    return canonical_json_sha256(
        {
            "schema_version": 1,
            "chunk_text": chunk.source_text,
            "source_start": chunk.start,
            "source_end": chunk.end,
            "extraction_config_fingerprint": extraction_config_fingerprint,
        },
        ensure_ascii=False,
    )


def _serialize_normalized_result(
    payload: NormalizedExtractionPayload,
) -> dict[str, object]:
    """Persist result semantics and concrete protocol without provider traces."""

    result: dict[str, object] = {"response": list(payload["response"])}
    if "api_protocol" in payload:
        result["api_protocol"] = payload["api_protocol"]
    return result


def _hydrate_normalized_result(
    result_json: object,
    *,
    document_id: UUID,
    chunk: MarkdownChunk,
) -> NormalizedExtractionPayload:
    if not isinstance(result_json, dict) or set(result_json) not in (
        {"response"},
        {"response", "api_protocol"},
    ):
        raise DocumentStatementExtractionCheckpointInvariantError(
            "Document statement extraction checkpoint invariant failed for "
            f"document_id={document_id}, chunk_id={chunk.chunk_id}: normalized "
            "result must contain only response."
        )
    response = result_json["response"]
    if not isinstance(response, list) or not all(
        isinstance(item, dict) for item in response
    ):
        raise DocumentStatementExtractionCheckpointInvariantError(
            "Document statement extraction checkpoint invariant failed for "
            f"document_id={document_id}, chunk_id={chunk.chunk_id}: response must "
            "be a list of normalized objects."
        )
    # Downstream deterministic processing reads source_file and response only.
    # Telemetry belongs to logs/metrics and is intentionally not reconstructed.
    payload: NormalizedExtractionPayload = {
        "source_file": f"{chunk.chunk_id}.md",
        "model": "checkpoint",
        "usage": {},
        "finish_reason": None,
        "reasoning": [],
        "raw_response_chars": 0,
        "response": cast(list[ExtractedStatementPayload], response),
    }
    if "api_protocol" in result_json:
        try:
            payload["api_protocol"] = admit_api_protocol(result_json["api_protocol"])
        except ValueError:
            raise DocumentStatementExtractionCheckpointInvariantError(
                "Document statement extraction checkpoint invariant failed for "
                f"document_id={document_id}, chunk_id={chunk.chunk_id}: API "
                "protocol is invalid."
            ) from None
    return payload


class DocumentStatementExtractionCheckpointStore:
    """Resume paid chunks only for one current generation and worker owner."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        document_id: UUID,
        expected_generation_id: UUID,
        expected_task_id: str | None = None,
        retention: timedelta = timedelta(hours=24),
    ) -> None:
        if retention <= timedelta(0):
            raise ValueError("Checkpoint retention must be positive.")
        self.session_factory = session_factory
        self.document_id = document_id
        self.expected_generation_id = expected_generation_id
        self.expected_task_id = expected_task_id
        self.retention = retention

    async def load_parts(
        self,
        *,
        run_key: str,
        chunks: list[MarkdownChunk],
    ) -> Mapping[str, NormalizedExtractionPayload]:
        if not chunks:
            return {}
        chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        now = datetime.now(UTC)
        async with self.session_factory() as session:
            await self._require_authority(session)
            rows = list(
                (
                    await session.scalars(
                        select(DocumentStatementExtractionCheckpoint).where(
                            DocumentStatementExtractionCheckpoint.document_id
                            == self.document_id,
                            DocumentStatementExtractionCheckpoint.pipeline_generation_id
                            == self.expected_generation_id,
                            DocumentStatementExtractionCheckpoint.chunk_id.in_(
                                list(chunks_by_id)
                            ),
                            DocumentStatementExtractionCheckpoint.expires_at > now,
                        )
                    )
                ).all()
            )

        payloads: dict[str, NormalizedExtractionPayload] = {}
        for row in rows:
            if row.normalized_result_json is None:
                continue
            chunk = chunks_by_id[row.chunk_id]
            expected_fingerprint = extraction_checkpoint_input_fingerprint(
                extraction_config_fingerprint=run_key,
                chunk=chunk,
            )
            if row.input_fingerprint != expected_fingerprint:
                continue
            payloads[row.chunk_id] = _hydrate_normalized_result(
                row.normalized_result_json,
                document_id=self.document_id,
                chunk=chunk,
            )
        return payloads

    async def store_raw_response(
        self,
        *,
        run_key: str,
        chunk: MarkdownChunk,
        completion: TextGenerationResult,
    ) -> None:
        """Commit each paid response before parsing it; raw-only rows cannot resume."""

        fingerprint = extraction_checkpoint_input_fingerprint(
            extraction_config_fingerprint=run_key, chunk=chunk
        )
        async with self.session_factory() as session:
            await self._require_authority(session, lock=True)
            row = await session.get(
                DocumentStatementExtractionCheckpoint,
                (self.document_id, self.expected_generation_id, chunk.chunk_id),
            )
            if row is None:
                row = DocumentStatementExtractionCheckpoint(
                    document_id=self.document_id,
                    pipeline_generation_id=self.expected_generation_id,
                    chunk_id=chunk.chunk_id,
                )
                session.add(row)
            attempts = json.loads(row.raw_responses) if row.raw_responses else []
            attempts.append(asdict(completion))
            row.raw_responses = json.dumps(attempts, ensure_ascii=True)
            row.input_fingerprint = fingerprint
            row.normalized_result_json = None
            row.expires_at = datetime.now(UTC) + self.retention
            await session.commit()

    async def store_part(
        self,
        *,
        run_key: str,
        chunk: MarkdownChunk,
        payload: NormalizedExtractionPayload,
    ) -> None:
        values = {
            "input_fingerprint": extraction_checkpoint_input_fingerprint(
                extraction_config_fingerprint=run_key,
                chunk=chunk,
            ),
            "normalized_result_json": _serialize_normalized_result(payload),
            "expires_at": datetime.now(UTC) + self.retention,
        }
        async with self.session_factory() as session:
            await self._require_authority(session, lock=True)
            statement = postgres_upsert_insert(
                DocumentStatementExtractionCheckpoint,
            ).values(
                document_id=self.document_id,
                pipeline_generation_id=self.expected_generation_id,
                chunk_id=chunk.chunk_id,
                **values,
            )
            await session.execute(
                statement.on_conflict_do_update(
                    index_elements=[
                        DocumentStatementExtractionCheckpoint.__table__.c.document_id,
                        DocumentStatementExtractionCheckpoint.__table__.c.pipeline_generation_id,
                        DocumentStatementExtractionCheckpoint.__table__.c.chunk_id,
                    ],
                    set_={key: getattr(statement.excluded, key) for key in values},
                )
            )
            await session.commit()

    async def _require_authority(
        self,
        session: AsyncSession,
        *,
        lock: bool = False,
    ) -> None:
        await DocumentPipelineStateService(session).require_statement_extraction_owner(
            document_id=self.document_id,
            expected_generation_id=self.expected_generation_id,
            expected_task_id=self.expected_task_id,
            lock=lock,
        )


async def delete_expired_processing_checkpoints(
    session: AsyncSession,
    *,
    cutoff: datetime,
) -> tuple[int, int]:
    """Bound abandoned extraction and TeX input residue by explicit expiry."""

    from app.documents.models import DocumentTexSourceCheckpoint
    from app.documents.enums import DocumentStatus
    from app.documents.models import Document

    active_statement_owner = exists(
        select(Document.id).where(
            Document.id == DocumentStatementExtractionCheckpoint.document_id,
            Document.pipeline_generation_id
            == DocumentStatementExtractionCheckpoint.pipeline_generation_id,
            Document.status == DocumentStatus.statements_pending,
            Document.statement_extraction_task_id.is_not(None),
            Document.statement_extraction_lease_expires_at > cutoff,
        )
    )

    statement_result = await session.execute(
        delete(DocumentStatementExtractionCheckpoint).where(
            DocumentStatementExtractionCheckpoint.expires_at <= cutoff,
            ~active_statement_owner,
        )
    )
    active_tex_owner = exists(
        select(Document.id).where(
            Document.id == DocumentTexSourceCheckpoint.document_id,
            Document.pipeline_generation_id
            == DocumentTexSourceCheckpoint.pipeline_generation_id,
            Document.status == DocumentStatus.statements_pending,
            Document.statement_extraction_task_id.is_not(None),
            Document.statement_extraction_lease_expires_at > cutoff,
        )
    )
    tex_result = await session.execute(
        delete(DocumentTexSourceCheckpoint).where(
            DocumentTexSourceCheckpoint.expires_at <= cutoff,
            ~active_tex_owner,
        )
    )
    from app.db.results import dml_rowcount

    return dml_rowcount(statement_result), dml_rowcount(tex_result)
