from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

import pymupdf
import pytest
from sqlalchemy import select

from app.core.config import PipelineDiagnosticDetail, Settings
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentStatementExtractionPart,
)
from app.ingestion.statements import StatementExtractionService
from app.observability.models import ObservabilityEvent
from app.rag.config import app_rag_chunking_config
from app.rag.indexing import RAGIndexingService
from app.rag.models import DocumentChunk
from app.rag.ownership import RAGExecutionFence, RAGWorkRepository
from app.statement_index.repository import (
    StatementIndexRepository,
    serialize_statement_index_record,
)
from app.statement_index.schemas import statement_source_span_offsets
from doc_processing.extraction import extraction_runner
from doc_processing.extraction.chunks import build_markdown_chunks
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    NormalizedExtractionPayload,
    StatementPipelineConfig,
)
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    PdfLineIndex,
    build_pdf_line_index,
)
from doc_processing.llm_io.jobs import load_prompt_file
from doc_processing.selection.alignment import iter_alignment_page_shards
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime
from tests.ocr_source_fixtures import (
    ocr_1000_bbox_from_pdf_bbox,
    ocr_text_block,
)


_FIXTURE_PATH = (
    Path(__file__).resolve().parents[2]
    / "fixtures"
    / "statement_location_replay"
    / "synthetic_replay.json"
)


def _load_fixture() -> dict[str, Any]:
    fixture = json.loads(_FIXTURE_PATH.read_text())
    assert fixture["fixture_schema_version"] == 1
    return fixture


def _build_source_pdf(lines: list[str]) -> bytes:
    document = pymupdf.open()
    try:
        page = document.new_page(width=612, height=792)
        y = 72.0
        for line in lines:
            page.insert_text((48, y), line, fontsize=11)
            y += 24.0
        return document.tobytes()
    finally:
        document.close()


def _build_synthetic_layout(
    *,
    markdown: str,
    lines: list[str],
    generation_id: UUID,
) -> tuple[bytes, OcrBlocksPayload, PdfLineIndex, list[Any]]:
    source_pdf = _build_source_pdf(lines)
    line_index = build_pdf_line_index(source_pdf)
    assert [line.text for line in line_index.lines] == lines

    blocks: OcrBlocksPayload = [
        [
            ocr_text_block(
                index=index,
                content=line.text,
                bbox_2d=ocr_1000_bbox_from_pdf_bbox(
                    line_index,
                    line.bbox_2d,
                    page_index=line.page_index,
                ),
            )
            for index, line in enumerate(line_index.lines)
        ]
    ]
    source = AlignmentSourceSnapshot(
        pipeline_generation_id=generation_id,
        content=CanonicalOcrContent(markdown=markdown, blocks=blocks),
    )
    shards = list(
        iter_alignment_page_shards(
            document_id="synthetic-statement-location-replay",
            source=source,
            pdf_line_index=line_index,
        )
    )
    return source_pdf, blocks, line_index, shards


async def _seed_replay(
    session_factory,
    *,
    fixture: dict[str, Any],
    run_key: str,
) -> tuple[UUID, UUID]:
    document_id = uuid4()
    generation_id = uuid4()
    markdown = cast(str, fixture["markdown"])
    lines = cast(list[str], fixture["source_lines"])
    source_pdf, blocks, line_index, shards = _build_synthetic_layout(
        markdown=markdown,
        lines=lines,
        generation_id=generation_id,
    )
    chunks = build_markdown_chunks(markdown, limit=fixture["chunk_limit"])
    assert len(chunks) == 1
    chunk = chunks[0]

    payload: NormalizedExtractionPayload = {
        "source_file": "synthetic.md",
        "model": "synthetic-fixture-model",
        "usage": {},
        "finish_reason": "stop",
        "reasoning": [],
        "raw_response_chars": 0,
        "response": fixture["extraction_response"],
    }

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                pipeline_generation_id=generation_id,
                title="Synthetic statement-location replay",
                original_filename="synthetic-statement-location.pdf",
                file_size=len(source_pdf),
                checksum_sha256=hashlib.sha256(source_pdf).hexdigest(),
                status=DocumentStatus.statements_pending,
            )
        )
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=source_pdf,
                ocr_markdown=markdown,
                ocr_blocks_json=blocks,
                pdf_line_index_json=line_index.to_payload(),
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
                ocr_revision=1,
            )
        )
        session.add(
            DocumentStatementExtractionPart(
                document_id=document_id,
                run_key=run_key,
                chunk_id=chunk.chunk_id,
                source_start=chunk.start,
                source_end=chunk.end,
                payload_json=payload,
            )
        )
        for shard in shards:
            session.add(
                DocumentAlignmentPage(
                    document_id=document_id,
                    page_index=shard.page_index,
                    alignment_version=shard.alignment_version,
                    pipeline_generation_id=shard.pipeline_generation_id,
                    pdf_line_count=shard.pdf_line_count,
                    mapped_line_count=shard.mapped_line_count,
                    markdown_start_offset=shard.markdown_start_offset,
                    markdown_end_offset=shard.markdown_end_offset,
                    markdown_start_line=shard.markdown_start_line,
                    markdown_end_line=shard.markdown_end_line,
                    confidence=shard.confidence,
                    alignment_json=shard.alignment_json,
                )
            )
        await session.commit()
    return document_id, generation_id


async def _admit_and_claim_rag(
    session_factory,
    *,
    document_id: UUID,
    generation_id: UUID,
) -> RAGExecutionFence:
    async with session_factory() as session:
        work = RAGWorkRepository(session)
        admission = await work.admit_prepared_handoff(
            document_id,
            expected_generation_id=generation_id,
        )
        assert admission is not None
        await session.commit()
        assert await work.claim(
            document_id,
            run_token=admission.run_token,
            expected_generation_id=generation_id,
        )
        await session.commit()
    return RAGExecutionFence(
        document_id=document_id,
        pipeline_generation_id=generation_id,
        run_token=admission.run_token,
    )


def _canonical_span(location: Any) -> tuple[int, int]:
    assert location is not None
    canonical = [atom for atom in location.atoms if atom.canonical]
    assert len(canonical) == 1
    return canonical[0].span.start, canonical[0].span.end


@pytest.mark.timeout(120)
async def test_synthetic_cached_location_replay_reaches_indexed_without_providers(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture = _load_fixture()
    markdown = cast(str, fixture["markdown"])
    chunk_limit = cast(int, fixture["chunk_limit"])
    extraction = ExtractionConfig(
        provider="llm",
        model="synthetic-fixture-model",
        custom_llm_provider="openai",
        base_url=None,
    )
    prompt = load_prompt_file(extraction.prompt_file)
    run_key = extraction_runner.build_extraction_run_key(
        markdown_text=markdown,
        chunk_limit=chunk_limit,
        system_prompt=prompt,
        config=extraction,
    )

    provider_calls = 0

    def fail_provider(*_args: object, **_kwargs: object) -> None:
        nonlocal provider_calls
        provider_calls += 1
        raise AssertionError("the synthetic replay must remain provider-free")

    for name in ("get_client", "send_llm_request", "run_llm_jobs"):
        monkeypatch.setattr(extraction_runner, name, fail_provider)

    document_id, generation_id = await _seed_replay(
        session_factory,
        fixture=fixture,
        run_key=run_key,
    )
    settings = Settings(
        _env_file=None,
        tex_aux_compilation_enabled=False,
        llm_usage_logging_enabled=False,
        diagnostic_event_persistence_enabled=True,
        pipeline_diagnostic_detail=PipelineDiagnosticDetail.STANDARD,
        pgvector_dimensions=2,
    )
    statement_count = await StatementExtractionService(
        session_factory,
        settings=settings,
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=generation_id,
        config=StatementPipelineConfig(
            extraction_chunk_limit=chunk_limit,
            extraction=extraction,
        ),
    )

    expected_statements = fixture["extraction_response"]
    assert provider_calls == 0
    assert statement_count == len(expected_statements) == 3

    async with session_factory() as session:
        rows = await StatementIndexRepository(session).list_all_by_document(
            document_id=document_id
        )
        records = [serialize_statement_index_record(row) for row in rows]
        rag_sources = await StatementIndexRepository(
            session
        ).list_rag_sources_by_document(document_id=document_id)
        cache_event = await session.scalar(
            select(ObservabilityEvent)
            .where(
                ObservabilityEvent.event_type
                == "document_pipeline.statement_extraction.cache_summary.completed"
            )
            .order_by(ObservabilityEvent.created_at.desc())
        )

    assert cache_event is not None
    assert cache_event.payload_json["cached_chunk_count"] == 1
    assert cache_event.payload_json["uncached_chunk_count"] == 0
    assert [record.statement_index for record in records] == [0, 1, 2]
    assert [record.statement_type for record in records] == [
        "Definition",
        "Theorem",
        "Example",
    ]
    assert [record.author_label for record in records] == ["1", "2", "3"]
    assert [list(record.references) for record in records] == [[], [0], [1]]
    assert [list(record.used_by) for record in records] == [[1], [2], []]

    for record, expected in zip(records, expected_statements, strict=True):
        statement_text = expected["statement"]
        statement_start = markdown.index(statement_text)
        statement_span = (statement_start, statement_start + len(statement_text))
        assert statement_source_span_offsets(record.source_span) == statement_span
        assert _canonical_span(record.statement_location) == statement_span
        assert record.statement_location is not None
        assert any(
            atom.pdf_regions or atom.line_regions
            for atom in record.statement_location.atoms
        )

        proof_text = expected["proof"]
        if proof_text is None:
            assert statement_source_span_offsets(record.proof_source_span) == (
                None,
                None,
            )
            assert record.proof_location is None
        else:
            proof_start = markdown.index(proof_text)
            proof_span = (proof_start, proof_start + len(proof_text))
            assert statement_source_span_offsets(record.proof_source_span) == proof_span
            assert _canonical_span(record.proof_location) == proof_span
            assert record.proof_location is not None
            assert any(
                atom.pdf_regions or atom.line_regions
                for atom in record.proof_location.atoms
            )

    assert len(rag_sources) == statement_count
    for record, rag_source in zip(records, rag_sources, strict=True):
        assert rag_source.statement_index == record.statement_index
        assert rag_source.statement_location == record.statement_location
        assert rag_source.proof_location == record.proof_location

    embedded_texts: list[str] = []

    def embed_texts(texts: list[str], **_kwargs: object) -> list[list[float]]:
        embedded_texts.extend(texts)
        return [[float(index), 1.0] for index, _text in enumerate(texts)]

    fence = await _admit_and_claim_rag(
        session_factory,
        document_id=document_id,
        generation_id=generation_id,
    )
    result = await RAGIndexingService(
        session_factory,
        settings=settings,
        embedding_runtime=StubEmbeddingRuntime(
            embed_texts=cast(Callable[..., Any], embed_texts)
        ),
    ).run_rag_chunking(
        config=app_rag_chunking_config(settings),
        fence=fence,
    )
    assert embedded_texts == [chunk.text for chunk in result.chunks]
    assert result.location_atoms.canonical_atom_count == 4
    assert result.location_atoms.best_effort_atom_count == 0
    assert result.location_atoms.statement_atom_count == 3
    assert result.location_atoms.proof_atom_count == 1
    assert result.statement_span_validation.accepted_count == 3
    assert result.statement_span_validation.skipped_count == 0

    associated_indices = {
        index for chunk in result.chunks for index in (chunk.statement_indices or ())
    }
    assert associated_indices == {0, 1, 2}

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        persisted_chunks = list(
            (
                await session.scalars(
                    select(DocumentChunk)
                    .where(DocumentChunk.document_id == document_id)
                    .order_by(DocumentChunk.chunk_id)
                )
            ).all()
        )

    assert document is not None
    assert artifact is not None
    assert document.status == DocumentStatus.indexed
    assert document.rag_indexing_state == RAGIndexingState.completed
    assert persisted_chunks
    assert all(chunk.embedding is not None for chunk in persisted_chunks)
    assert artifact.rag_manifest_json is not None
    assert artifact.rag_manifest_json["location_atoms"] == (
        result.location_atoms.to_manifest_metadata()
    )
