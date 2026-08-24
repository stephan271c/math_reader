from __future__ import annotations

import ast
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import doc_processing.extraction.extraction_runner as extraction_runner_module
import pytest
from app.core.config import Settings, get_settings
from app.document_pipeline.state import (
    DocumentPipelineGenerationStaleError,
    DocumentPipelineStateService,
    OcrPublicationSourceStaleError,
    StatementExtractionOwnershipLostError,
)
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentStatementExtractionCheckpoint,
)
from app.ingestion.extraction_checkpoint import (
    DocumentStatementExtractionCheckpointStore,
    DocumentStatementExtractionCheckpointInvariantError,
)
from app.ingestion.statements import StatementExtractionService
from app.projects.models import Project, ProjectDocument
from app.rag.models import DocumentChunk
from app.statement_index import repository as statement_index_repository
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.models import DocumentStatement
from app.statement_index.queries import StatementIndexQueries
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.extraction.chunks import MarkdownChunk
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    NormalizedExtractionPayload,
    StatementPipelineConfig,
)
from doc_processing.extraction.extraction_runner import build_extraction_run_key
from doc_processing.extraction.statement_pipeline import StatementPipelineResult
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot
from sqlalchemy import select
from tests.app.document_pipeline.document_seed_helpers import seed_ocr_ready_document
from tests.app.documents.alignment.factories import current_alignment_page
from tests.app.factories import default_ocr_source_pdf
from tests.app.statement_pipeline_fakes import build_statement_pipeline_result
from tests.ocr_fixtures import canonical_ocr_payload


class _RejectDeepcopy:
    def __deepcopy__(self, memo):
        del memo
        raise AssertionError("unrelated pipeline sections must not be copied")


def _normalized_extraction_payload(
    statement_text: str,
) -> NormalizedExtractionPayload:
    return {
        "source_file": "chunk_001.md",
        "model": "test-model",
        "usage": {"prompt_tokens": 13, "completion_tokens": 8},
        "finish_reason": "stop",
        "reasoning": [{"text": "checked"}],
        "raw_response_chars": len(statement_text),
        "response": [
            {
                "type": "Theorem",
                "author_label": None,
                "system_number": None,
                "inferred": False,
                "statement": statement_text,
                "proof": None,
                "equations": [],
                "references": [
                    {
                        "raw": "Lemma 1",
                        "kind": "absolute",
                        "citation": None,
                        "target": "1",
                    }
                ],
            }
        ],
    }


async def _statement_extraction_checkpoint(
    session_factory,
    *,
    document_id,
) -> DocumentStatementExtractionCheckpointStore:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        generation_id = document.pipeline_generation_id
    return DocumentStatementExtractionCheckpointStore(
        session_factory,
        document_id=document_id,
        expected_generation_id=generation_id,
    )


async def _admit_statement_extraction(session_factory, document_id):
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.statements_pending
        generation_id = document.pipeline_generation_id
        await session.commit()
        return generation_id


def test_statement_extraction_checkpoint_has_no_normalization_parser_dependency() -> (
    None
):
    checkpoint_path = (
        Path(__file__).resolve().parents[3]
        / "app"
        / "ingestion"
        / "extraction_checkpoint.py"
    )
    tree = ast.parse(
        checkpoint_path.read_text(encoding="utf-8"), filename=str(checkpoint_path)
    )

    assert not any(
        (isinstance(node, ast.Name) and node.id == "as_normalized_extraction_payload")
        or (
            isinstance(node, ast.Attribute)
            and node.attr == "as_normalized_extraction_payload"
        )
        for node in ast.walk(tree)
    )


async def test_document_pipeline_service_stores_statement_outputs(
    session_factory, monkeypatch
) -> None:
    source_markdown = "# Doc\n\nStatement text."
    document_id = uuid4()
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown=source_markdown,
        blocks=canonical_ocr_payload("Statement text.", index=1),
        source_pdf=default_ocr_source_pdf(),
        alignment_ready=True,
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        assert artifact.source_pdf is not None
        expected_generation_id = document.pipeline_generation_id
        expected_ocr_revision = artifact.ocr_revision
        document.status = DocumentStatus.statements_pending
        await session.commit()

    stored_statement_markdown: list[str] = []
    indexed_statement_markdown: list[str] = []
    stored_projections: list[AppResolvedStatements] = []
    stored_ocr_revisions: list[int] = []
    indexed_projections: list[AppResolvedStatements] = []
    row_builder_projections: list[AppResolvedStatements] = []
    sanitized_projections: list[AppResolvedStatements] = []
    raw_resolved_subtrees: list[object] = []
    pipeline_results: list[StatementPipelineResult] = []
    original_store_statement_success = (
        DocumentPipelineStateService.store_statement_success
    )
    original_publish_for_document = StatementIndexRepository.publish_for_document
    original_build_statement_row_drafts = (
        statement_index_repository.build_statement_row_drafts
    )
    original_from_pipeline_payload = AppResolvedStatements.from_pipeline_payload

    async def spy_store_statement_success(self, *args, **kwargs):
        app_resolved_statements = kwargs["app_resolved_statements"]
        assert isinstance(app_resolved_statements, AppResolvedStatements)
        stored_statement_markdown.append(kwargs["ocr_markdown"])
        stored_projections.append(app_resolved_statements)
        stored_ocr_revisions.append(kwargs["expected_ocr_revision"])
        return await original_store_statement_success(self, *args, **kwargs)

    async def spy_publish_for_document(self, *args, **kwargs):
        app_resolved_statements = kwargs["app_resolved_statements"]
        assert isinstance(app_resolved_statements, AppResolvedStatements)
        indexed_statement_markdown.append(kwargs["ocr_markdown"])
        indexed_projections.append(app_resolved_statements)
        return await original_publish_for_document(self, *args, **kwargs)

    def spy_build_statement_row_drafts(statement_input):
        row_builder_projections.append(statement_input.app_resolved_statements)
        return original_build_statement_row_drafts(statement_input)

    def spy_from_pipeline_payload(cls, raw_payload):
        del cls
        raw_resolved_subtrees.append(raw_payload)
        projection = original_from_pipeline_payload(raw_payload)
        sanitized_projections.append(projection)
        return projection

    def reject_full_payload_materialization(self):
        del self
        raise AssertionError("statement storage must not serialize the full result")

    async def fake_run_statement_pipeline_async(**kwargs):
        assert kwargs["document_id"] == str(document_id)
        assert kwargs["markdown_text"] == source_markdown
        assert "ocr_blocks" not in kwargs
        assert "source_pdf" not in kwargs
        assert kwargs["layout_context"].bbox_index is not None
        result = build_statement_pipeline_result(
            {
                "chunking": {"chunk_count": 1, "large_debug": _RejectDeepcopy()},
                "extraction": {"processed": 1, "large_debug": _RejectDeepcopy()},
                "enrichment": {
                    "statements_total": 1,
                    "large_debug": _RejectDeepcopy(),
                },
                "resolved_statements": {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "1",
                            "system_number": "1",
                            "statement": "Statement text.",
                            "markdown_start_offset": 7,
                            "markdown_end_offset": 22,
                            "part_file": "part_001.json",
                            "part_statement_index": 0,
                            "source_chunk": "chunk_001",
                            "source_offsets": None,
                            "proof_source_offsets": None,
                            "debug_note": "drop me",
                        }
                    ],
                    "summary": {"statements_total": 1},
                },
            }
        )
        pipeline_results.append(result)
        return result

    monkeypatch.setattr(
        DocumentPipelineStateService,
        "store_statement_success",
        spy_store_statement_success,
    )
    monkeypatch.setattr(
        StatementIndexRepository,
        "publish_for_document",
        spy_publish_for_document,
    )
    monkeypatch.setattr(
        statement_index_repository,
        "build_statement_row_drafts",
        spy_build_statement_row_drafts,
    )
    monkeypatch.setattr(
        AppResolvedStatements,
        "from_pipeline_payload",
        classmethod(spy_from_pipeline_payload),
    )
    monkeypatch.setattr(
        StatementPipelineResult,
        "to_payload",
        reject_full_payload_materialization,
    )
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    service = StatementExtractionService(
        session_factory,
        settings=Settings(
            _env_file=None,
        ),
    )
    result = await service.run_statement_extraction(
        document_id=document_id,
        expected_generation_id=expected_generation_id,
        config=StatementPipelineConfig(),
    )

    projected_resolved_statements = {
        "statements": [
            {
                "index": 0,
                "type": "Theorem",
                "author_label": "1",
                "system_number": "1",
                "statement": "Statement text.",
                "markdown_start_offset": 7,
                "markdown_end_offset": 22,
            }
        ]
    }
    assert result == 1
    assert stored_statement_markdown == [source_markdown]
    assert stored_ocr_revisions == [expected_ocr_revision]
    assert indexed_statement_markdown == [source_markdown]
    assert len(sanitized_projections) == 1
    projection = sanitized_projections[0]
    assert projection.as_dict() == projected_resolved_statements
    assert raw_resolved_subtrees[0] is pipeline_results[0].resolved_statements
    assert len(stored_projections) == 1
    assert len(indexed_projections) == 1
    assert len(row_builder_projections) == 1
    assert stored_projections[0] is projection
    assert indexed_projections[0] is projection
    assert row_builder_projections[0] is projection

    async with session_factory() as session:
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )
        document = await session.get(Document, document_id)
        assert artifact is not None
        assert document is not None
        assert document.status == DocumentStatus.chunks_pending
        statement_row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        assert statement_row is not None
        assert statement_row.statement_index == 0
        assert statement_row.statement_text == "Statement text."
        assert statement_row.markdown_start_offset == 7
        assert statement_row.markdown_end_offset == 22
        stored_statements = await StatementIndexQueries(session).list_by_document(
            document_id=document_id
        )
        assert stored_statements[0].statement_text == "Statement text."


async def test_document_pipeline_service_rejects_malformed_statements_before_replacement(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        expected_generation_id = document.pipeline_generation_id

    async def fake_run_statement_pipeline_async(**kwargs):
        del kwargs
        return build_statement_pipeline_result(
            {
                "chunking": {"chunk_count": 1},
                "extraction": {"processed": 1},
                "enrichment": {"statements_total": 1},
                "resolved_statements": {
                    "statements": "malformed",
                    "summary": {"statements_total": 1},
                },
            }
        )

    async def reject_replacement(self, *args, **kwargs):
        del self, args, kwargs
        raise AssertionError("malformed statements reached destructive replacement")

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )
    monkeypatch.setattr(
        StatementIndexRepository,
        "publish_for_document",
        reject_replacement,
    )

    with pytest.raises(
        StatementIndexContractError,
        match="Resolved statements JSON statements must be a list; got str.",
    ):
        await StatementExtractionService(
            session_factory,
            settings=get_settings(),
        ).run_statement_extraction(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            config=StatementPipelineConfig(),
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.ocr_ready


async def test_document_pipeline_service_strips_nul_chars_from_statement_outputs(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown="# Doc\n\nStatement text.",
        blocks=canonical_ocr_payload("Statement text.", index=1),
        alignment_ready=True,
    )

    async def fake_run_statement_pipeline_async(**kwargs):
        assert "ocr_blocks" not in kwargs
        assert "source_pdf" not in kwargs
        assert kwargs["layout_context"].bbox_index is not None
        return build_statement_pipeline_result(
            {
                "chunking": {"chunk_count": 1},
                "extraction": {"processed": 1},
                "enrichment": {"statements_total": 1},
                "resolved_statements": {
                    "statements": [
                        {
                            "index": 0,
                            "type": "The\x00orem",
                            "author_label": "1\x00",
                            "system_number": "1\x00",
                            "statement": "Statement\x00 text.",
                            "references": [{"raw": "Bad\x00 ref", "resolved_index": 0}],
                            "used_by": [
                                {"statement_index": 0, "note": "Used\x00 later"}
                            ],
                            "markdown_start_offset": 7,
                            "markdown_end_offset": 22,
                            "debug_note": "Bad\x00 debug",
                        },
                    ],
                    "summary": {"note": "bad\x00char"},
                },
            }
        )

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    await StatementExtractionService(
        session_factory,
        settings=get_settings(),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=await _admit_statement_extraction(
            session_factory, document_id
        ),
        config=StatementPipelineConfig(),
    )

    async with session_factory() as session:
        stored = await StatementIndexQueries(session).list_by_document(
            document_id=document_id
        )
        assert stored[0].statement_text == "Statement text."
        assert stored[0].references == [0]
        assert stored[0].used_by == [0]
        assert not hasattr(stored[0], "source_offsets")
        assert not hasattr(stored[0], "debug_note")


async def test_document_pipeline_service_reports_and_clears_statement_progress(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown="# Doc\n\nStatement text.",
        blocks=canonical_ocr_payload("Statement text.", index=1),
        alignment_ready=True,
    )
    observed_progress: list[dict | None] = []

    async def capture_progress() -> None:
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            assert document is not None
            observed_progress.append(document.processing_progress_json)

    async def fake_run_statement_pipeline_async(**kwargs):
        assert "ocr_blocks" not in kwargs
        assert "source_pdf" not in kwargs
        assert kwargs["layout_context"].bbox_index is not None
        progress_callback = kwargs["progress_callback"]
        await progress_callback(0, 3)
        await capture_progress()
        await progress_callback(2, 3)
        await capture_progress()
        await kwargs["extraction_checkpoint"].store_part(
            run_key="a" * 64,
            chunk=MarkdownChunk(
                chunk_id="chunk_001",
                source_text="Statement text.",
                start=7,
                end=22,
                metadata={},
            ),
            payload=_normalized_extraction_payload("Statement text."),
        )
        return build_statement_pipeline_result(
            {
                "chunking": {"chunk_count": 3},
                "extraction": {"processed": 2},
                "enrichment": {"statements_total": 1},
                "resolved_statements": {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "1",
                            "system_number": "1",
                            "statement": "Statement text.",
                            "markdown_start_offset": 7,
                            "markdown_end_offset": 22,
                        }
                    ],
                    "summary": {},
                },
            }
        )

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )

    await StatementExtractionService(
        session_factory,
        settings=get_settings(),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=await _admit_statement_extraction(
            session_factory, document_id
        ),
        config=StatementPipelineConfig(),
    )

    assert observed_progress == [
        {
            "phase": "statement_extraction",
            "completed": 0,
            "total": 3,
        },
        {
            "phase": "statement_extraction",
            "completed": 2,
            "total": 3,
        },
    ]
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.chunks_pending
        assert document.processing_progress_json is None
        checkpoint_count = len(
            list(
                await session.scalars(
                    select(DocumentStatementExtractionCheckpoint).where(
                        DocumentStatementExtractionCheckpoint.document_id == document_id
                    )
                )
            )
        )
        assert checkpoint_count == 0


async def test_statement_extraction_checkpoint_persists_and_loads_matching_parts(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    cache = await _statement_extraction_checkpoint(
        session_factory,
        document_id=document_id,
    )
    chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Statement text.",
        start=7,
        end=22,
        metadata={},
    )
    payload = _normalized_extraction_payload("Statement text.")

    await cache.store_part(run_key="a" * 64, chunk=chunk, payload=payload)
    updated_payload = _normalized_extraction_payload("Updated statement text.")
    await cache.store_part(
        run_key="a" * 64,
        chunk=chunk,
        payload=updated_payload,
    )

    async with session_factory() as session:
        row = await session.scalar(
            select(DocumentStatementExtractionCheckpoint).where(
                DocumentStatementExtractionCheckpoint.document_id == document_id,
                DocumentStatementExtractionCheckpoint.chunk_id == "chunk_001",
            )
        )
        assert row is not None
        assert row.normalized_result_json == {"response": updated_payload["response"]}

    cached = await cache.load_parts(run_key="a" * 64, chunks=[chunk])

    assert cached["chunk_001"]["response"] == updated_payload["response"]
    assert cached["chunk_001"]["reasoning"] == []
    assert cached["chunk_001"]["usage"] == {}


async def test_statement_extraction_checkpoint_keeps_version_one_row_unreachable(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    cache = await _statement_extraction_checkpoint(
        session_factory,
        document_id=document_id,
    )
    original_chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Statement text.",
        start=7,
        end=22,
        metadata={},
    )
    changed_chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Statement next.",
        start=7,
        end=22,
        metadata={},
    )

    run_key_inputs = {
        "markdown_text": "# Doc\n\nStatement text.",
        "chunk_limit": 30_000,
        "system_prompt": "prompt",
        "config": ExtractionConfig(),
    }
    monkeypatch.setattr(
        extraction_runner_module, "EXTRACTION_CHECKPOINT_SCHEMA_VERSION", 1
    )
    version_one_key = build_extraction_run_key(**run_key_inputs)
    monkeypatch.setattr(
        extraction_runner_module, "EXTRACTION_CHECKPOINT_SCHEMA_VERSION", 2
    )
    current_key = build_extraction_run_key(**run_key_inputs)

    payload = _normalized_extraction_payload("Statement text.")
    await cache.store_part(
        run_key=version_one_key,
        chunk=original_chunk,
        payload=payload,
    )

    current_run = await cache.load_parts(
        run_key=current_key,
        chunks=[changed_chunk],
    )
    async with session_factory() as session:
        version_one_row = await session.scalar(
            select(DocumentStatementExtractionCheckpoint).where(
                DocumentStatementExtractionCheckpoint.document_id == document_id,
                DocumentStatementExtractionCheckpoint.chunk_id == "chunk_001",
            )
        )

    assert current_key != version_one_key
    assert current_run == {}
    assert version_one_row is not None


async def test_statement_extraction_checkpoint_ignores_offset_mismatch_before_hydration(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    cache = await _statement_extraction_checkpoint(
        session_factory,
        document_id=document_id,
    )
    original_chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Statement text.",
        start=7,
        end=22,
        metadata={},
    )
    changed_chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Statement text.",
        start=8,
        end=23,
        metadata={},
    )
    run_key = "c" * 64
    await cache.store_part(
        run_key=run_key,
        chunk=original_chunk,
        payload=_normalized_extraction_payload("Statement text."),
    )
    async with session_factory() as session:
        row = await session.scalar(
            select(DocumentStatementExtractionCheckpoint).where(
                DocumentStatementExtractionCheckpoint.document_id == document_id,
                DocumentStatementExtractionCheckpoint.chunk_id == "chunk_001",
            )
        )
        assert row is not None
        row.normalized_result_json = ["not", "an", "object"]  # type: ignore[assignment]
        await session.commit()

    cached = await cache.load_parts(run_key=run_key, chunks=[changed_chunk])

    assert cached == {}


async def test_statement_extraction_checkpoint_rejects_non_object_matching_payload(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    cache = await _statement_extraction_checkpoint(
        session_factory,
        document_id=document_id,
    )
    chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Statement text.",
        start=7,
        end=22,
        metadata={},
    )
    run_key = "d" * 64
    await cache.store_part(
        run_key=run_key,
        chunk=chunk,
        payload=_normalized_extraction_payload("Statement text."),
    )
    async with session_factory() as session:
        row = await session.scalar(
            select(DocumentStatementExtractionCheckpoint).where(
                DocumentStatementExtractionCheckpoint.document_id == document_id,
                DocumentStatementExtractionCheckpoint.chunk_id == "chunk_001",
            )
        )
        assert row is not None
        row.normalized_result_json = ["not", "an", "object"]  # type: ignore[assignment]
        await session.commit()

    with pytest.raises(
        DocumentStatementExtractionCheckpointInvariantError,
        match=(
            rf"document_id={document_id}, chunk_id=chunk_001.*"
            r"normalized result must contain only response"
        ),
    ):
        await cache.load_parts(run_key=run_key, chunks=[chunk])


async def test_statement_extraction_checkpoint_fences_stale_generation_load_and_store(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    stale_cache = await _statement_extraction_checkpoint(
        session_factory,
        document_id=document_id,
    )
    chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Statement text.",
        start=7,
        end=22,
        metadata={},
    )
    async with session_factory() as session:
        await DocumentPipelineStateService(session).begin_fresh_pipeline_generation(
            document_id
        )
        await session.commit()

    with pytest.raises(DocumentPipelineGenerationStaleError):
        await stale_cache.load_parts(run_key="e" * 64, chunks=[chunk])
    with pytest.raises(DocumentPipelineGenerationStaleError):
        await stale_cache.store_part(
            run_key="e" * 64,
            chunk=chunk,
            payload=_normalized_extraction_payload("Statement text."),
        )

    async with session_factory() as session:
        rows = list(
            await session.scalars(
                select(DocumentStatementExtractionCheckpoint).where(
                    DocumentStatementExtractionCheckpoint.document_id == document_id
                )
            )
        )
    assert rows == []


async def test_statement_extraction_checkpoint_fences_replaced_worker_owner(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.statements_pending
        document.statement_extraction_task_id = "new-owner"
        document.statement_extraction_lease_expires_at = datetime.now(UTC) + timedelta(
            minutes=1
        )
        generation_id = document.pipeline_generation_id
        await session.commit()

    stale_checkpoint = DocumentStatementExtractionCheckpointStore(
        session_factory,
        document_id=document_id,
        expected_generation_id=generation_id,
        expected_task_id="old-owner",
    )
    chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Statement text.",
        start=7,
        end=22,
        metadata={},
    )

    with pytest.raises(StatementExtractionOwnershipLostError):
        await stale_checkpoint.store_part(
            run_key="f" * 64,
            chunk=chunk,
            payload=_normalized_extraction_payload("Statement text."),
        )
    with pytest.raises(StatementExtractionOwnershipLostError):
        await stale_checkpoint.load_parts(run_key="f" * 64, chunks=[chunk])


async def test_statement_extraction_checkpoint_fences_expired_worker_owner(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="# Doc\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.statements_pending
        document.statement_extraction_task_id = "expired-owner"
        document.statement_extraction_lease_expires_at = datetime.now(UTC) - timedelta(
            seconds=1
        )
        generation_id = document.pipeline_generation_id
        await session.commit()

    expired_checkpoint = DocumentStatementExtractionCheckpointStore(
        session_factory,
        document_id=document_id,
        expected_generation_id=generation_id,
        expected_task_id="expired-owner",
    )
    chunk = MarkdownChunk(
        chunk_id="chunk_001",
        source_text="Statement text.",
        start=7,
        end=22,
        metadata={},
    )

    with pytest.raises(StatementExtractionOwnershipLostError):
        await expired_checkpoint.store_part(
            run_key="f" * 64,
            chunk=chunk,
            payload=_normalized_extraction_payload("Statement text."),
        )


async def test_pipeline_state_store_ocr_success_invalidates_downstream_outputs(
    session_factory,
) -> None:
    document_id = uuid4()
    resolved_statements = {
        "statements": [
            {
                "index": 0,
                "type": "Theorem",
                "author_label": "1",
                "system_number": "1",
                "statement": "Old statement.",
                "markdown_start_offset": 0,
                "markdown_end_offset": len("Old statement."),
            }
        ],
        "summary": {},
    }
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown="Old statement.",
        blocks=canonical_ocr_payload("old", index=1),
        resolved_statements=resolved_statements,
    )
    async with session_factory() as session:
        current_document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert current_document is not None
        assert artifact is not None
        old_ocr_revision = artifact.ocr_revision
        current_document.rag_indexing_state = RAGIndexingState.completed
        current_document.rag_indexing_run_token = uuid4()
        current_document.rag_embedding_plan_key = "a" * 64
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Old chunk text.",
                search_text="old chunk text",
                markdown_start_offset=0,
                markdown_end_offset=1,
                statement_part_memberships_json=[
                    {"statement_index": 0, "parts": ["statement"]}
                ],
            )
        )
        session.add(
            current_alignment_page(
                document_id=document_id,
                page_index=0,
                alignment_version=1,
                pipeline_generation_id=(current_document.pipeline_generation_id),
                ocr_revision=artifact.ocr_revision,
                alignment_json={"source_alignment_version": 1},
            )
        )
        await session.commit()

    async with session_factory() as session:
        current_document = await session.get(Document, document_id)
        assert current_document is not None
        source_pdf = default_ocr_source_pdf()
        source = AlignmentSourceSnapshot(
            pipeline_generation_id=current_document.pipeline_generation_id,
            content=CanonicalOcrContent(
                markdown="new markdown",
                blocks=canonical_ocr_payload("new", index=1),
            ),
        )
        document = await DocumentPipelineStateService(session).store_ocr_success(
            document_id=document_id,
            source=source,
            pdf_line_index=build_pdf_line_index(source_pdf),
            expected_generation_id=(current_document.pipeline_generation_id),
        )
        await session.commit()
        assert document.status == DocumentStatus.ocr_ready

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        statements = list(
            (
                await session.scalars(
                    select(DocumentStatement).where(
                        DocumentStatement.document_id == document_id
                    )
                )
            ).all()
        )
        chunks = list(
            (
                await session.scalars(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == document_id
                    )
                )
            ).all()
        )
        alignment_pages = list(
            (
                await session.scalars(
                    select(DocumentAlignmentPage).where(
                        DocumentAlignmentPage.document_id == document_id
                    )
                )
            ).all()
        )

        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.ocr_ready
        assert document.processing_progress_json is None
        assert document.rag_indexing_state is None
        assert document.rag_indexing_run_token is None
        assert document.rag_embedding_plan_key is None
        assert artifact.ocr_markdown == "new markdown"
        assert artifact.ocr_revision == old_ocr_revision + 1
        assert artifact.source_pdf == source_pdf
        assert statements == []
        assert chunks == []
        # OCR republication invalidates every alignment row before rebuilding.
        assert alignment_pages == []


async def test_pipeline_state_store_ocr_success_rejects_missing_immutable_pdf_artifact(
    session_factory,
) -> None:
    document_id = uuid4()
    generation_id = uuid4()
    source_pdf = default_ocr_source_pdf()
    source = AlignmentSourceSnapshot(
        pipeline_generation_id=generation_id,
        content=CanonicalOcrContent(
            markdown="inserted markdown",
            blocks=canonical_ocr_payload("inserted", index=1),
        ),
    )
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                pipeline_generation_id=generation_id,
                title="Doc",
                original_filename="doc.pdf",
                status=DocumentStatus.ocr_pending,
            )
        )
        await session.commit()

    async with session_factory() as session:
        current_document = await session.get(Document, document_id)
        assert current_document is not None
        with pytest.raises(OcrPublicationSourceStaleError):
            await DocumentPipelineStateService(session).store_ocr_success(
                document_id=document_id,
                source=source,
                pdf_line_index=build_pdf_line_index(source_pdf),
                expected_generation_id=(current_document.pipeline_generation_id),
            )
        await session.rollback()

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is None


async def test_statement_rerun_clears_existing_rag_until_reindex(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    old_payload = {
        "statements": [
            {
                "index": 0,
                "type": "Theorem",
                "author_label": "1",
                "system_number": "1",
                "statement": "New statement.",
                "markdown_start_offset": len("# Doc\n\n"),
                "markdown_end_offset": len("# Doc\n\nNew statement."),
            }
        ],
        "summary": {},
    }
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown="# Doc\n\nNew statement.",
        blocks=canonical_ocr_payload("New statement.", index=1),
        resolved_statements=old_payload,
        alignment_ready=True,
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        document = await session.get(Document, document_id)
        assert document is not None
        document.rag_indexing_state = RAGIndexingState.completed
        document.rag_indexing_run_token = uuid4()
        document.rag_embedding_plan_key = "a" * 64
        session.add(Project(id=project_id, name="Project"))
        session.add(ProjectDocument(project_id=project_id, document_id=document_id))
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Old chunk text.",
                search_text="old chunk text",
                markdown_start_offset=0,
                markdown_end_offset=1,
                statement_part_memberships_json=[
                    {"statement_index": 0, "parts": ["statement"]}
                ],
                embedding=[1.0, *([0.0] * 1023)],
            )
        )
        await session.commit()

    async def fake_run_statement_pipeline_async(**kwargs):
        assert "ocr_blocks" not in kwargs
        assert "source_pdf" not in kwargs
        assert kwargs["layout_context"].bbox_index is not None
        return build_statement_pipeline_result(
            {
                "chunking": {"chunk_count": 1},
                "extraction": {"processed": 1},
                "enrichment": {"statements_total": 1},
                "resolved_statements": {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "1",
                            "system_number": "1",
                            "statement": "New statement.",
                            "markdown_start_offset": len("# Doc\n\n"),
                            "markdown_end_offset": len("# Doc\n\nNew statement."),
                        }
                    ],
                    "summary": {},
                },
            }
        )

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_run_statement_pipeline_async,
    )
    await StatementExtractionService(
        session_factory,
        settings=get_settings(),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=await _admit_statement_extraction(
            session_factory, document_id
        ),
        config=StatementPipelineConfig(),
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        statements = list(
            (
                await session.scalars(
                    select(DocumentStatement).where(
                        DocumentStatement.document_id == document_id
                    )
                )
            ).all()
        )
        chunks = list(
            (
                await session.scalars(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == document_id
                    )
                )
            ).all()
        )

        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.chunks_pending
        assert document.processing_progress_json is None
        assert document.rag_indexing_state is None
        assert document.rag_indexing_run_token is None
        assert document.rag_embedding_plan_key is None
        assert [statement.statement_text for statement in statements] == [
            "New statement."
        ]
        assert chunks == []
