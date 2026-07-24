from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import select

import doc_processing.layout.layout_regions as layout_regions_module
from app.documents.alignment.service import AlignmentIndexService
from app.documents.models import DocumentAlignmentPage
from app.ingestion.statements import StatementExtractionService
from app.observability.models import ObservabilityEvent
from app.rag.indexing import RAGIndexingService
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.layout.pdf_line_index import build_pdf_line_index
from doc_processing.retrieval.contracts import RAGChunkingConfig
from tests.alignment_fixtures import alignment_source_fixture
from tests.app.document_pipeline.document_seed_helpers import seed_ocr_ready_document


async def test_persisted_alignment_is_reused_by_statements_and_rag(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    statement = "Theorem 1. Every compact group is bounded."
    proof = "Proof. Choose a compatible metric."
    markdown = f"{statement}\n\n{proof}"
    source = alignment_source_fixture(markdown)
    pdf_line_index = build_pdf_line_index(source.source_pdf)
    expected_page_indices = {page.page_index for page in pdf_line_index.pages}
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        blocks=source.ocr_blocks,
        source_pdf=source.source_pdf,
    )

    async with session_factory() as session:
        build_result = await AlignmentIndexService().build_or_replace_all_alignment_pages_for_document(
            document_id=document_id,
            session=session,
        )
        persisted_page_indices = set(
            await session.scalars(
                select(DocumentAlignmentPage.page_index).where(
                    DocumentAlignmentPage.document_id == document_id
                )
            )
        )

    assert build_result.page_count == len(expected_page_indices)
    assert persisted_page_indices == expected_page_indices

    dynamic_build_calls = 0

    def fail_dynamic_builder(*_args: object, **_kwargs: object) -> list:
        nonlocal dynamic_build_calls
        dynamic_build_calls += 1
        raise AssertionError("current persisted alignment must skip dynamic build")

    monkeypatch.setattr(
        layout_regions_module,
        "_build_layout_document_fragment_spans",
        fail_dynamic_builder,
    )
    monkeypatch.setattr(
        "app.rag.indexing.embed_texts",
        lambda texts, *, model_name: [[0.1] * 1024 for _ in texts],
    )

    statement_count = await StatementExtractionService(
        session_factory
    ).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
        extraction_payloads=[
            {
                "source_file": "chunk_001.md",
                "model": "test-model",
                "usage": {},
                "finish_reason": "stop",
                "reasoning": [],
                "raw_response_chars": len(statement) + len(proof),
                "response": [
                    {
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "inferred": False,
                        "statement": statement,
                        "proof": proof,
                        "references": [],
                        "equations": [],
                    }
                ],
            }
        ],
    )
    rag_result = await RAGIndexingService(session_factory).run_rag_chunking(
        document_id=document_id,
        config=RAGChunkingConfig(max_chars=500, min_chunk_chars=0),
    )

    async with session_factory() as session:
        statement_row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        chunks = list(
            await session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_id)
            )
        )
        events = list(
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id
                )
            )
        )

    assert statement_count == 1
    assert statement_row is not None
    assert statement_row.line_regions_json
    assert statement_row.proof_line_regions_json
    assert rag_result.chunk_count == 1
    assert len(chunks) == 1
    assert {region["global_line_index"] for region in chunks[0].line_regions_json} == {
        0,
        1,
    }
    event_by_type = {event.event_type: event for event in events}
    statement_source_event = event_by_type[
        "document_pipeline.statement_extraction.source_ocr.loaded"
    ]
    rag_source_event = event_by_type["document_pipeline.rag.input_load.completed"]
    assert statement_source_event.payload_json["alignment_mode"] == "persisted"
    assert statement_source_event.payload_json["alignment_fallback_reason"] is None
    assert rag_source_event.payload_json["alignment_mode"] == "persisted"
    assert rag_source_event.payload_json["alignment_fallback_reason"] is None
    assert dynamic_build_calls == 0
