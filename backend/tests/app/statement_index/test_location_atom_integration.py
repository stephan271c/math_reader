from __future__ import annotations

from uuid import uuid4

from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.statement_index.queries import StatementIndexQueries
from app.statement_index.repository import StatementIndexRepository
from doc_processing.extraction.location_evidence import (
    StatementLocationAtom,
    statement_location_payload,
)
from doc_processing.extraction.prepared_statement_search import (
    StatementSearchSourceScope,
    extraction_part_source_scope,
)
from doc_processing.extraction.statement_location import (
    LocatedSpan,
    StatementLocationRequest,
    locate_statement_rows_joint,
)
from app.rag.chunking.contracts import RAGChunkingConfig
from app.rag.chunking.rag_chunking import run_rag_chunking
from doc_processing.statement_location_contracts import MAX_PRODUCTION_TEXT_LOCATIONS
from doc_processing.statement_span_validation import classify_statement_span_offsets
from doc_processing.text_spans import TextSpan
from tests.app.statement_index.statement_index_test_support import (
    app_resolved,
    seed_document,
)
from tests.app.document_pipeline.document_seed_helpers import seed_ocr_ready_document
from tests.app.document_pipeline.test_rag_indexing_service import (
    _claim_fence,
    _rag_service,
)
from tests.app.factories import default_ocr_source_pdf
from tests.app.rag.chunking.rag_chunking_scenarios import build_layout_context
from tests.ocr_fixtures import canonical_ocr_payload


def _part(markdown: str, *, name: str, chunk_id: str) -> StatementSearchSourceScope:
    return extraction_part_source_scope(
        part_name=name,
        source_chunk_id=chunk_id,
        raw_text=markdown,
        document_start=0,
        document_end=len(markdown),
        document_markdown=markdown,
    )


async def test_cross_part_locator_atoms_survive_repository_hydration_and_rag(
    session_factory,
) -> None:
    markdown = "Theorem 1. The same document offsets belong to both source chunks."
    rows = locate_statement_rows_joint(
        [
            StatementLocationRequest(
                markdown,
                _part(markdown, name="first.json", chunk_id="first"),
            ),
            StatementLocationRequest(
                markdown,
                _part(markdown, name="second.json", chunk_id="second"),
            ),
        ],
        document_markdown=markdown,
    )
    assert [row.prepared_scope.scope_id for row in rows] == [
        "part:first.json:first",
        "part:second.json:second",
    ]
    assert [row.statement_atoms[0].span for row in rows] == [
        TextSpan(0, len(markdown)),
        TextSpan(0, len(markdown)),
    ]

    payload = {
        "statements": [
            {
                "index": index,
                "type": "Theorem",
                "author_label": str(index + 1),
                "statement": markdown,
                "markdown_start_offset": 0,
                "markdown_end_offset": len(markdown),
                "statement_location": statement_location_payload(
                    row.location,
                    row.validation,
                    atoms=row.statement_atoms,
                ),
                "references": [],
            }
            for index, row in enumerate(rows)
        ]
    }
    admitted = app_resolved(payload)
    document_id = uuid4()
    await seed_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=admitted,
            ocr_markdown=markdown,
        )
        await session.commit()

    async with session_factory() as session:
        queries = StatementIndexQueries(session)
        hydrated = await queries.list_rag_sources_by_document(document_id=document_id)
    assert [
        record.statement_location.text_locations[0].span for record in hydrated
    ] == [
        TextSpan(0, len(markdown)),
        TextSpan(0, len(markdown)),
    ]

    result = run_rag_chunking(
        markdown_text=markdown,
        statement_records=hydrated,
        layout_context=build_layout_context(markdown),
        config=RAGChunkingConfig(max_chars=40, min_chunk_chars=0),
    )

    owner_chunk = next(chunk for chunk in result.chunks if markdown in chunk["text"])
    assert owner_chunk["statement_indices"] == [0, 1]
    assert result.location_diagnostics.canonical_location_count == 2


async def test_atom_overflow_keeps_neighbor_reference_and_rag_result(
    session_factory,
) -> None:
    fragments = [f"island-{index:02d}" for index in range(17)]
    neighbor = "Lemma 2. The neighboring canonical row survives."
    markdown = "\n\n".join([*fragments, neighbor])
    atoms = tuple(
        StatementLocationAtom(
            source_kind="statement",
            span=TextSpan(
                markdown.index(fragment),
                markdown.index(fragment) + len(fragment),
            ),
            method="weak_interval",
            start_evidence="ordered_alignment",
            end_evidence="ordered_alignment",
            canonical=False,
            fragment_shape="internal",
            source_order=index,
        )
        for index, fragment in enumerate(fragments)
    )
    unlocated = LocatedSpan(source_span=None, document_span=None)
    unlocated_validation = classify_statement_span_offsets(
        document_markdown=markdown,
        statement_text="Provider statement supported by many OCR islands.",
        start=None,
        end=None,
    )
    overflow_payload = statement_location_payload(
        unlocated,
        unlocated_validation,
        atoms=atoms,
    )
    assert len(overflow_payload["text_locations"]) == MAX_PRODUCTION_TEXT_LOCATIONS
    assert [
        location["source_order"] for location in overflow_payload["text_locations"]
    ] == list(range(MAX_PRODUCTION_TEXT_LOCATIONS))
    neighbor_start = markdown.index(neighbor)
    admitted = app_resolved(
        {
            "statements": [
                {
                    "index": 0,
                    "type": "Theorem",
                    "author_label": "1",
                    "statement": "Provider statement supported by many OCR islands.",
                    "statement_location": overflow_payload,
                    "references": [],
                },
                {
                    "index": 1,
                    "type": "Lemma",
                    "author_label": "2",
                    "statement": neighbor,
                    "markdown_start_offset": neighbor_start,
                    "markdown_end_offset": neighbor_start + len(neighbor),
                    "references": [0],
                },
            ]
        }
    )
    document_id = uuid4()
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        blocks=canonical_ocr_payload(markdown),
        source_pdf=default_ocr_source_pdf(),
    )
    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=admitted,
            ocr_markdown=markdown,
        )
        await session.commit()

    async with session_factory() as session:
        stored = await StatementIndexQueries(session).list_by_document(
            document_id=document_id
        )
    records = stored
    assert (
        len(records[0].statement_location.text_locations)
        == MAX_PRODUCTION_TEXT_LOCATIONS
    )
    assert records[1].references == [0]
    assert records[0].used_by == [1]

    fence = await _claim_fence(session_factory, document_id)
    result = await _rag_service(session_factory).run_rag_chunking(
        config=RAGChunkingConfig(max_chars=28, min_chunk_chars=0),
        fence=fence,
    )

    assert (
        result.location_diagnostics.best_effort_location_count
        == MAX_PRODUCTION_TEXT_LOCATIONS
    )
    assert result.location_diagnostics.canonical_location_count == 0
    assert result.location_diagnostics.protected_span_count == 17
    assert result.location_diagnostics.unlocated_row_count == 1
    assert any(0 in chunk.statement_indices for chunk in result.chunks)
    assert any(1 in chunk.statement_indices for chunk in result.chunks)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.status == DocumentStatus.indexed
