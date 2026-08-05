from __future__ import annotations

from uuid import uuid4

from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.statement_index.repository import (
    StatementIndexRepository,
    serialize_statement_index_record,
)
from doc_processing.extraction.extraction_runner import ExtractionPart
from doc_processing.extraction.location_evidence import (
    StatementLocationAtom,
    statement_location_payload,
)
from doc_processing.extraction.statement_location import (
    LocatedSpan,
    StatementLocationRequest,
    locate_statement_rows_joint,
)
from doc_processing.retrieval.contracts import RAGChunkingConfig
from doc_processing.retrieval.rag_chunking import run_rag_chunking
from doc_processing.statement_location_contracts import MAX_LOCATION_EVIDENCE_ATOMS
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
from tests.doc_processing.extraction.statement_pipeline_scenarios import (
    _normalized_payload,
)
from tests.doc_processing.retrieval.rag_chunking_scenarios import build_layout_context
from tests.ocr_fixtures import canonical_ocr_payload


def _part(markdown: str, *, name: str, chunk_id: str) -> ExtractionPart:
    return ExtractionPart(
        part_name=name,
        source_chunk_id=chunk_id,
        source_text=markdown,
        source_start=0,
        source_end=len(markdown),
        payload=_normalized_payload(source_file=f"{chunk_id}.md", response=[]),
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
        repository = StatementIndexRepository(session)
        hydrated = await repository.list_rag_sources_by_document(
            document_id=document_id
        )
    assert [record.statement_location.atoms[0].span for record in hydrated] == [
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
    assert result.location_atoms.canonical_atom_count == 2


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
    assert len(overflow_payload["atoms"]) == MAX_LOCATION_EVIDENCE_ATOMS
    assert [atom["source_order"] for atom in overflow_payload["atoms"]] == list(
        range(MAX_LOCATION_EVIDENCE_ATOMS)
    )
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
        repository = StatementIndexRepository(session)
        stored = await repository.list_all_by_document(document_id=document_id)
    records = [serialize_statement_index_record(row) for row in stored]
    assert len(records[0].statement_location.atoms) == MAX_LOCATION_EVIDENCE_ATOMS
    assert records[1].references == [0]
    assert records[0].used_by == [1]

    fence = await _claim_fence(session_factory, document_id)
    result = await _rag_service(session_factory).run_rag_chunking(
        config=RAGChunkingConfig(max_chars=28, min_chunk_chars=0),
        fence=fence,
    )

    assert result.location_atoms.best_effort_atom_count == MAX_LOCATION_EVIDENCE_ATOMS
    assert result.location_atoms.canonical_atom_count == 1
    assert any(0 in chunk.statement_indices for chunk in result.chunks)
    assert any(1 in chunk.statement_indices for chunk in result.chunks)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.status == DocumentStatus.indexed
