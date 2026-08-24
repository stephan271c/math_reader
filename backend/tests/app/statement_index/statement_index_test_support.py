from __future__ import annotations

from typing import Any
from uuid import uuid4

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.statement_index.sanitization import AppResolvedStatements
from tests.app.statement_index.raw_row_seeding import seed_statement_index_rows

OCR_MARKDOWN = "Lemma 1. A.\nProof of Lemma 1.\n\nTheorem 2. By Lemma 1, B."


async def seed_document(
    session_factory,
    *,
    document_id,
) -> None:
    async with session_factory() as session:
        pipeline_generation_id = uuid4()
        document = Document(
            id=document_id,
            pipeline_generation_id=pipeline_generation_id,
            title="Doc",
            original_filename="doc.pdf",
            status=DocumentStatus.statements_ready,
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            ocr_markdown=OCR_MARKDOWN,
            ocr_blocks_json=[],
            pdf_line_index_version=2,
            pdf_line_index_json={
                "pages": [{"page_index": 0, "width": 100.0, "height": 100.0}],
                "lines": [],
            },
        )
        session.add(document)
        session.add(artifact)
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=10,
                pipeline_generation_id=pipeline_generation_id,
                ocr_revision=0,
                alignment_build_id=uuid4(),
                alignment_json={
                    "version": 6,
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": len(OCR_MARKDOWN),
                            "global_pdf_line_index": None,
                            "page_index": 0,
                            "inferred_bbox": [1.0, 2.0, 90.0, 20.0],
                        }
                    ],
                },
            )
        )
        await session.commit()


def resolved_payload() -> dict:
    theorem = "Theorem 2. By Lemma 1, B."
    theorem_start = OCR_MARKDOWN.index(theorem)
    return {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "system_number": "1",
                "statement": "Lemma 1. A.",
                "proof": "Proof of Lemma 1.",
                "part_file": "chunk_001.json",
                "part_statement_index": 0,
                "source_chunk": "chunk_001",
                "source_offsets": {"start": 0, "end": 11},
                "markdown_start_offset": 0,
                "markdown_end_offset": 11,
                "pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                "line_regions": [{"page_index": 0, "block_index": 0, "line_index": 1}],
                "proof_markdown_start_offset": 12,
                "proof_markdown_end_offset": 29,
                "proof_pdf_regions": [{"page_index": 0, "bbox_2d": [1, 5, 3, 6]}],
                "proof_line_regions": [
                    {"page_index": 0, "block_index": 0, "line_index": 2}
                ],
                "equations": ["1.1"],
                "references": [],
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "statement": "Theorem 2. By Lemma 1, B.",
                "markdown_start_offset": theorem_start,
                "markdown_end_offset": theorem_start + len(theorem),
                "references": [0],
            },
        ],
        "summary": {"statements_total": 2},
    }


def app_resolved(payload: dict[str, Any]) -> AppResolvedStatements:
    statements = payload.get("statements")
    if not isinstance(statements, list):
        return AppResolvedStatements.from_pipeline_payload(payload)
    complete_statements: list[object] = []
    for statement in statements:
        if not isinstance(statement, dict) or "system_number" in statement:
            complete_statements.append(statement)
            continue
        statement_index = statement.get("index")
        if type(statement_index) is not int:
            complete_statements.append(statement)
            continue
        complete_statements.append(
            {**statement, "system_number": str(statement_index + 1)}
        )
    return AppResolvedStatements.from_pipeline_payload(
        {**payload, "statements": complete_statements}
    )


async def seed_statement_index(
    session_factory,
    *,
    document_id,
    statements: list[dict[str, Any]],
) -> None:
    await seed_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        await seed_statement_index_rows(
            session,
            document_id=document_id,
            app_resolved_statements=app_resolved({"statements": statements}),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()
