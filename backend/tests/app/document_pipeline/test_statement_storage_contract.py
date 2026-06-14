from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement
from app.statement_index.sanitization import AppResolvedStatements

OCR_MARKDOWN = "Lemma 1. A.\nProof of Lemma 1.\n\nTheorem 2. By Lemma 1, B."


def _resolved_payload() -> dict:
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
                "used_by": [
                    {
                        "statement_index": 1,
                        "references": [{"raw": "Lemma 1", "kind": "absolute"}],
                    }
                ],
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
                "used_by": [],
            },
        ],
        "summary": {"statements_total": 2},
    }


def _app_resolved(payload: dict[str, Any]) -> AppResolvedStatements:
    return AppResolvedStatements.from_pipeline_payload(payload)


def _pending_document(document_id):
    return Document(
        id=document_id,
        title="Doc",
        original_filename="doc.pdf",
        content_type="application/pdf",
        file_size=15,
        checksum_sha256="a" * 64,
        status=DocumentStatus.statements_pending,
    )


async def test_statement_state_storage_requires_app_resolved_statements(
    session_factory,
) -> None:
    async with session_factory() as session:
        with pytest.raises(TypeError, match="AppResolvedStatements"):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=uuid4(),
                app_resolved_statements={"statements": []},  # type: ignore[arg-type]
                ocr_markdown=OCR_MARKDOWN,
            )


async def test_statement_state_storage_requires_existing_artifact(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        session.add(_pending_document(document_id))
        await session.flush()

        with pytest.raises(ValueError, match="OCR artifact available"):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=_app_resolved({"statements": []}),
                ocr_markdown=OCR_MARKDOWN,
            )

        artifact = await session.get(DocumentArtifact, document_id)

    assert artifact is None


@pytest.mark.parametrize(
    "artifact_kwargs",
    [
        {},
        {"annotated_pdf": b"%PDF-1.4 annotated"},
        {"ocr_markdown": ""},
        {"ocr_markdown": " \n\t"},
    ],
)
async def test_statement_state_storage_requires_ocr_artifact_before_writes(
    session_factory,
    artifact_kwargs: dict[str, Any],
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        document = _pending_document(document_id)
        document.processing_progress_json = {"phase": "statement_extraction"}
        session.add(document)
        session.add(DocumentArtifact(document_id=document_id, **artifact_kwargs))
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="stale_chunk",
                text="Stale chunk.",
                search_text="stale chunk",
            )
        )
        await session.flush()

        with pytest.raises(ValueError, match="OCR artifact available"):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=_app_resolved(_resolved_payload()),
                ocr_markdown=OCR_MARKDOWN,
            )

        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        statements = (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        ).all()
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert document is not None
    assert artifact is not None
    assert document.status == DocumentStatus.statements_pending
    assert document.processing_progress_json == {"phase": "statement_extraction"}
    assert artifact.rag_manifest_json is None
    assert statements == []
    assert [chunk.chunk_id for chunk in chunks] == ["stale_chunk"]


async def test_statement_state_storage_rejects_markdown_mismatch_before_writes(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        session.add(_pending_document(document_id))
        session.add(
            DocumentArtifact(
                document_id=document_id,
                ocr_markdown=OCR_MARKDOWN,
                ocr_blocks_json=[],
                rag_manifest_json={"chunk_count": 1},
            )
        )
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="stale_chunk",
                text="Stale chunk.",
                search_text="stale chunk",
            )
        )
        await session.flush()

        with pytest.raises(ValueError, match="does not match the stored artifact"):
            await DocumentPipelineStateService(session).store_statement_success(
                document_id=document_id,
                app_resolved_statements=_app_resolved(_resolved_payload()),
                ocr_markdown="Different OCR markdown.",
            )

        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        statements = (
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        ).all()
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert document is not None
    assert artifact is not None
    assert document.status == DocumentStatus.statements_pending
    assert artifact.rag_manifest_json == {"chunk_count": 1}
    assert statements == []
    assert [chunk.chunk_id for chunk in chunks] == ["stale_chunk"]
