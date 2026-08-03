from __future__ import annotations


from uuid import UUID


from sqlalchemy import null, update


from app.documents.enums import DocumentStatus, RAGIndexingState


from app.documents.models import Document, DocumentArtifact
from app.rag.ownership import RAGWorkRepository


from app.statement_index.repository import StatementIndexRepository


from app.statement_index.sanitization import AppResolvedStatements


from tests.app.factories import AppTestFactory


from tests.ocr_fixtures import canonical_ocr_payload


_EXTRACTION_MODEL = "openrouter/owl-alpha"


_EXTRACTION_PROVIDER = "openrouter"


_EXTRACTION_BASE_URL = "https://openrouter.ai/api/v1"


_EXTRACTION_CHUNK_LIMIT = 10000


def _request_extraction_config(api_key: str) -> dict[str, str | int]:
    return {
        "api_key": api_key,
        "model": _EXTRACTION_MODEL,
        "provider": _EXTRACTION_PROVIDER,
        "base_url": _EXTRACTION_BASE_URL,
        "chunk_limit": _EXTRACTION_CHUNK_LIMIT,
    }


async def _failed_ocr_document_for_retry(
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
) -> tuple[UUID, UUID]:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Retry Document",
        original_filename="retry.pdf",
        status=DocumentStatus.failed,
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=pdf_bytes,
        ocr_markdown="# Existing OCR",
        ocr_blocks_json=canonical_ocr_payload("Existing OCR", index=1),
    )
    return project_id, document_id


async def _legacy_ocr_document_for_retry(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    *,
    status: DocumentStatus = DocumentStatus.indexed,
) -> tuple[UUID, UUID]:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Legacy OCR Document",
        original_filename="legacy-ocr.pdf",
        status=status,
    )
    await app_factory.add_artifact(document_id, source_pdf=pdf_bytes)
    async with session_factory() as session:
        await session.execute(
            update(DocumentArtifact)
            .where(DocumentArtifact.document_id == document_id)
            .values(
                pdf_line_index_json=null(),
                pdf_line_index_version=null(),
            )
        )
        await session.commit()
    return project_id, document_id


async def _statement_failed_document_for_resume(
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
) -> tuple[UUID, UUID]:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Statement Resume Document",
        original_filename="statements.pdf",
        status=DocumentStatus.statement_failed,
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=pdf_bytes,
        ocr_markdown="# OCR\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    return project_id, document_id


async def _rag_failed_document_for_retry(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> tuple[UUID, UUID]:
    ocr_markdown = "# OCR\n\nTheorem 1. Retry indexing."
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="RAG Retry Document",
        original_filename="rag-retry.pdf",
        source_pdf=pdf_bytes,
        ocr_markdown=ocr_markdown,
        ocr_blocks_json=canonical_ocr_payload("Theorem 1. Retry indexing.", index=1),
    )
    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "1",
                            "system_number": "1",
                            "statement": "Theorem 1. Retry indexing.",
                        }
                    ]
                }
            ),
            ocr_markdown=ocr_markdown,
        )
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.statements_ready
        admission = await RAGWorkRepository(session).admit_prepared_handoff(
            document_id,
            expected_generation_id=document.pipeline_generation_id,
        )
        assert admission is not None
        document.status = DocumentStatus.indexing_failed
        document.rag_indexing_state = RAGIndexingState.interrupted
        await session.commit()
    return project_id, document_id


async def _document_status(session_factory, document_id: UUID) -> DocumentStatus:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    return document.status


__all__ = (
    "_document_status",
    "_failed_ocr_document_for_retry",
    "_legacy_ocr_document_for_retry",
    "_rag_failed_document_for_retry",
    "_request_extraction_config",
    "_statement_failed_document_for_resume",
)
