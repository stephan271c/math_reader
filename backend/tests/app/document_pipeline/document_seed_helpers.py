from __future__ import annotations

from uuid import UUID

from app.documents.alignment.rebuild import AlignmentIndexRebuilder
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from tests.app.factories import default_ocr_source_pdf
from tests.app.statement_index.raw_row_seeding import seed_statement_index_rows


async def seed_ocr_ready_document(
    session_factory,
    *,
    document_id: UUID,
    markdown: str,
    blocks: object,
    resolved_statements: dict | None = None,
    source_pdf: bytes | None = None,
    alignment_ready: bool = False,
) -> None:
    source_pdf = source_pdf if source_pdf is not None else default_ocr_source_pdf()
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
            status=DocumentStatus.ocr_ready,
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=source_pdf,
            ocr_markdown=markdown,
            ocr_blocks_json=blocks,
        )
        artifact.pdf_line_index_json = build_pdf_line_index(source_pdf).to_payload()
        artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION
        session.add(document)
        session.add(artifact)
        await session.flush()
        if resolved_statements is not None:
            await seed_statement_index_rows(
                session,
                document_id=document_id,
                app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                    resolved_statements
                ),
                ocr_markdown=markdown,
            )
        if alignment_ready:
            await AlignmentIndexRebuilder().rebuild_document_alignment(
                document_id=document_id,
                session=session,
            )
        await session.commit()
