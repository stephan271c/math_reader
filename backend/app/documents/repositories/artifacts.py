"""Persistence boundary for document source artifacts and derived digests.

Source hash columns identify the OCR markdown, OCR blocks JSON, and source PDF
bytes used to build alignment pages. They must move with artifact replacement
so alignment provenance can be checked without reading large payload columns.
"""

from __future__ import annotations

import hashlib
from typing import Any
from uuid import UUID

from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.upsert import dialect_upsert_insert
from app.documents.models import DocumentArtifact
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.selection.source_hashes import (
    AlignmentSourceSnapshot,
    AlignmentSourceHashes,
    build_artifact_source_digest_update,
)


def set_artifact_source_hashes(artifact: DocumentArtifact) -> None:
    """Recompute nullable source digests from the artifact's current payloads."""

    digests = build_artifact_source_digest_update(
        markdown_text=artifact.ocr_markdown,
        ocr_blocks=artifact.ocr_blocks_json,
        source_pdf=artifact.source_pdf,
    )
    artifact.ocr_markdown_sha256 = digests.ocr_markdown_sha256
    artifact.ocr_blocks_sha256 = digests.ocr_blocks_sha256
    artifact.source_pdf_sha256 = digests.source_pdf_sha256


def apply_artifact_source_hashes(
    artifact: DocumentArtifact,
    source_hashes: AlignmentSourceHashes,
) -> None:
    """Copy validated alignment source hashes onto artifact provenance columns."""

    artifact.ocr_markdown_sha256 = source_hashes.ocr_markdown_sha256
    artifact.ocr_blocks_sha256 = source_hashes.ocr_blocks_sha256
    artifact.source_pdf_sha256 = source_hashes.source_pdf_sha256


def require_ocr_markdown_artifact(
    artifact: DocumentArtifact | None,
    *,
    document_id: UUID,
) -> DocumentArtifact:
    """Require the OCR markdown needed by markdown-only document readers."""

    if (
        artifact is None
        or not isinstance(artifact.ocr_markdown, str)
        or not artifact.ocr_markdown.strip()
    ):
        raise ValueError(
            f"Document {document_id} does not have an OCR artifact available "
            "with OCR markdown."
        )
    return artifact


def require_ocr_source_artifact(
    artifact: DocumentArtifact | None,
    *,
    document_id: UUID,
) -> DocumentArtifact:
    """Require the complete source material needed to build page alignment."""

    artifact = require_ocr_text_artifact(artifact, document_id=document_id)
    if not isinstance(artifact.source_pdf, bytes) or not artifact.source_pdf:
        raise ValueError(
            f"Document {document_id} does not have source PDF bytes available."
        )
    return artifact


def require_ocr_text_artifact(
    artifact: DocumentArtifact | None,
    *,
    document_id: UUID,
) -> DocumentArtifact:
    """Require OCR markdown plus block JSON for text/geometry consumers."""

    artifact = require_ocr_markdown_artifact(artifact, document_id=document_id)
    if artifact.ocr_blocks_json is None:
        raise ValueError(f"Document {document_id} does not have OCR blocks available.")
    return artifact


class DocumentArtifactRepository:
    """Writes document artifacts; callers own the surrounding transaction."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_artifact(
        self,
        *,
        document_id: UUID,
        source_pdf: bytes | None = None,
        source_pdf_sha256: str | None = None,
        ocr_markdown: str | None = None,
        ocr_blocks_json: OcrBlocksPayload | None = None,
        rag_manifest_json: dict[str, Any] | None = None,
    ) -> DocumentArtifact:
        """Create an artifact row with source digests matching the payloads."""

        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=source_pdf,
            ocr_markdown=ocr_markdown,
            ocr_blocks_json=ocr_blocks_json,
            rag_manifest_json=rag_manifest_json,
        )
        digests = build_artifact_source_digest_update(
            markdown_text=ocr_markdown,
            ocr_blocks=ocr_blocks_json,
            source_pdf=source_pdf,
            trusted_source_pdf_sha256=source_pdf_sha256,
        )
        artifact.ocr_markdown_sha256 = digests.ocr_markdown_sha256
        artifact.ocr_blocks_sha256 = digests.ocr_blocks_sha256
        artifact.source_pdf_sha256 = digests.source_pdf_sha256
        self.session.add(artifact)
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact

    async def get_artifact(self, document_id: UUID) -> DocumentArtifact | None:
        return await self.session.get(DocumentArtifact, document_id)

    async def get_required_ocr_markdown_artifact(
        self,
        document_id: UUID,
    ) -> DocumentArtifact:
        artifact = await self.get_artifact(document_id)
        return require_ocr_markdown_artifact(artifact, document_id=document_id)

    async def get_required_ocr_source_artifact(
        self,
        document_id: UUID,
    ) -> DocumentArtifact:
        artifact = await self.get_artifact(document_id)
        return require_ocr_source_artifact(artifact, document_id=document_id)

    async def get_required_ocr_text_artifact(
        self,
        document_id: UUID,
    ) -> DocumentArtifact:
        artifact = await self.get_artifact(document_id)
        return require_ocr_text_artifact(artifact, document_id=document_id)

    async def get_or_create_artifact(self, document_id: UUID) -> DocumentArtifact:
        artifact = await self.get_artifact(document_id)
        if artifact is None:
            artifact = DocumentArtifact(document_id=document_id)
            self.session.add(artifact)
            await self.session.flush()
            await self.session.refresh(artifact)
        return artifact

    async def update_artifact_source_hashes(
        self,
        *,
        document_id: UUID,
        source_hashes: AlignmentSourceHashes,
    ) -> DocumentArtifact | None:
        artifact = await self.get_artifact(document_id)
        if artifact is None:
            return None
        apply_artifact_source_hashes(artifact, source_hashes)
        await self.session.flush()
        return artifact

    async def store_ocr_success_artifact(
        self,
        *,
        document_id: UUID,
        source: AlignmentSourceSnapshot,
    ) -> None:
        """Upsert OCR source payloads and matching hashes from one snapshot."""

        source_hashes = source.source_hashes
        values = {
            "source_pdf": source.source_pdf,
            "ocr_markdown": source.content.markdown,
            "ocr_blocks_json": source.content.copy_blocks(),
            # OCR replacement invalidates manifests derived from previous text.
            "rag_manifest_json": None,
            **source_hashes.as_artifact_update(),
        }
        statement = dialect_upsert_insert(self.session, DocumentArtifact).values(
            document_id=document_id,
            **values,
        )
        await self.session.execute(
            statement.on_conflict_do_update(
                index_elements=[DocumentArtifact.__table__.c.document_id],
                set_={
                    **{key: getattr(statement.excluded, key) for key in values},
                    "updated_at": func.now(),
                },
            )
        )
        await self.session.flush()

    async def store_annotated_pdf(
        self,
        *,
        document_id: UUID,
        annotated_pdf: bytes,
    ) -> DocumentArtifact:
        """Store a display PDF copy without changing source PDF provenance."""

        artifact = await self.get_or_create_artifact(document_id)
        artifact.annotated_pdf = annotated_pdf
        artifact.annotated_pdf_sha256 = hashlib.sha256(annotated_pdf).hexdigest()
        artifact.annotation_revision += 1
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact

    async def clear_annotated_pdf(self, *, document_id: UUID) -> DocumentArtifact:
        """Clear the display PDF copy without changing source PDF provenance."""

        artifact = await self.get_or_create_artifact(document_id)
        artifact.annotated_pdf = None
        artifact.annotated_pdf_sha256 = None
        artifact.annotation_revision += 1
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact
