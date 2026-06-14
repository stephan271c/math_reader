from __future__ import annotations

import hashlib
import json
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.models import DocumentArtifact
from doc_processing.layout.bbox_index import OcrBlocksPayload


def _sha256(data: bytes | str | None) -> str | None:
    if data is None:
        return None
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _canonical_json_sha256(payload: Any) -> str | None:
    if payload is None:
        return None
    return _sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def artifact_source_hashes(
    artifact: DocumentArtifact | None,
) -> dict[str, str | None]:
    if artifact is None:
        return {
            "ocr_markdown_sha256": None,
            "ocr_blocks_sha256": None,
            "source_pdf_sha256": None,
        }
    return {
        "ocr_markdown_sha256": getattr(artifact, "ocr_markdown_sha256", None),
        "ocr_blocks_sha256": getattr(artifact, "ocr_blocks_sha256", None),
        "source_pdf_sha256": getattr(artifact, "source_pdf_sha256", None),
    }


def set_artifact_source_hashes(artifact: DocumentArtifact) -> None:
    artifact.ocr_markdown_sha256 = _sha256(artifact.ocr_markdown)
    artifact.ocr_blocks_sha256 = _canonical_json_sha256(artifact.ocr_blocks_json)
    artifact.source_pdf_sha256 = _sha256(artifact.source_pdf)


def require_ocr_markdown_artifact(
    artifact: DocumentArtifact | None,
    *,
    document_id: UUID,
) -> DocumentArtifact:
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
    artifact = require_ocr_markdown_artifact(artifact, document_id=document_id)
    if artifact.ocr_blocks_json is None:
        raise ValueError(f"Document {document_id} does not have OCR blocks available.")
    return artifact


class DocumentArtifactRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_artifact(
        self,
        *,
        document_id: UUID,
        source_pdf: bytes | None = None,
        ocr_markdown: str | None = None,
        ocr_blocks_json: OcrBlocksPayload | None = None,
        rag_manifest_json: dict[str, Any] | None = None,
    ) -> DocumentArtifact:
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=source_pdf,
            ocr_markdown=ocr_markdown,
            ocr_blocks_json=ocr_blocks_json,
            rag_manifest_json=rag_manifest_json,
        )
        set_artifact_source_hashes(artifact)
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

    async def get_required_ocr_artifact(
        self,
        document_id: UUID,
        *,
        require_blocks: bool = False,
    ) -> DocumentArtifact:
        if require_blocks:
            return await self.get_required_ocr_source_artifact(document_id)
        return await self.get_required_ocr_markdown_artifact(document_id)

    async def get_or_create_artifact(self, document_id: UUID) -> DocumentArtifact:
        artifact = await self.get_artifact(document_id)
        if artifact is None:
            artifact = DocumentArtifact(document_id=document_id)
            self.session.add(artifact)
            await self.session.flush()
            await self.session.refresh(artifact)
        return artifact

    async def refresh_artifact_source_hashes(
        self,
        *,
        document_id: UUID,
    ) -> DocumentArtifact | None:
        artifact = await self.get_artifact(document_id)
        if artifact is None:
            return None
        set_artifact_source_hashes(artifact)
        await self.session.flush()
        return artifact

    async def store_annotated_pdf(
        self,
        *,
        document_id: UUID,
        annotated_pdf: bytes,
    ) -> DocumentArtifact:
        artifact = await self.get_or_create_artifact(document_id)
        artifact.annotated_pdf = annotated_pdf
        artifact.annotated_pdf_sha256 = hashlib.sha256(annotated_pdf).hexdigest()
        artifact.annotation_revision += 1
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact

    async def clear_annotated_pdf(self, *, document_id: UUID) -> DocumentArtifact:
        artifact = await self.get_or_create_artifact(document_id)
        artifact.annotated_pdf = None
        artifact.annotated_pdf_sha256 = None
        artifact.annotation_revision += 1
        await self.session.flush()
        await self.session.refresh(artifact)
        return artifact
