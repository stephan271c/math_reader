from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import UUID

from fastapi import UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.models.enums import DocumentStatus
from app.repositories.documents import DocumentsRepository
from app.repositories.projects import ProjectsRepository


class DocumentIngestService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.documents = DocumentsRepository(session)
        self.projects = ProjectsRepository(session)

    async def register_upload(
        self,
        *,
        project_id: UUID,
        upload: UploadFile,
        title: str | None = None,
    ) -> Document:
        payload = await upload.read()
        checksum = hashlib.sha256(payload).hexdigest()
        inferred_title = title or Path(upload.filename or "document.pdf").stem
        document = await self.documents.create_document(
            title=inferred_title,
            original_filename=upload.filename or "document.pdf",
            content_type=upload.content_type,
            file_size=len(payload),
            checksum_sha256=checksum,
            status=DocumentStatus.uploaded,
        )
        await self.documents.create_artifact(document_id=document.id, source_pdf=payload)
        await self.projects.add_documents(project_id, [document.id])
        await self.session.commit()
        return document

    async def link_existing_documents(self, *, project_id: UUID, document_ids: list[UUID]) -> list[Document]:
        documents = await self.documents.get_many(document_ids)
        if len(documents) != len(set(document_ids)):
            found_ids = {document.id for document in documents}
            missing = [str(document_id) for document_id in document_ids if document_id not in found_ids]
            raise ValueError(f"Unknown document ids: {', '.join(missing)}")

        await self.projects.add_documents(project_id, document_ids)
        await self.session.commit()
        return documents

