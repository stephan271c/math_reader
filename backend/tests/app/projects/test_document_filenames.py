from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from app.core.config import get_settings
from app.documents.exceptions import DocumentFilenameConflictError
from app.documents.models import Document, DocumentArtifact
from app.documents.pdf_uploads import ValidatedSourcePdf
from app.ingestion.ingest import DocumentIngestService
from app.projects.models import ProjectDocument
from app.projects.repository import ProjectsRepository


async def test_filename_membership_preserves_exact_names_and_multiple_projects(
    app_factory, session_factory
) -> None:
    project_id = await app_factory.create_project()
    other_project_id = await app_factory.create_project()
    filenames = ("Hölder notes (2).pdf", "hölder notes (2).pdf", "Hölder notes (2).pdf")
    document_ids = []
    for filename in filenames:
        document_id = await app_factory.create_document(original_filename=filename)
        document_ids.append(document_id)
        await app_factory.link_document(project_id, document_id)
    await app_factory.link_document(other_project_id, document_ids[0])

    same_name_id = await app_factory.create_document(original_filename=filenames[0])
    async with session_factory() as session:
        with pytest.raises(DocumentFilenameConflictError):
            await ProjectsRepository(session).add_new_document(project_id, same_name_id)
        await session.rollback()
        rows = (await session.execute(select(ProjectDocument))).scalars().all()
        assert {
            (row.project_id, row.document_id, row.original_filename) for row in rows
        } == {
            *(
                (project_id, document_id, filename)
                for document_id, filename in zip(document_ids, filenames, strict=True)
            ),
            (other_project_id, document_ids[0], filenames[0]),
        }


async def test_membership_filename_cannot_disagree_with_document(
    app_factory, session_factory
) -> None:
    project_id = await app_factory.create_project()
    document_id = await app_factory.create_document(original_filename="actual.pdf")
    async with session_factory() as session:
        session.add(
            ProjectDocument(
                project_id=project_id,
                document_id=document_id,
                original_filename="invented.pdf",
            )
        )
        with pytest.raises(
            IntegrityError, match="fk_project_documents_document_filename"
        ):
            await session.flush()
        await session.rollback()


async def test_filename_updates_cascade_to_all_memberships_and_reject_conflicts(
    app_factory, session_factory
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    other_project_id = await app_factory.create_project()
    await app_factory.link_document(other_project_id, document_id)
    occupied_id = await app_factory.create_document(original_filename="occupied.pdf")
    await app_factory.link_document(other_project_id, occupied_id)

    async with session_factory() as session:
        await session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(title="New display title")
        )
        await session.commit()
        assert set(
            (
                await session.scalars(
                    select(ProjectDocument.original_filename).where(
                        ProjectDocument.document_id == document_id
                    )
                )
            ).all()
        ) == {"scoped.pdf"}
        await session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(original_filename="renamed.pdf")
        )
        await session.commit()
        assert set(
            (
                await session.scalars(
                    select(ProjectDocument.original_filename).where(
                        ProjectDocument.document_id == document_id
                    )
                )
            ).all()
        ) == {"renamed.pdf"}
        with pytest.raises(IntegrityError, match="uq_project_documents_filename"):
            await session.execute(
                update(Document)
                .where(Document.id == document_id)
                .values(original_filename="occupied.pdf")
            )
        await session.rollback()
        assert (
            await session.scalar(
                select(Document.original_filename).where(Document.id == document_id)
            )
            == "renamed.pdf"
        )
        assert set(
            (
                await session.scalars(
                    select(ProjectDocument.original_filename).where(
                        ProjectDocument.document_id == document_id
                    )
                )
            ).all()
        ) == {"renamed.pdf"}


@pytest.mark.postgres_concurrency
async def test_concurrent_same_filename_admission_keeps_one_complete_document(
    app_factory, session_factory, pdf_bytes
) -> None:
    project_id = await app_factory.create_project()
    document_ids = [uuid4(), uuid4()]
    start = asyncio.Event()
    source_pdf = ValidatedSourcePdf.from_bytes(
        pdf_bytes,
        filename="racing.pdf",
        title="Concurrent admission",
        max_size_bytes=get_settings().pdf_upload_max_bytes,
    )

    async def admit(document_id):
        async with session_factory() as session:
            await start.wait()
            try:
                await DocumentIngestService(session).create_validated_document_record(
                    project_id=project_id,
                    document_id=document_id,
                    source_pdf=source_pdf,
                    ocr_auto_process_on_upload=False,
                )
                await session.commit()
            except DocumentFilenameConflictError:
                await session.rollback()
                return None
            return document_id

    tasks = [asyncio.create_task(admit(document_id)) for document_id in document_ids]
    start.set()
    outcomes = await asyncio.gather(*tasks)
    (winner,) = [document_id for document_id in outcomes if document_id is not None]
    (loser,) = [document_id for document_id in document_ids if document_id != winner]
    async with session_factory() as session:
        assert await session.get(Document, winner) is not None
        assert await session.get(DocumentArtifact, winner) is not None
        assert await session.get(ProjectDocument, (project_id, winner)) is not None
        assert await session.get(Document, loser) is None
        assert await session.get(DocumentArtifact, loser) is None
        assert await session.get(ProjectDocument, (project_id, loser)) is None
