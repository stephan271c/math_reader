from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import event

import app.db.models  # noqa: F401
from app.documents.repositories.artifacts import (
    DocumentArtifactRepository,
    require_ocr_markdown_artifact,
    require_ocr_source_artifact,
    require_ocr_text_artifact,
)
from app.documents.repositories.documents import DocumentsRepository
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact


def _document(document_id):
    return Document(
        id=document_id,
        title="Doc",
        original_filename="doc.pdf",
        file_size=10,
        checksum_sha256="a" * 64,
        status=DocumentStatus.uploaded,
    )


@pytest.mark.parametrize(
    "artifact",
    [
        None,
        DocumentArtifact(document_id=uuid4(), ocr_markdown=None),
        DocumentArtifact(document_id=uuid4(), ocr_markdown=123),  # type: ignore[arg-type]
        DocumentArtifact(document_id=uuid4(), ocr_markdown=""),
        DocumentArtifact(document_id=uuid4(), ocr_markdown=" \n\t"),
    ],
)
def test_require_ocr_markdown_artifact_rejects_missing_markdown(
    artifact: DocumentArtifact | None,
) -> None:
    with pytest.raises(ValueError, match="OCR markdown"):
        require_ocr_markdown_artifact(artifact, document_id=uuid4())


def test_require_ocr_markdown_artifact_returns_valid_artifact() -> None:
    artifact = DocumentArtifact(document_id=uuid4(), ocr_markdown="OCR markdown")

    assert require_ocr_markdown_artifact(artifact, document_id=uuid4()) is artifact


def test_require_ocr_source_artifact_rejects_missing_blocks() -> None:
    artifact = DocumentArtifact(document_id=uuid4(), ocr_markdown="OCR markdown")

    with pytest.raises(ValueError, match="OCR blocks available"):
        require_ocr_source_artifact(artifact, document_id=uuid4())


def test_require_ocr_text_artifact_accepts_empty_blocks_payload() -> None:
    artifact = DocumentArtifact(
        document_id=uuid4(),
        ocr_markdown="OCR markdown",
        ocr_blocks_json=[],
    )

    assert require_ocr_text_artifact(artifact, document_id=uuid4()) is artifact


@pytest.mark.parametrize("source_pdf", [None, b""])
def test_require_ocr_source_artifact_rejects_missing_source_pdf(
    source_pdf: bytes | None,
) -> None:
    artifact = DocumentArtifact(
        document_id=uuid4(),
        ocr_markdown="OCR markdown",
        ocr_blocks_json=[],
        source_pdf=source_pdf,
    )

    with pytest.raises(ValueError, match="source PDF bytes"):
        require_ocr_source_artifact(artifact, document_id=uuid4())


def test_require_ocr_source_artifact_accepts_empty_blocks_payload_with_source_pdf() -> (
    None
):
    artifact = DocumentArtifact(
        document_id=uuid4(),
        ocr_markdown="OCR markdown",
        ocr_blocks_json=[],
        source_pdf=b"%PDF-1.4 source",
    )

    assert require_ocr_source_artifact(artifact, document_id=uuid4()) is artifact


async def test_get_required_ocr_markdown_artifact_rejects_missing_persisted_row(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        session.add(_document(document_id))
        await session.flush()

        with pytest.raises(ValueError, match="OCR markdown"):
            await DocumentArtifactRepository(
                session
            ).get_required_ocr_markdown_artifact(document_id)


async def test_get_required_ocr_source_artifact_returns_persisted_artifact(
    session_factory,
) -> None:
    document_id = uuid4()
    source_pdf = b"%PDF-1.4 source"
    ocr_blocks = [[{"text": "OCR block"}]]
    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(
            DocumentArtifact(
                document_id=document_id,
                ocr_markdown="OCR markdown",
                ocr_blocks_json=ocr_blocks,
                source_pdf=source_pdf,
            )
        )
        await session.flush()
        session.expunge_all()

        artifact = await DocumentArtifactRepository(
            session
        ).get_required_ocr_source_artifact(document_id)

    assert artifact.document_id == document_id
    assert artifact.ocr_markdown == "OCR markdown"
    assert artifact.ocr_blocks_json == ocr_blocks
    assert artifact.source_pdf == source_pdf


async def test_get_required_ocr_source_artifact_delegates_required_source_validation(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(
            DocumentArtifact(
                document_id=document_id,
                ocr_markdown="OCR markdown",
                ocr_blocks_json=[],
            )
        )
        await session.flush()

        with pytest.raises(ValueError, match="source PDF bytes"):
            await DocumentArtifactRepository(session).get_required_ocr_source_artifact(
                document_id
            )


async def test_annotation_snapshot_replace_is_atomic_and_revision_fenced(
    session_factory,
) -> None:
    document_id = uuid4()
    snapshot = {
        "version": 1,
        "annotations": [],
        "deleted_annotation_ids": ["source-note"],
    }
    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=b"%PDF-1.4 source",
            )
        )
        await session.commit()

    async with session_factory() as session:
        repository = DocumentArtifactRepository(session)
        assert await repository.replace_annotations_if_revision_matches(
            document_id=document_id,
            expected_revision=0,
            annotations_json=snapshot,
        )
        assert not await repository.replace_annotations_if_revision_matches(
            document_id=document_id,
            expected_revision=0,
            annotations_json={
                "version": 1,
                "annotations": [],
                "deleted_annotation_ids": ["stale"],
            },
        )
        await session.commit()

    async with session_factory() as session:
        state = await DocumentArtifactRepository(session).get_annotation_state(
            document_id
        )
    assert state is not None
    assert state.annotation_revision == 1
    assert state.annotations_json == snapshot


async def test_pdf_scalar_projections_do_not_select_unrelated_payloads(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=b"%PDF-1.4 source",
                ocr_markdown="large OCR payload",
                annotations_json={
                    "version": 1,
                    "annotations": [],
                    "deleted_annotation_ids": [],
                },
            )
        )
        await session.commit()

    statements: list[str] = []
    engine = session_factory.kw["bind"]

    def capture_sql(conn, cursor, statement, parameters, context, executemany):
        del conn, cursor, parameters, context, executemany
        if statement.lstrip().lower().startswith("select"):
            statements.append(" ".join(statement.lower().split()))

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        async with session_factory() as session:
            source = await DocumentsRepository(session).get_source_pdf_read(document_id)
            presence = await DocumentsRepository(session).get_pdf_presence(document_id)
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert source is not None
    assert source.source_pdf == b"%PDF-1.4 source"
    assert presence is not None
    assert presence.has_source_pdf
    assert len(statements) == 2
    source_select, presence_select = statements
    assert "document_artifacts.source_pdf" in source_select
    assert "annotations_json" not in source_select
    assert "ocr_markdown" not in source_select
    assert "source_pdf is not null" in presence_select
    assert "annotations_json" not in presence_select
    assert "ocr_markdown" not in presence_select
