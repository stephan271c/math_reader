from __future__ import annotations

from uuid import uuid4

import pytest

from app.documents.repositories.artifacts import (
    DocumentArtifactRepository,
    require_ocr_markdown_artifact,
    require_ocr_source_artifact,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact


def _document(document_id):
    return Document(
        id=document_id,
        title="Doc",
        original_filename="doc.pdf",
        content_type="application/pdf",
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


def test_require_ocr_source_artifact_accepts_empty_blocks_payload() -> None:
    artifact = DocumentArtifact(
        document_id=uuid4(),
        ocr_markdown="OCR markdown",
        ocr_blocks_json=[],
    )

    assert require_ocr_source_artifact(artifact, document_id=uuid4()) is artifact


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
async def test_get_required_ocr_markdown_artifact_rejects_missing_markdown(
    session_factory,
    artifact: DocumentArtifact | None,
) -> None:
    document_id = artifact.document_id if artifact is not None else uuid4()
    async with session_factory() as session:
        session.add(_document(document_id))
        if artifact is not None:
            session.add(artifact)
        await session.flush()

        with pytest.raises(ValueError, match="OCR markdown"):
            await DocumentArtifactRepository(
                session
            ).get_required_ocr_markdown_artifact(document_id)


async def test_get_required_ocr_source_artifact_rejects_missing_blocks(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(
            DocumentArtifact(
                document_id=document_id,
                ocr_markdown="OCR markdown",
            )
        )
        await session.flush()

        with pytest.raises(ValueError, match="OCR blocks available"):
            await DocumentArtifactRepository(session).get_required_ocr_source_artifact(
                document_id
            )
