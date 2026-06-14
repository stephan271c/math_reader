from __future__ import annotations

from uuid import uuid4

import pytest

from app.documents.artifact_repository import (
    require_ocr_markdown_artifact,
    require_ocr_source_artifact,
)
from app.documents.models import DocumentArtifact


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
