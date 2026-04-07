from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import select

from app.models.document import Document, DocumentArtifact
from app.models.enums import DocumentStatus
from app.services.document_ocr import DocumentOcrService


class _FakeRuntimeManager:
    def __init__(self) -> None:
        self.calls = 0

    async def ensure_runtime_async(self) -> None:
        self.calls += 1


class _FakeParseResult:
    def __init__(self, markdown_result: str, json_result: dict | list) -> None:
        self.markdown_result = markdown_result
        self.json_result = json_result


class _SuccessfulParser:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def parse(self, path: str, save_layout_visualization: bool = False):
        assert Path(path).exists()
        assert save_layout_visualization is False
        return _FakeParseResult(
            markdown_result="# Parsed OCR",
            json_result={"pages": [[{"index": 1, "content": "Parsed OCR"}]]},
        )


class _FailingParser(_SuccessfulParser):
    def parse(self, path: str, save_layout_visualization: bool = False):
        raise RuntimeError("ocr failed")


async def _seed_document(session_factory, document_id: UUID) -> None:
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
            content_type="application/pdf",
            file_size=15,
            checksum_sha256="a" * 64,
            status=DocumentStatus.ocr_pending,
        )
        artifact = DocumentArtifact(document_id=document_id, source_pdf=b"%PDF-1.4 fake")
        session.add(document)
        session.add(artifact)
        await session.commit()


async def test_document_ocr_service_persists_results(session_factory, monkeypatch, tmp_path) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    monkeypatch.setattr("app.services.document_ocr.ARTIFACTS_ROOT", tmp_path)
    monkeypatch.setattr("app.services.document_ocr.GlmOcr", _SuccessfulParser)
    runtime_manager = _FakeRuntimeManager()
    service = DocumentOcrService(session_factory, runtime_manager=runtime_manager)

    await service.process_document(document_id)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.ocr_ready
        assert artifact.ocr_markdown == "# Parsed OCR"
        assert artifact.ocr_blocks_json == {"pages": [[{"index": 1, "content": "Parsed OCR"}]]}

    workspace = tmp_path / str(document_id)
    assert (workspace / "input" / "source.pdf").exists()
    assert (workspace / "ocr" / "document.md").read_text(encoding="utf-8") == "# Parsed OCR"
    assert runtime_manager.calls == 1


async def test_document_ocr_service_marks_document_failed_on_exception(
    session_factory,
    monkeypatch,
    tmp_path,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id)

    monkeypatch.setattr("app.services.document_ocr.ARTIFACTS_ROOT", tmp_path)
    monkeypatch.setattr("app.services.document_ocr.GlmOcr", _FailingParser)
    service = DocumentOcrService(session_factory, runtime_manager=_FakeRuntimeManager())

    try:
        await service.process_document(document_id)
    except RuntimeError as exc:
        assert str(exc) == "ocr failed"
    else:
        raise AssertionError("Expected OCR failure to be re-raised.")

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.failed
