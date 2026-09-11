from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import hashlib
import json
import logging
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy import func, select

from app.core.config import PipelineDiagnosticDetail, get_settings
from app.arxiv.client import ArxivClient
from app.arxiv.schemas import ArxivDocumentImportRequest
from doc_processing.arxiv import (
    AcquiredArxivDocument,
    ArxivIdentifier,
    ArxivSourceFetch,
    ArxivSourceMagicType,
    ResolvedArxivMetadata,
)
from app.arxiv.models import ArxivDocumentSource
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.arxiv.service import ArxivImportService
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact, DocumentTexSourceCheckpoint
from app.documents.pdf_uploads import ValidatedSourcePdf
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.schemas import AdmittedExtractionPipelineConfig
from app.projects.models import ProjectDocument


class _FakeArxivClient:
    def __init__(self, acquired: AcquiredArxivDocument) -> None:
        self.acquired = acquired
        self.requests: list[ArxivIdentifier] = []

    async def acquire(
        self,
        requested: ArxivIdentifier,
        *,
        observer=None,
    ) -> AcquiredArxivDocument:
        self.requests.append(requested)
        if observer is not None:
            await observer.record(
                stage="arxiv_metadata",
                status="resolved",
            )
            await observer.record(
                stage="arxiv_pdf",
                status="downloaded",
            )
            await observer.record(
                stage="tex_source",
                status=self.acquired.source.status.value,
            )
        return self.acquired


def _ingest(session, session_factory):
    del session_factory
    return DocumentIngestService(session)


def _acquired(
    pdf_bytes: bytes,
    *,
    source: ArxivSourceFetch | None = None,
    title: str | None = "Resolved arXiv title",
    identifier: ArxivIdentifier | None = None,
) -> AcquiredArxivDocument:
    source_payload = b"\\documentclass{article}"
    return AcquiredArxivDocument(
        metadata=ResolvedArxivMetadata(
            identifier=identifier or ArxivIdentifier("2012.34567", 2),
            title=title,
            license_uri="https://creativecommons.org/licenses/by/4.0/",
        ),
        pdf_bytes=pdf_bytes,
        pdf_byte_count=len(pdf_bytes),
        pdf_sha256=hashlib.sha256(pdf_bytes).hexdigest(),
        source=source
        or ArxivSourceFetch.downloaded(
            source_payload,
            magic_type=ArxivSourceMagicType.tex,
        ),
    )


async def _create_project(client, name: str = "arXiv imports") -> str:
    response = await client.post("/api/v1/projects", json={"name": name})
    assert response.status_code == 201, response.text
    return response.json()["id"]


async def _count(session, model) -> int:
    value = await session.scalar(select(func.count()).select_from(model))
    return int(value or 0)


def _captured_diagnostics(caplog) -> list[dict[str, object]]:
    return [
        json.loads(record.getMessage().split("diagnostic=", 1)[1])
        for record in caplog.records
        if "diagnostic=" in record.getMessage()
    ]


@contextmanager
def _capture_diagnostic_logger(caplog) -> Iterator[None]:
    diagnostic_logger = logging.getLogger("app.observability.diagnostics")
    diagnostic_logger.addHandler(caplog.handler)
    try:
        yield
    finally:
        diagnostic_logger.removeHandler(caplog.handler)


async def test_arxiv_import_persists_exact_provenance_and_dispatches_ocr(
    app,
    client,
    session_factory,
    captured_document_tasks,
    pdf_bytes: bytes,
    caplog,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = await _create_project(client)
    fake = _FakeArxivClient(_acquired(pdf_bytes))
    app.state.arxiv_client = fake

    async def configured_statement_extraction(*_args, **_kwargs):
        return AdmittedExtractionPipelineConfig(
            provider_slug="openai",
            remote_model_id="gpt-test",
            api_protocol="chat_completions",
            chunk_limit=30_000,
            concurrency=1,
            reasoning_control_kind=None,
        )

    monkeypatch.setattr(
        "app.projects.routes.resolve_request_extraction_config",
        configured_statement_extraction,
    )

    caplog.set_level(logging.INFO, logger="app.observability.diagnostics")
    with _capture_diagnostic_logger(caplog):
        response = await client.post(
            f"/api/v1/projects/{project_id}/documents/arxiv",
            headers={"X-Request-ID": "req_arxiv_import"},
            json={
                "arxiv_identifier": "https://www.arxiv.org/pdf/2012.34567?download=1",
                "extraction_config": None,
            },
        )

    assert response.status_code == 201, response.text
    body = response.json()
    document_id = UUID(body["id"])
    assert set(body) == {
        "id",
        "title",
        "processing_status",
        "metadata_status",
    }
    assert body["title"] == "Resolved arXiv title"
    assert body["processing_status"] == {
        "phase": "ocr",
        "completed": 0,
        "total": None,
        "failure": None,
    }
    assert fake.requests == [ArxivIdentifier("2012.34567", None)]
    assert len(captured_document_tasks.ocr_calls) == 1
    task_call = captured_document_tasks.ocr_calls[0]
    assert task_call.document_id == str(document_id)
    assert task_call.parent_request_id == "req_arxiv_import"

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        provenance = await session.get(ArxivDocumentSource, document_id)
        assert document is not None
        assert artifact is not None
        assert provenance is not None
        assert document.media_type == "application/pdf"
        assert artifact.source_pdf == pdf_bytes
        checkpoint = await session.get(
            DocumentTexSourceCheckpoint,
            {
                "document_id": document_id,
                "pipeline_generation_id": document.pipeline_generation_id,
            },
        )
        assert checkpoint is not None
        assert provenance.base_id == "2012.34567"
        assert provenance.arxiv_id == "2012.34567v2"
        assert provenance.version == 2
        assert provenance.abstract_url == "https://arxiv.org/abs/2012.34567v2"
        assert provenance.pdf_url == "https://arxiv.org/pdf/2012.34567v2.pdf"
        assert provenance.source_url == "https://arxiv.org/e-print/2012.34567v2"
        assert checkpoint.source_archive == b"\\documentclass{article}"
        assert checkpoint.source_magic_type == ArxivSourceMagicType.tex.value
        assert await _count(session, ProjectDocument) == 1
        submitted_url = "https://www.arxiv.org/pdf/2012.34567?download=1"
        assert submitted_url not in str(
            {
                "abstract_url": provenance.abstract_url,
                "pdf_url": provenance.pdf_url,
                "source_url": provenance.source_url,
            }
        )
    diagnostics = _captured_diagnostics(caplog)
    arxiv_diagnostics = [
        diagnostic
        for diagnostic in diagnostics
        if str(diagnostic["event"]).startswith("document_pipeline.arxiv_import.")
    ]
    assert {
        diagnostic["event"]: diagnostic["outcome"] for diagnostic in arxiv_diagnostics
    } == {
        "document_pipeline.arxiv_import.arxiv_metadata.resolved": "resolved",
        "document_pipeline.arxiv_import.arxiv_pdf.downloaded": "downloaded",
        "document_pipeline.arxiv_import.tex_source.downloaded": "downloaded",
    }
    assert all(
        diagnostic["correlation"]
        == {
            "document_id": str(document_id),
            "pipeline_phase": "arxiv_import",
            "project_id": project_id,
            "request_id": "req_arxiv_import",
        }
        for diagnostic in arxiv_diagnostics
    )
    assert submitted_url not in str(arxiv_diagnostics)


async def test_auto_ocr_without_statement_config_leaves_no_tex_checkpoint(
    app,
    client,
    session_factory,
    captured_document_tasks,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = await _create_project(client, name="OCR-only arXiv import")
    app.state.arxiv_client = _FakeArxivClient(_acquired(pdf_bytes))

    async def no_statement_config(*_args, **_kwargs):
        return None

    monkeypatch.setattr(
        "app.projects.routes.resolve_request_extraction_config",
        no_statement_config,
    )
    response = await client.post(
        f"/api/v1/projects/{project_id}/documents/arxiv",
        json={"arxiv_identifier": "2012.34567"},
    )

    assert response.status_code == 201
    assert len(captured_document_tasks.ocr_calls) == 1
    document_id = UUID(response.json()["id"])
    async with session_factory() as session:
        assert (
            await session.scalar(
                select(func.count())
                .select_from(DocumentTexSourceCheckpoint)
                .where(DocumentTexSourceCheckpoint.document_id == document_id)
            )
            == 0
        )


async def test_arxiv_import_without_auto_processing_keeps_only_exact_identity(
    session_factory,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    project_id = await app_factory.create_project()
    document_id = uuid4()
    fake = _FakeArxivClient(_acquired(pdf_bytes))

    async with session_factory() as session:
        imported = await ArxivImportService(
            session,
            fake,
            _ingest(session, session_factory),
            pdf_upload_max_bytes=get_settings().pdf_upload_max_bytes,
            ocr_auto_process_on_upload=False,
        ).import_document(
            project_id=project_id,
            document_id=document_id,
            requested_identifier=ArxivIdentifier("2012.34567", None),
        )
        await session.commit()

    document = imported.document
    assert document.status == DocumentStatus.uploaded
    assert fake.requests == [ArxivIdentifier("2012.34567", None)]
    async with session_factory() as session:
        assert await session.get(ArxivDocumentSource, document_id) is not None
        assert (
            await session.scalar(
                select(func.count())
                .select_from(DocumentTexSourceCheckpoint)
                .where(DocumentTexSourceCheckpoint.document_id == document_id)
            )
            == 0
        )


async def test_import_service_leaves_source_request_owned_until_processing_admission(
    session_factory,
    app_factory,
    pdf_bytes: bytes,
) -> None:
    project_id = await app_factory.create_project()
    document_id = uuid4()
    fake = _FakeArxivClient(_acquired(pdf_bytes))

    async with session_factory() as session:
        imported = await ArxivImportService(
            session,
            fake,
            _ingest(session, session_factory),
            pdf_upload_max_bytes=get_settings().pdf_upload_max_bytes,
            ocr_auto_process_on_upload=True,
        ).import_document(
            project_id=project_id,
            document_id=document_id,
            requested_identifier=ArxivIdentifier("2012.34567", None),
        )
        await session.commit()

    document = imported.document
    assert fake.requests == [ArxivIdentifier("2012.34567", None)]
    assert imported.source.payload == b"\\documentclass{article}"
    async with session_factory() as session:
        checkpoint = await session.get(
            DocumentTexSourceCheckpoint,
            {
                "document_id": document_id,
                "pipeline_generation_id": document.pipeline_generation_id,
            },
        )
        assert checkpoint is None


async def test_arxiv_import_uses_identifier_fallback_without_acquired_title(
    app,
    client,
    pdf_bytes: bytes,
) -> None:
    project_id = await _create_project(client, name="arXiv title fallback")
    app.state.arxiv_client = _FakeArxivClient(_acquired(pdf_bytes, title=None))

    response = await client.post(
        f"/api/v1/projects/{project_id}/documents/arxiv",
        json={"arxiv_identifier": "2012.34567"},
    )

    assert response.status_code == 201
    assert response.json()["title"] == "arXiv 2012.34567v2"


async def test_arxiv_import_off_skips_observability_wiring(
    app,
    client,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app.state.settings.pipeline_diagnostic_detail = PipelineDiagnosticDetail.OFF
    require_recorder = Mock(
        side_effect=AssertionError("off mode must not resolve a diagnostic recorder")
    )
    monkeypatch.setattr(
        "app.projects.routes.require_diagnostic_recorder", require_recorder
    )
    project_id = await _create_project(client)
    fake = _FakeArxivClient(_acquired(pdf_bytes))
    app.state.arxiv_client = fake
    response = await client.post(
        f"/api/v1/projects/{project_id}/documents/arxiv",
        json={
            "arxiv_identifier": "2012.34567",
            "extraction_config": None,
        },
    )

    assert response.status_code == 201
    require_recorder.assert_not_called()


def test_arxiv_request_keeps_domain_value_and_serializes_as_string() -> None:
    request = ArxivDocumentImportRequest.model_validate(
        {"arxiv_identifier": "https://arxiv.org/abs/2012.34567v2"}
    )

    assert request.arxiv_identifier == ArxivIdentifier("2012.34567", 2)
    assert request.model_dump() == {
        "arxiv_identifier": "2012.34567v2",
        "extraction_config": None,
    }
    assert request.model_dump(mode="json")["arxiv_identifier"] == "2012.34567v2"
    property_schema = ArxivDocumentImportRequest.model_json_schema(mode="validation")[
        "properties"
    ]["arxiv_identifier"]
    assert property_schema == {
        "maxLength": 2048,
        "minLength": 1,
        "description": (
            "A bare arXiv ID, an arXiv:-prefixed ID, or a recognized arXiv URL; "
            "serialized as the normalized ID."
        ),
        "title": "Arxiv Identifier",
        "type": "string",
    }


@pytest.mark.parametrize(
    ("requested", "resolved"),
    [
        (ArxivIdentifier("2012.34567", None), ArxivIdentifier("2012.40014", 1)),
        (ArxivIdentifier("2012.34567", 2), ArxivIdentifier("2012.34567", 3)),
    ],
)
async def test_repository_rejects_resolved_identity_mismatch(
    session_factory,
    requested: ArxivIdentifier,
    resolved: ArxivIdentifier,
) -> None:
    async with session_factory() as session:
        with pytest.raises(ValueError, match="disagrees with the request"):
            await ArxivDocumentSourceRepository(session).create(
                document_id=uuid4(),
                requested_identifier=requested,
                metadata=ResolvedArxivMetadata(resolved, None, None),
            )


async def test_arxiv_provenance_insert_is_minimal_product_identity(
    session_factory,
    app_factory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_document()
    acquired = _acquired(pdf_bytes)

    async with session_factory() as session:

        async def reject_refresh(*_args, **_kwargs) -> None:
            raise AssertionError("unused arXiv provenance must not be refreshed")

        monkeypatch.setattr(session, "refresh", reject_refresh)
        record = await ArxivDocumentSourceRepository(session).create(
            document_id=document_id,
            requested_identifier=ArxivIdentifier("2012.34567", None),
            metadata=acquired.metadata,
        )

    assert set(record.__table__.columns.keys()) == {"document_id", "arxiv_id"}
    assert record.arxiv_id == "2012.34567v2"


async def test_failed_arxiv_provenance_write_rolls_back_creation_graph(
    session_factory,
    app_factory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = await app_factory.create_project()
    document_id = uuid4()

    async with session_factory() as session:
        service = ArxivImportService(
            session,
            _FakeArxivClient(_acquired(pdf_bytes)),
            _ingest(session, session_factory),
            pdf_upload_max_bytes=get_settings().pdf_upload_max_bytes,
            ocr_auto_process_on_upload=get_settings().ocr_auto_process_on_upload,
        )
        persist_provenance = service.sources.create

        async def fail_after_provenance_insert(**kwargs):
            await persist_provenance(**kwargs)
            raise RuntimeError("provenance write failed")

        monkeypatch.setattr(service.sources, "create", fail_after_provenance_insert)
        with pytest.raises(RuntimeError, match="provenance write failed"):
            await service.import_document(
                project_id=project_id,
                document_id=document_id,
                requested_identifier=ArxivIdentifier("2012.34567", None),
            )
        await session.rollback()

    async with session_factory() as session:
        assert await session.get(Document, document_id) is None
        assert await session.get(DocumentArtifact, document_id) is None
        assert await session.get(ArxivDocumentSource, document_id) is None
        assert (
            await session.get(
                ProjectDocument,
                {"project_id": project_id, "document_id": document_id},
            )
            is None
        )


@pytest.mark.parametrize(
    ("requested", "resolved"),
    [
        (ArxivIdentifier("2012.34567", None), ArxivIdentifier("2012.40014", 1)),
        (ArxivIdentifier("2012.34567", 2), ArxivIdentifier("2012.34567", 3)),
    ],
)
async def test_import_service_rejects_identity_mismatch_before_document_work(
    session_factory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
    requested: ArxivIdentifier,
    resolved: ArxivIdentifier,
) -> None:
    validation = Mock(side_effect=AssertionError("PDF validation must not run"))
    document_create = AsyncMock(
        side_effect=AssertionError("document creation must not run")
    )
    source_create = AsyncMock(
        side_effect=AssertionError("source persistence must not run")
    )
    monkeypatch.setattr(ValidatedSourcePdf, "from_bytes", validation)

    async with session_factory() as session:
        service = ArxivImportService(
            session,
            _FakeArxivClient(_acquired(pdf_bytes, identifier=resolved)),
            _ingest(session, session_factory),
            pdf_upload_max_bytes=get_settings().pdf_upload_max_bytes,
            ocr_auto_process_on_upload=get_settings().ocr_auto_process_on_upload,
        )
        monkeypatch.setattr(
            service.ingest,
            "create_validated_document_record",
            document_create,
        )
        monkeypatch.setattr(service.sources, "create", source_create)

        with pytest.raises(ValueError, match="disagrees with the request"):
            await service.import_document(
                project_id=uuid4(),
                document_id=uuid4(),
                requested_identifier=requested,
            )

    validation.assert_not_called()
    document_create.assert_not_awaited()
    source_create.assert_not_awaited()


async def test_pdf_validation_failure_survives_observer_failure(
    session_factory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validation_error = ValueError("invalid PDF")
    monkeypatch.setattr(
        ValidatedSourcePdf,
        "from_bytes",
        Mock(side_effect=validation_error),
    )
    observer = Mock()
    observer.record = AsyncMock(side_effect=RuntimeError("diagnostics unavailable"))
    arxiv_client = Mock()
    arxiv_client.acquire = AsyncMock(return_value=_acquired(pdf_bytes))

    async with session_factory() as session:
        service = ArxivImportService(
            session,
            arxiv_client,
            _ingest(session, session_factory),
            pdf_upload_max_bytes=get_settings().pdf_upload_max_bytes,
            ocr_auto_process_on_upload=get_settings().ocr_auto_process_on_upload,
        )

        with pytest.raises(ValueError) as exc_info:
            await service.import_document(
                project_id=uuid4(),
                document_id=uuid4(),
                requested_identifier=ArxivIdentifier("2012.34567", None),
                observer=observer,
            )

    assert exc_info.value is validation_error
    observer.record.assert_awaited_once_with(
        stage="arxiv_pdf",
        status="failed",
        level="error",
        duration_ms=None,
        error_type="ValueError",
    )


async def test_pdf_validation_without_observer_skips_observability(
    session_factory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validation_error = ValueError("invalid PDF")
    monkeypatch.setattr(
        ValidatedSourcePdf,
        "from_bytes",
        Mock(side_effect=validation_error),
    )
    arxiv_client = Mock()
    arxiv_client.acquire = AsyncMock(return_value=_acquired(pdf_bytes))

    async with session_factory() as session:
        service = ArxivImportService(
            session,
            arxiv_client,
            _ingest(session, session_factory),
            pdf_upload_max_bytes=get_settings().pdf_upload_max_bytes,
            ocr_auto_process_on_upload=get_settings().ocr_auto_process_on_upload,
        )

        with pytest.raises(ValueError) as exc_info:
            await service.import_document(
                project_id=uuid4(),
                document_id=uuid4(),
                requested_identifier=ArxivIdentifier("2012.34567", None),
            )

    assert exc_info.value is validation_error


async def test_arxiv_import_network_retries_persist_and_dispatch_once(
    app,
    client,
    session_factory,
    captured_document_tasks,
    pdf_bytes: bytes,
    monkeypatch,
) -> None:
    project_id = await _create_project(client)
    requests_by_kind = {"metadata": 0, "pdf": 0, "source": 0}
    atom = b"""<feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>https://arxiv.org/abs/2012.34567</id>
        <link href="https://arxiv.org/pdf/2012.34567v2.pdf"/>
      </entry>
    </feed>"""

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "export.arxiv.org":
            kind = "metadata"
            payload = atom
        elif request.url.path.startswith("/pdf/"):
            kind = "pdf"
            payload = pdf_bytes
        else:
            kind = "source"
            payload = b"\\documentclass{article}"
        requests_by_kind[kind] += 1
        if requests_by_kind[kind] == 1:
            return httpx.Response(503, request=request)
        return httpx.Response(200, content=payload, request=request)

    monkeypatch.setattr("app.arxiv.client._RETRY_DELAY_SECONDS", 0)
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.arxiv_client = ArxivClient(
        http_client,
        app.state.settings,
        metadata_request_gate=app.state.arxiv_request_gate,
    )
    try:
        response = await client.post(
            f"/api/v1/projects/{project_id}/documents/arxiv",
            json={"arxiv_identifier": "2012.34567"},
        )
    finally:
        await http_client.aclose()

    assert response.status_code == 201
    assert requests_by_kind == {"metadata": 2, "pdf": 2, "source": 2}
    assert len(captured_document_tasks.ocr_calls) == 1
    async with session_factory() as session:
        assert await _count(session, Document) == 1
        assert await _count(session, DocumentArtifact) == 1
        assert await _count(session, ArxivDocumentSource) == 1
        assert await _count(session, ProjectDocument) == 1


async def test_arxiv_import_succeeds_when_source_is_unavailable(
    app,
    client,
    session_factory,
    captured_document_tasks,
    pdf_bytes: bytes,
) -> None:
    project_id = await _create_project(client)
    source = ArxivSourceFetch.unavailable("source_http_404")
    app.state.arxiv_client = _FakeArxivClient(_acquired(pdf_bytes, source=source))

    response = await client.post(
        f"/api/v1/projects/{project_id}/documents/arxiv",
        json={"arxiv_identifier": "2012.34567v2"},
    )

    assert response.status_code == 201
    assert len(captured_document_tasks.ocr_calls) == 1
    assert captured_document_tasks.ocr_calls[0].document_id == response.json()["id"]
    document_id = UUID(response.json()["id"])
    async with session_factory() as session:
        provenance = await session.get(
            ArxivDocumentSource,
            document_id,
        )
        assert provenance is not None
        assert provenance.arxiv_id == "2012.34567v2"
        assert (
            await session.scalar(
                select(func.count())
                .select_from(DocumentTexSourceCheckpoint)
                .where(DocumentTexSourceCheckpoint.document_id == document_id)
            )
            == 0
        )


async def test_arxiv_import_validates_project_and_body_before_remote_work(
    app,
    client,
    pdf_bytes: bytes,
) -> None:
    fake = _FakeArxivClient(_acquired(pdf_bytes))
    app.state.arxiv_client = fake

    missing_project = await client.post(
        f"/api/v1/projects/{uuid4()}/documents/arxiv",
        json={"arxiv_identifier": "2012.34567"},
    )
    invalid_identifier = await client.post(
        f"/api/v1/projects/{uuid4()}/documents/arxiv",
        json={"arxiv_identifier": "https://arxiv.org.evil.test/abs/2012.34567"},
    )

    assert missing_project.status_code == 404
    assert invalid_identifier.status_code == 422
    assert fake.requests == []


async def test_arxiv_import_validates_config_before_remote_work(
    app,
    client,
    pdf_bytes: bytes,
) -> None:
    project_id = await _create_project(client)
    fake = _FakeArxivClient(_acquired(pdf_bytes))
    app.state.arxiv_client = fake

    response = await client.post(
        f"/api/v1/projects/{project_id}/documents/arxiv",
        json={
            "arxiv_identifier": "2012.34567",
            "extraction_config": {"chunk_limit": 0},
        },
    )

    assert response.status_code == 422
    assert fake.requests == []


async def test_invalid_arxiv_pdf_persists_nothing(
    app,
    client,
    session_factory,
    caplog,
) -> None:
    project_id = await _create_project(client)
    app.state.arxiv_client = _FakeArxivClient(_acquired(b"<html>not a PDF</html>"))

    caplog.set_level(logging.INFO, logger="app.observability.diagnostics")
    with _capture_diagnostic_logger(caplog):
        response = await client.post(
            f"/api/v1/projects/{project_id}/documents/arxiv",
            json={
                "arxiv_identifier": "2012.34567",
                "extraction_config": None,
            },
        )

    assert response.status_code == 422
    async with session_factory() as session:
        assert await _count(session, Document) == 0
        assert await _count(session, DocumentArtifact) == 0
        assert await _count(session, ArxivDocumentSource) == 0
        assert await _count(session, ProjectDocument) == 0
    pdf_diagnostics = [
        diagnostic
        for diagnostic in _captured_diagnostics(caplog)
        if str(diagnostic["event"]).startswith(
            "document_pipeline.arxiv_import.arxiv_pdf."
        )
    ]
    assert {diagnostic["outcome"] for diagnostic in pdf_diagnostics} == {
        "downloaded",
        "failed",
    }
    failed = next(
        diagnostic
        for diagnostic in pdf_diagnostics
        if diagnostic["outcome"] == "failed"
    )
    assert failed["error_type"] == "InvalidPdfUploadError"
    assert "error_message" not in failed


async def test_arxiv_queue_failure_preserves_document_as_failed(
    app,
    client,
    session_factory,
    captured_document_tasks,
    pdf_bytes: bytes,
) -> None:
    project_id = await _create_project(client)
    app.state.arxiv_client = _FakeArxivClient(_acquired(pdf_bytes))
    captured_document_tasks.fail_ocr_with(RuntimeError("broker unavailable"))

    response = await client.post(
        f"/api/v1/projects/{project_id}/documents/arxiv",
        json={"arxiv_identifier": "2012.34567"},
    )

    assert response.status_code == 201
    document_id = UUID(response.json()["id"])
    assert response.json()["processing_status"] == {
        "phase": "ocr",
        "completed": 0,
        "total": None,
        "failure": "failed",
    }
    async with session_factory() as session:
        assert await session.get(Document, document_id) is not None
        assert await session.get(DocumentArtifact, document_id) is not None
        assert await session.get(ArxivDocumentSource, document_id) is not None
        assert (
            await session.scalar(
                select(func.count())
                .select_from(DocumentTexSourceCheckpoint)
                .where(DocumentTexSourceCheckpoint.document_id == document_id)
            )
            == 0
        )


async def test_duplicate_arxiv_imports_reject_filename_conflict_without_enqueuing(
    app,
    client,
    session_factory,
    captured_document_tasks,
    pdf_bytes: bytes,
) -> None:
    project_id = await _create_project(client)
    app.state.arxiv_client = _FakeArxivClient(_acquired(pdf_bytes))

    responses = [
        await client.post(
            f"/api/v1/projects/{project_id}/documents/arxiv",
            json={"arxiv_identifier": "2012.34567v2"},
        )
        for _ in range(2)
    ]

    assert [response.status_code for response in responses] == [201, 409]
    assert responses[1].json()["error"]["code"] == "document_filename_conflict"
    assert len(captured_document_tasks.ocr_calls) == 1
    async with session_factory() as session:
        for model in (Document, DocumentArtifact, ArxivDocumentSource, ProjectDocument):
            assert await _count(session, model) == 1
        original = await session.get(Document, UUID(responses[0].json()["id"]))
        assert original is not None
        assert original.original_filename == "2012.34567v2.pdf"

    upload_response = await client.post(
        f"/api/v1/projects/{project_id}/documents/upload",
        files={"file": ("2012.34567v2.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_response.status_code == 409
    assert upload_response.json()["error"]["code"] == "document_filename_conflict"
    assert len(captured_document_tasks.ocr_calls) == 1


async def test_same_arxiv_filename_is_valid_in_different_projects(
    app,
    client,
    pdf_bytes: bytes,
) -> None:
    app.state.arxiv_client = _FakeArxivClient(_acquired(pdf_bytes))
    document_ids = []
    for name in ("First import project", "Second import project"):
        project_id = await _create_project(client, name)
        response = await client.post(
            f"/api/v1/projects/{project_id}/documents/arxiv",
            json={"arxiv_identifier": "2012.34567v2"},
        )
        assert response.status_code == 201
        document_ids.append(response.json()["id"])
    assert document_ids[0] != document_ids[1]
