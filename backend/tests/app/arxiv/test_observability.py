from __future__ import annotations

import json
import logging
from uuid import uuid4

from app.arxiv.observability import ArxivAcquisitionDiagnosticAdapter
from app.core.config import Settings
from app.observability.contracts import CorrelationSnapshot
from app.observability.diagnostics import DiagnosticRecorder


async def test_arxiv_adapter_emits_correlated_structured_diagnostic(caplog) -> None:
    document_id = uuid4()
    project_id = uuid4()
    recorder = DiagnosticRecorder(None, Settings(_env_file=None))
    observer = ArxivAcquisitionDiagnosticAdapter(
        recorder,
        correlation=CorrelationSnapshot(
            request_id="req_arxiv_import",
            document_id=document_id,
            project_id=project_id,
        ),
    )

    with caplog.at_level(logging.INFO, logger="app.observability.diagnostics"):
        await observer.record(
            stage="arxiv_pdf",
            status="downloaded",
            message="arXiv PDF acquired.",
            duration_ms=17,
            fields={"remote_pdf_byte_count": 1234},
        )

    diagnostic_json = caplog.records[-1].getMessage().split(" diagnostic=", 1)[1]
    diagnostic = json.loads(diagnostic_json)
    assert diagnostic == {
        "correlation": {
            "document_id": str(document_id),
            "pipeline_phase": "arxiv_import",
            "project_id": str(project_id),
            "request_id": "req_arxiv_import",
        },
        "duration_ms": 17,
        "event": "document_pipeline.arxiv_import.arxiv_pdf.downloaded",
        "fields": {"remote_pdf_byte_count": 1234},
        "status": "downloaded",
    }


async def test_arxiv_adapter_keeps_remote_exception_message_out_of_diagnostic(
    caplog,
) -> None:
    recorder = DiagnosticRecorder(None, Settings(_env_file=None))
    observer = ArxivAcquisitionDiagnosticAdapter(
        recorder,
        correlation=CorrelationSnapshot(document_id=uuid4()),
    )
    error = RuntimeError("remote response included a secret")

    with caplog.at_level(logging.ERROR, logger="app.observability.diagnostics"):
        await observer.record(
            stage="arxiv_metadata",
            status="failed",
            message="arXiv metadata resolution failed.",
            level="error",
            error_type=type(error).__name__,
            exception=error,
        )

    rendered = caplog.records[-1].getMessage()
    assert "remote response included a secret" not in rendered
    assert '"error_type":"RuntimeError"' in rendered
