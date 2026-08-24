from __future__ import annotations

import asyncio
from dataclasses import replace
import io
import logging
from pathlib import Path
import tarfile
from threading import Event
from uuid import uuid4

import pytest
from sqlalchemy import select

import app.ingestion.tex_source as tex_source_module
import doc_processing.tex_source.extraction as tex_extraction_module
from app.core.config import PipelineDiagnosticDetail, Settings
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.documents.enums import DocumentStatus
from app.ingestion.statements import StatementExtractionService
from app.ingestion.tex_source import (
    OptionalTexSourceFailure,
    PersistedTexSourceInvariantError,
    load_document_tex_result,
)
from app.statement_index.models import DocumentStatement
from tests.app.observability.recording import diagnostic_events
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.selection.shards import ALIGNMENT_VERSION
from doc_processing.tex_source import (
    TexCompilationArtifacts,
    TexExtractionResult,
    TexSourceDiagnostic,
    extract_tex_directory,
)
from doc_processing.tex_source.compiler_session import _TexCompilerCancelled
from doc_processing.tex_source.synctex import SynctexPageHints
from tests.app.ingestion.tex_source.scenarios import (
    _reconciliation_summary,
    _seed_arxiv_source,
    _tex_result,
)
from tests.app.statement_pipeline_fakes import build_statement_pipeline_result
from tests.ocr_fixtures import canonical_ocr_payload


def _stub_statement_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    async def store_resolved_statements(self, **kwargs):
        del self
        return len(kwargs["result"].resolved_statements["statements"])

    monkeypatch.setattr(
        StatementExtractionService,
        "_store_resolved_statements",
        store_resolved_statements,
    )


async def test_ordinary_pdf_document_never_constructs_aux_runner(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )

    def forbidden_compiler(*args, **kwargs):
        raise AssertionError("ordinary PDF reached the AUX runner")

    monkeypatch.setattr(
        "app.ingestion.tex_source.extract_tex_source", forbidden_compiler
    )

    assert (
        await load_document_tex_result(session_factory, document_id=document_id) is None
    )


async def test_valid_exact_arxiv_source_uses_trusted_local_profile(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    source_payload = (
        rb"\documentclass{article}\newtheorem{theorem}{Theorem}"
        rb"\begin{document}\begin{theorem}True.\end{theorem}\end{document}"
    )
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="True.",
        ocr_blocks_json=canonical_ocr_payload("True.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=source_payload)

    def stub_extract_tex_source(archive_path, workspace, **kwargs):
        assert archive_path.read_bytes() == source_payload
        assert archive_path.parent == workspace
        assert set(kwargs) == {
            "compiler_session_enabled",
            "compiler_timeout_seconds",
            "cancellation_event",
        }
        assert kwargs["compiler_session_enabled"] is True
        assert kwargs["compiler_timeout_seconds"] == 12.5
        assert isinstance(kwargs["cancellation_event"], Event)
        return replace(
            _tex_result().compilation,
            traced_root="source-artifact.tex",
            traced_inputs=("source-artifact.tex",),
        )

    monkeypatch.setattr(
        "app.ingestion.tex_source.extract_tex_source",
        lambda *args, **kwargs: replace(
            _tex_result(), compilation=stub_extract_tex_source(*args, **kwargs)
        ),
    )
    result = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_timeout_seconds=12.5,
    )

    assert result.compilation.traced_root == "source-artifact.tex"


async def test_internal_tex_contract_value_error_remains_fatal(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(
        session_factory,
        document_id,
        payload=(
            rb"\documentclass{article}\begin{document}"
            rb"\begin{theorem}True.\end{theorem}\end{document}"
        ),
    )

    def fail_contract_validation(*args, **kwargs):
        raise ValueError("statement text does not match its raw source span")

    monkeypatch.setattr(
        "doc_processing.tex_source.extraction.prepare_tex_directory",
        fail_contract_validation,
    )

    with pytest.raises(ValueError, match="raw source span"):
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_compilation_enabled=False,
        )


async def test_internal_tex_finalization_value_error_remains_fatal(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(
        session_factory,
        document_id,
        payload=(
            rb"\documentclass{article}\begin{document}"
            rb"\begin{theorem}True.\end{theorem}\end{document}"
        ),
    )

    def fail_contract_validation(*args, **kwargs):
        raise ValueError("prepared transaction disagrees with the source graph")

    monkeypatch.setattr(
        "doc_processing.tex_source.extraction.finalize_tex_analysis",
        fail_contract_validation,
    )

    with pytest.raises(ValueError, match="prepared transaction"):
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_compilation_enabled=False,
        )


async def test_typed_invalid_source_result_degrades_with_bounded_codes(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id)
    invalid = TexExtractionResult(
        schema_version=1,
        status="invalid",
        selected_root=None,
        reachable_files=(),
        alternative_roots=(),
        source_tree_hash=None,
        statements=(),
        proof_candidates=(),
        reference_mentions=(),
        reference_targets=(),
        compilation=TexCompilationArtifacts(),
        diagnostics=(
            TexSourceDiagnostic(
                code="archive_invalid",
                message="raw source detail that must not cross the boundary",
                severity="error",
            ),
        ),
    )
    monkeypatch.setattr(
        "app.ingestion.tex_source.extract_tex_source",
        lambda *args, **kwargs: invalid,
    )

    with pytest.raises(OptionalTexSourceFailure) as raised:
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_compilation_enabled=False,
        )

    assert raised.value.reason == "invalid_source"
    assert raised.value.source_status == "invalid"
    assert raised.value.diagnostic_codes == ("archive_invalid",)
    assert "raw source detail" not in str(raised.value)


async def test_source_processing_oserror_is_explicit_optional_degradation(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id)

    def fail_source_io(*args, **kwargs):
        raise OSError("private workspace path")

    monkeypatch.setattr("app.ingestion.tex_source.extract_tex_source", fail_source_io)

    with pytest.raises(OptionalTexSourceFailure) as raised:
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_compilation_enabled=False,
        )

    assert raised.value.reason == "source_processing_io"
    assert raised.value.source_status is None
    assert raised.value.diagnostic_codes == ()
    assert "private workspace path" not in str(raised.value)


def _tar_with_member(member_name: str) -> bytes:
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        info = tarfile.TarInfo(member_name)
        info.size = 0
        archive.addfile(info, io.BytesIO())
    return payload.getvalue()


@pytest.mark.parametrize(
    "member_name",
    [
        "../../private-workspace/secret.tex",
        "/".join(["deep"] * 25) + "/paper.tex",
    ],
    ids=("path traversal", "path depth resource limit"),
)
async def test_rejected_archive_bytes_remain_fatal_and_private(
    session_factory,
    app_factory,
    member_name: str,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(
        session_factory,
        document_id,
        payload=_tar_with_member(member_name),
    )

    with pytest.raises(PersistedTexSourceInvariantError) as raised:
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_compilation_enabled=False,
        )

    assert str(raised.value) == (
        "TeX source materialization was rejected by a strict boundary."
    )
    assert "private-workspace" not in str(raised.value)
    assert "secret.tex" not in str(raised.value)


async def test_disabling_aux_preserves_structural_tex_extraction(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    source_payload = (
        rb"\documentclass{article}\newtheorem{theorem}{Theorem}"
        rb"\begin{document}\begin{theorem}True.\end{theorem}\end{document}"
    )
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="True.",
        ocr_blocks_json=canonical_ocr_payload("True.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=source_payload)

    def forbidden_compiler(*args, **kwargs):
        raise AssertionError("disabled AUX execution constructed the runner")

    monkeypatch.setattr(
        tex_extraction_module,
        "open_tex_compiler_session",
        forbidden_compiler,
    )
    result = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_compilation_enabled=False,
    )

    assert result.status == "available"
    assert result.compilation.mappings_available is False
    assert result.compilation.traced is False
    assert [statement.raw_tex for statement in result.statements] == ["True."]


def test_cancellation_after_structural_preparation_skips_final_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "main.tex").write_text(
        r"\documentclass{article}\begin{document}"
        r"\begin{theorem}Stable theorem.\end{theorem}\end{document}",
        encoding="utf-8",
    )
    cancelled = Event()
    prepare_calls = 0
    final_compile_calls = 0
    finalization_calls = 0
    original_prepare = tex_extraction_module.prepare_tex_directory

    class PreparedCancellationSession:
        compilation_artifacts = TexCompilationArtifacts()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def _raise_if_cancelled(self):
            if cancelled.is_set():
                raise _TexCompilerCancelled()

        def query_page_hints(self, **kwargs):
            nonlocal final_compile_calls
            final_compile_calls += 1
            return SynctexPageHints.empty()

    def prepared_session(*args, cancellation_event: Event | None, **kwargs):
        del args, kwargs
        assert cancellation_event is cancelled
        return PreparedCancellationSession()

    def prepare_and_cancel(*args, **kwargs):
        nonlocal prepare_calls
        prepared = original_prepare(*args, **kwargs)
        prepare_calls += 1
        cancelled.set()
        return prepared

    def forbidden_finalization(*args, **kwargs):
        nonlocal finalization_calls
        finalization_calls += 1
        raise AssertionError("cancelled extraction reached semantic finalization")

    monkeypatch.setattr(
        tex_extraction_module,
        "open_tex_compiler_session",
        prepared_session,
    )
    monkeypatch.setattr(
        tex_extraction_module,
        "prepare_tex_directory",
        prepare_and_cancel,
    )
    monkeypatch.setattr(
        tex_extraction_module,
        "finalize_tex_analysis",
        forbidden_finalization,
    )

    with pytest.raises(_TexCompilerCancelled):
        extract_tex_directory(
            tmp_path,
            compiler_session_enabled=True,
            cancellation_event=cancelled,
        )

    assert prepare_calls == 1
    assert final_compile_calls == 0
    assert finalization_calls == 0


async def test_cancelled_tex_load_cleans_workspace_and_rerun_starts_fresh(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    source_payload = (
        rb"\documentclass{article}\begin{document}"
        rb"\begin{theorem}Stable theorem.\end{theorem}\end{document}"
    )
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Stable theorem.",
        ocr_blocks_json=canonical_ocr_payload("Stable theorem.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=source_payload)
    started = Event()
    cancellation_observed = Event()
    release_aux = Event()
    analysis_calls = 0
    aux_calls = 0
    first_source_root: Path | None = None
    original_analyze = tex_extraction_module._analyze_source_tree

    def counted_analyze(*args, **kwargs):
        nonlocal analysis_calls
        analysis_calls += 1
        return original_analyze(*args, **kwargs)

    class CancellingSession:
        def __init__(
            self,
            source_root: Path,
            cancellation_event: Event,
            call_number: int,
        ) -> None:
            self.source_root = source_root
            self.cancellation_event = cancellation_event
            self.call_number = call_number
            self.compilation_artifacts = TexCompilationArtifacts(
                warning_codes=("latex_compile_failed",)
            )

        def __enter__(self):
            if self.call_number == 1:
                started.set()
                assert self.cancellation_event.wait(timeout=2)
                cancellation_observed.set()
                assert release_aux.wait(timeout=2)
                raise _TexCompilerCancelled()
            return self

        def __exit__(self, *args):
            return None

        def query_page_hints(self, **kwargs):
            return SynctexPageHints.empty()

        def _raise_if_cancelled(self):
            if self.cancellation_event.is_set():
                raise _TexCompilerCancelled()

    def cancelling_session(
        source_root: Path,
        *,
        cancellation_event: Event | None,
        **kwargs,
    ):
        nonlocal aux_calls, first_source_root
        del kwargs
        aux_calls += 1
        assert cancellation_event is not None
        if aux_calls == 1:
            first_source_root = source_root
        return CancellingSession(source_root, cancellation_event, aux_calls)

    monkeypatch.setattr(tex_extraction_module, "_analyze_source_tree", counted_analyze)
    monkeypatch.setattr(
        tex_extraction_module, "open_tex_compiler_session", cancelling_session
    )
    task = asyncio.create_task(
        load_document_tex_result(session_factory, document_id=document_id)
    )
    assert await asyncio.to_thread(started.wait, 1)

    task.cancel()
    assert await asyncio.to_thread(cancellation_observed.wait, 1)
    assert first_source_root is not None
    assert first_source_root.exists()
    assert not task.done()

    release_aux.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert not first_source_root.exists()
    retried = await load_document_tex_result(
        session_factory,
        document_id=document_id,
    )

    assert retried is not None
    assert retried.compilation.warning_codes == ("latex_compile_failed",)
    assert [statement.raw_tex for statement in retried.statements] == [
        "Stable theorem."
    ]
    # The cancelled run unwinds the compiler session before semantic analysis;
    # only the deliberate retry reaches source preparation.
    assert analysis_calls == 1
    assert aux_calls == 2


async def test_cancelled_tex_load_does_not_suppress_a_deliberate_rerun(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=b"archive-bytes")
    started = Event()
    calls = 0

    def blocking_extract(
        payload: bytes,
        *,
        cancellation_event: Event | None,
        **kwargs,
    ) -> TexExtractionResult:
        nonlocal calls
        calls += 1
        assert cancellation_event is not None
        if calls == 1:
            started.set()
            assert cancellation_event.wait(timeout=2)
        return _tex_result()

    monkeypatch.setattr(tex_source_module, "_extract_source_archive", blocking_extract)
    task = asyncio.create_task(
        load_document_tex_result(session_factory, document_id=document_id)
    )
    assert await asyncio.to_thread(started.wait, 1)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert (
        await load_document_tex_result(session_factory, document_id=document_id)
        is not None
    )
    assert calls == 2


async def test_tex_extraction_failure_is_bounded_and_fatal(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )

    async def fail_load(*args, **kwargs):
        raise RuntimeError("raw source path and compiler log must not persist")

    monkeypatch.setattr("app.ingestion.statements.load_document_tex_result", fail_load)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        expected_generation_id = document.pipeline_generation_id

    with pytest.raises(RuntimeError, match="raw source path"):
        await StatementExtractionService(
            session_factory,
            settings=Settings(
                _env_file=None,
            ),
        ).run_statement_extraction(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            config=StatementPipelineConfig(),
        )

    events = [
        event
        for event in diagnostic_events
        if event.correlation.document_id == document_id
        and event.event_name
        in {
            "document_pipeline.statement_extraction.tex_extract.failed",
            "document_pipeline.statement_extraction.tex_aux.skipped",
        }
    ]
    assert {(event.status, event.error_type) for event in events} == {
        ("failed", "RuntimeError"),
        ("skipped", None),
    }


async def test_optional_tex_parser_failure_preserves_llm_only_storage(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    markdown = "The valid LLM-only statement remains indexable."
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown=markdown,
        ocr_blocks_json=canonical_ocr_payload(markdown, index=1),
    )

    async def fail_optional_load(*args, **kwargs):
        raise OptionalTexSourceFailure(
            "invalid_source",
            source_status="invalid",
            diagnostic_codes=("archive_invalid",),
        )

    async def fake_pipeline(**kwargs):
        assert kwargs["tex_result"] is None
        reconciliation = _reconciliation_summary(projection=False)
        return build_statement_pipeline_result(
            {
                "chunking": {"chunk_count": 1},
                "extraction": {"processed": 1},
                "enrichment": {"statements_total": 1},
                "resolved_statements": {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": None,
                            "system_number": "1",
                            "statement": markdown,
                            "markdown_start_offset": 0,
                            "markdown_end_offset": len(markdown),
                        }
                    ],
                    "summary": {},
                },
            },
            reconciliation_summary=reconciliation,
        )

    monkeypatch.setattr(
        "app.ingestion.statements.load_document_tex_result", fail_optional_load
    )
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async", fake_pipeline
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        expected_generation_id = document.pipeline_generation_id
        document.status = DocumentStatus.statements_pending
        session.add(
            DocumentAlignmentPage(
                document_id=document_id,
                page_index=0,
                alignment_version=ALIGNMENT_VERSION,
                pipeline_generation_id=expected_generation_id,
                ocr_revision=artifact.ocr_revision,
                alignment_build_id=uuid4(),
                alignment_json={
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": len(markdown),
                            "global_pdf_line_index": None,
                            "page_index": 0,
                            "inferred_bbox": [1.0, 2.0, 90.0, 20.0],
                        }
                    ]
                },
            )
        )
        await session.commit()

    statement_count = await StatementExtractionService(
        session_factory,
        settings=Settings(
            _env_file=None,
        ),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=expected_generation_id,
        config=StatementPipelineConfig(),
    )

    assert statement_count == 1
    async with session_factory() as session:
        stored = list(
            await session.scalars(
                select(DocumentStatement).where(
                    DocumentStatement.document_id == document_id
                )
            )
        )
    assert len(stored) == 1
    [statement] = stored
    assert statement.statement_text == markdown
    assert statement.statement_type == "Theorem"
    assert statement.system_number == "1"
    assert statement.markdown_start_offset == 0
    assert statement.markdown_end_offset == len(markdown)
    events = [
        event
        for event in diagnostic_events
        if event.correlation.document_id == document_id
        and event.event_name
        in {
            "document_pipeline.statement_extraction.tex_extract.degraded",
            "document_pipeline.statement_extraction.tex_aux.skipped",
            "document_pipeline.statement_extraction.tex_reconcile.skipped",
            "document_pipeline.statement_extraction.tex_reference_projection.skipped",
        }
    ]
    assert {
        (event.event_name.rsplit(".", 2)[-2], event.status) for event in events
    } == {
        ("tex_extract", "degraded"),
        ("tex_aux", "skipped"),
        ("tex_reconcile", "skipped"),
        ("tex_reference_projection", "skipped"),
    }
    [degradation] = [event for event in events if event.status == "degraded"]
    assert degradation.error_type is None


async def test_optional_tex_failure_off_mode_log_omits_source_payload(
    session_factory,
    app_factory,
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _stub_statement_storage(monkeypatch)
    markdown = "LLM-only extraction remains available."
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown=markdown,
        ocr_blocks_json=canonical_ocr_payload(markdown, index=1),
    )

    async def fail_optional_load(*args, **kwargs):
        failure = OptionalTexSourceFailure(
            "invalid_source",
            source_status="invalid",
            diagnostic_codes=("archive_invalid",),
        )
        failure.add_note("provider-source-secret")
        raise failure

    async def fake_pipeline(**kwargs):
        assert kwargs["tex_result"] is None
        return build_statement_pipeline_result(
            {
                "chunking": {"chunk_count": 1},
                "extraction": {"processed": 1},
                "enrichment": {"statements_total": 0},
                "resolved_statements": {"statements": [], "summary": {}},
            }
        )

    monkeypatch.setattr(
        "app.ingestion.statements.load_document_tex_result", fail_optional_load
    )
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async", fake_pipeline
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        expected_generation_id = document.pipeline_generation_id
        document.status = DocumentStatus.statements_pending
        await session.commit()

    caplog.set_level(logging.WARNING, logger="app.ingestion.statements")
    statement_count = await StatementExtractionService(
        session_factory,
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.OFF,
        ),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=expected_generation_id,
        config=StatementPipelineConfig(),
    )

    assert statement_count == 0
    assert "provider-source-secret" not in caplog.text
    [warning] = [
        record
        for record in caplog.records
        if record.message
        == "Optional TeX extraction failed; continuing with OCR statements."
    ]
    assert warning.exc_info is None
