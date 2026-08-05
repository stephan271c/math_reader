from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest
from sqlalchemy import select

import app.ingestion.tex_source as tex_source_module
import doc_processing.tex_source.extraction as tex_extraction_module
from app.core.config import Settings
from app.documents.models import Document
from app.documents.enums import DocumentStatus
from app.ingestion.statements import StatementExtractionService
from app.ingestion.tex_observability import (
    tex_aux_diagnostic_fields,
    tex_extraction_diagnostic_fields,
)
from app.ingestion.tex_source import (
    OptionalTexSourceFailure,
    PersistedTexSourceInvariantError,
    load_document_tex_result,
)
from app.observability.models import ObservabilityEvent
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.tex_source import (
    HISTORICAL_AUX_COMPILATION_PROFILE,
    TRUSTED_ARXIV_LOCAL_PROFILE,
    AuxCompilationResult,
    TexExtractionResult,
    TexSourceDiagnostic,
    extract_tex_directory,
)
from tests.app.ingestion.tex_source.scenarios import (
    _reconciliation_summary,
    _seed_arxiv_source,
    _tex_result,
)
from tests.app.statement_pipeline_fakes import build_statement_pipeline_result
from tests.ocr_fixtures import canonical_ocr_payload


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
        "app.ingestion.tex_source.compile_aux",
        forbidden_compiler,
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

    def stub_compile_aux(source_root, **kwargs):
        assert any(
            path.read_bytes() == source_payload for path in source_root.rglob("*.tex")
        )
        assert set(kwargs) == {
            "timeout_seconds",
            "cancellation_event",
        }
        assert kwargs["timeout_seconds"] == 12.5
        assert isinstance(kwargs["cancellation_event"], Event)
        return _tex_result().aux

    monkeypatch.setattr(
        "app.ingestion.tex_source.compile_aux",
        stub_compile_aux,
    )
    result = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_timeout_seconds=12.5,
    )

    assert result.aux.metadata["runner_profile"] == TRUSTED_ARXIV_LOCAL_PROFILE


async def test_internal_tex_contract_value_error_remains_fatal(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id)

    def fail_contract_validation(*args, **kwargs):
        raise ValueError("statement text does not match its raw source span")

    monkeypatch.setattr(
        "app.ingestion.tex_source.prepare_tex_source", fail_contract_validation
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
        "app.ingestion.tex_source.prepare_tex_source",
        lambda *args, **kwargs: object(),
    )
    monkeypatch.setattr(
        "app.ingestion.tex_source.finalize_tex_directory",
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
        aux=AuxCompilationResult(),
        diagnostics=(
            TexSourceDiagnostic(
                code="archive_invalid",
                message="raw source detail that must not cross the boundary",
                severity="error",
            ),
        ),
    )
    monkeypatch.setattr(
        "app.ingestion.tex_source.prepare_tex_source",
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

    monkeypatch.setattr("app.ingestion.tex_source.prepare_tex_source", fail_source_io)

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


@pytest.mark.parametrize(
    "diagnostic_code",
    [
        "archive_security_rejected",
        "archive_resource_rejected",
        "compressed_size_limit",
        "destination_not_empty",
    ],
)
def test_security_resource_and_invariant_archive_rejections_remain_fatal(
    diagnostic_code: str,
) -> None:
    invalid = replace(
        _tex_result(),
        status="invalid",
        selected_root=None,
        reachable_files=(),
        source_tree_hash=None,
        aux=AuxCompilationResult(),
        diagnostics=(
            TexSourceDiagnostic(
                code=diagnostic_code,
                message="private rejected archive detail",
                severity="error",
            ),
        ),
    )

    with pytest.raises(PersistedTexSourceInvariantError, match="strict boundary"):
        tex_source_module._usable_tex_result(invalid)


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
        "app.ingestion.tex_source.compile_aux",
        forbidden_compiler,
    )
    result = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_compilation_enabled=False,
    )

    assert result.status == "available"
    assert result.aux.status == "unavailable"
    assert [statement.raw_tex for statement in result.statements] == ["True."]


def test_public_aux_observability_exposes_only_safe_runner_tokens() -> None:
    result = _tex_result()
    metadata = dict(result.aux.metadata)
    metadata.update({"engine": "pdflatex", "host_path": "/private/source/main.tex"})
    result = replace(result, aux=replace(result.aux, metadata=metadata))

    assert tex_aux_diagnostic_fields(result) == {
        "aux_status": "available",
        "aux_available": True,
        "aux_attempt_count": 1,
        "aux_successful_engine": "pdflatex",
        "aux_had_errors": False,
        "aux_label_mapping_count": 1,
        "aux_bibliography_mapping_count": 0,
        "aux_statement_number_authoritative_count": 0,
        "aux_statement_number_non_primary_count": 0,
        "aux_statement_number_duplicate_count": 0,
        "aux_statement_number_retained_count": 0,
        "aux_statement_number_degraded_count": 0,
        "aux_statement_number_missing_mapping_count": 0,
        "aux_statement_number_noncanonical_count": 0,
        "aux_runner_profile": TRUSTED_ARXIV_LOCAL_PROFILE,
        "aux_runner_policy_version": "trusted-arxiv-local-v4",
        "aux_compilation_profile": HISTORICAL_AUX_COMPILATION_PROFILE,
    }
    metadata["runner_profile"] = "/private/runner"
    metadata["runner_policy_version"] = "/private/policy"
    assert tex_aux_diagnostic_fields(result)["aux_runner_profile"] == (
        TRUSTED_ARXIV_LOCAL_PROFILE
    )

    unsafe_result = replace(result, aux=replace(result.aux, metadata=metadata))
    assert tex_aux_diagnostic_fields(unsafe_result) == {
        "aux_status": "available",
        "aux_available": True,
        "aux_attempt_count": 1,
        "aux_successful_engine": "pdflatex",
        "aux_had_errors": False,
        "aux_label_mapping_count": 1,
        "aux_bibliography_mapping_count": 0,
        "aux_statement_number_authoritative_count": 0,
        "aux_statement_number_non_primary_count": 0,
        "aux_statement_number_duplicate_count": 0,
        "aux_statement_number_retained_count": 0,
        "aux_statement_number_degraded_count": 0,
        "aux_statement_number_missing_mapping_count": 0,
        "aux_statement_number_noncanonical_count": 0,
        "aux_compilation_profile": HISTORICAL_AUX_COMPILATION_PROFILE,
    }


def test_custom_environment_observability_does_not_require_a_title(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\declaretheorem{gadget}\begin{gadget}Body.\end{gadget}",
        encoding="utf-8",
    )

    fields = tex_extraction_diagnostic_fields(extract_tex_directory(tmp_path))

    assert fields["tex_custom_environment_count"] == 1
    assert fields["tex_neutral_type_decision_count"] == 1


def test_unsupported_syntax_observability_uses_exact_total_not_examples() -> None:
    result = replace(
        _tex_result(),
        unsupported_statement_declaration_count=250,
        diagnostics=tuple(
            TexSourceDiagnostic(
                code="unsupported_statement_declaration_syntax",
                message="bounded example",
            )
            for _ in range(100)
        ),
    )

    fields = tex_extraction_diagnostic_fields(result)

    assert fields["tex_unsupported_syntax_count"] == 250


async def test_cancelled_tex_load_retains_preparation_and_retries_aux(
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

    def cancelling_aux(
        source_root: Path,
        *,
        cancellation_event: Event | None,
        **kwargs,
    ):
        nonlocal aux_calls, first_source_root
        aux_calls += 1
        assert cancellation_event is not None
        if aux_calls == 1:
            first_source_root = source_root
            started.set()
            assert cancellation_event.wait(timeout=2)
            cancellation_observed.set()
            assert release_aux.wait(timeout=2)
            return AuxCompilationResult(
                status="cancelled",
                attempt_count=1,
                had_errors=True,
            )
        return AuxCompilationResult(
            status="failed",
            attempt_count=1,
            had_errors=True,
        )

    monkeypatch.setattr(tex_extraction_module, "_analyze_source_tree", counted_analyze)
    monkeypatch.setattr(tex_source_module, "compile_aux", cancelling_aux)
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
    assert retried.aux.status == "failed"
    assert [statement.raw_tex for statement in retried.statements] == [
        "Stable theorem."
    ]
    assert analysis_calls == 1
    assert aux_calls == 2


async def test_cancelled_tex_load_without_preparation_does_not_create_cache(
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
        prepared,
        prepared_capture,
        **kwargs,
    ) -> TexExtractionResult:
        nonlocal calls
        calls += 1
        assert cancellation_event is not None
        assert prepared is None
        assert prepared_capture == []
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
                diagnostic_event_persistence_enabled=True,
            ),
        ).run_statement_extraction(
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            config=StatementPipelineConfig(),
        )

    async with session_factory() as session:
        events = list(
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.correlation_json["document_id"].as_string()
                    == str(document_id),
                    ObservabilityEvent.event_type.in_(
                        [
                            "document_pipeline.statement_extraction.tex_extract.failed",
                            "document_pipeline.statement_extraction.tex_aux.skipped",
                        ]
                    ),
                )
            )
        )
    assert {(event.status, event.error_type) for event in events} == {
        ("failed", "RuntimeError"),
        ("skipped", None),
    }
    assert all(event.error_message is None for event in events)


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
        assert document is not None
        expected_generation_id = document.pipeline_generation_id
        document.status = DocumentStatus.statements_pending
        await session.commit()

    statement_count = await StatementExtractionService(
        session_factory,
        settings=Settings(
            _env_file=None,
            diagnostic_event_persistence_enabled=True,
        ),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=expected_generation_id,
        config=StatementPipelineConfig(),
    )

    assert statement_count == 1
    async with session_factory() as session:
        events = list(
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.correlation_json["document_id"].as_string()
                    == str(document_id),
                    ObservabilityEvent.event_type.in_(
                        [
                            "document_pipeline.statement_extraction.tex_extract.degraded",
                            "document_pipeline.statement_extraction.tex_aux.skipped",
                            "document_pipeline.statement_extraction.tex_reconcile.skipped",
                            "document_pipeline.statement_extraction.tex_reference_projection.skipped",
                        ]
                    ),
                )
            )
        )
    assert {
        (event.event_type.rsplit(".", 2)[-2], event.status) for event in events
    } == {
        ("tex_extract", "degraded"),
        ("tex_aux", "skipped"),
        ("tex_reconcile", "skipped"),
        ("tex_reference_projection", "skipped"),
    }
    [degradation] = [event for event in events if event.status == "degraded"]
    assert degradation.error_type is None
    assert degradation.error_message is None
    assert degradation.payload_json == {
        "stage": "tex_extract",
        "tex_degraded_to_ocr_llm_only_count": 1,
        "tex_optional_failure_reason": "invalid_source",
        "tex_source_status": "invalid",
        "tex_source_diagnostic_codes": ["archive_invalid"],
    }
