from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from threading import Event

import pytest
from sqlalchemy import select

import app.ingestion.tex_source as tex_source_module
from app.arxiv.models import ArxivDocumentSource
from app.core.config import PipelineDiagnosticDetail, Settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.ingestion.statement_observability import StatementPipelineTelemetryAdapter
from app.ingestion.statements import StatementExtractionService
from app.ingestion.tex_source import load_document_tex_result
from app.observability.models import ObservabilityEvent
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from doc_processing.arxiv import ArxivSourceFetch, ArxivSourceMagicType
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.extraction.statement_pipeline import StatementPipelineResult
from doc_processing.reconciliation import ReconciliationPolicy, reconcile_statements
from doc_processing.tex_source import (
    TexCompilationArtifacts,
    TexExtractionResult,
    extract_tex_directory,
)
from tests.app.ingestion.tex_source.scenarios import (
    _reconciliation_summary,
    _seed_arxiv_source,
    _tex_result,
)
from tests.app.statement_pipeline_fakes import (
    build_statement_pipeline_result,
    deterministic_extraction_config,
    install_statement_litellm_transport,
)
from tests.ocr_fixtures import canonical_ocr_payload


async def _generation(session_factory, document_id):
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.statements_pending
        await session.commit()
        return document.pipeline_generation_id


@pytest.mark.parametrize(
    "pipeline_diagnostic_detail",
    [
        PipelineDiagnosticDetail.OFF,
        PipelineDiagnosticDetail.STANDARD,
        PipelineDiagnosticDetail.VERBOSE,
    ],
)
async def test_statement_service_routes_diagnostic_detail_to_pipeline(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
    pipeline_diagnostic_detail: PipelineDiagnosticDetail,
) -> None:
    markdown = "Statement text."
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown=markdown,
        ocr_blocks_json=canonical_ocr_payload(markdown, index=1),
    )
    received: list[dict[str, object]] = []

    async def fake_pipeline(**kwargs):
        received.append(kwargs)
        payload = {
            "chunking": {"chunk_count": 1},
            "extraction": {"processed": 1},
            "enrichment": {"statements_total": 1},
            "resolved_statements": {
                "statements": [
                    {
                        "index": 0,
                        "type": "Theorem",
                        "author_label": "1",
                        "system_number": "1",
                        "statement": markdown,
                    }
                ],
                "summary": {"statements_total": 1},
            },
        }
        return StatementPipelineResult.from_pipeline_data(
            chunking=payload["chunking"],
            extraction=payload["extraction"],
            enrichment=payload["enrichment"],
            resolved_statements=payload["resolved_statements"],
            reconciliation_summary=(
                None
                if pipeline_diagnostic_detail is PipelineDiagnosticDetail.OFF
                else _reconciliation_summary()
            ),
        )

    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_pipeline,
    )

    await StatementExtractionService(
        session_factory,
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=pipeline_diagnostic_detail,
        ),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=await _generation(session_factory, document_id),
        config=StatementPipelineConfig(),
    )

    assert len(received) == 1
    kwargs = received[0]
    if pipeline_diagnostic_detail is PipelineDiagnosticDetail.OFF:
        assert kwargs["observer"] is None
    else:
        observer = kwargs["observer"]
        assert isinstance(observer, StatementPipelineTelemetryAdapter)
    verbose = pipeline_diagnostic_detail is PipelineDiagnosticDetail.VERBOSE
    assert kwargs["collect_matcher_diagnostics"] is verbose
    assert kwargs["include_diagnostic_details"] is verbose
    assert kwargs["build_diagnostic_summary"] is (
        pipeline_diagnostic_detail is not PipelineDiagnosticDetail.OFF
    )


@pytest.mark.parametrize(
    ("source", "pdf_only"),
    [
        (
            ArxivSourceFetch.downloaded(
                b"archive-bytes",
                magic_type=ArxivSourceMagicType.tex,
            ),
            False,
        ),
        (ArxivSourceFetch.unavailable("source_http_404"), True),
        (ArxivSourceFetch.transient("source_http_503"), True),
    ],
    ids=("downloaded", "unavailable", "transient_failure"),
)
async def test_persisted_source_outcomes_round_trip_through_repository(
    session_factory,
    app_factory,
    source: ArxivSourceFetch,
    pdf_only: bool,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, source=source)

    async with session_factory() as session:
        persisted = await session.get(ArxivDocumentSource, document_id)

    assert persisted is not None
    assert persisted.source_fetch_status == source.status.value
    assert persisted.source_fetch_diagnostic == source.diagnostic
    if pdf_only:
        assert persisted.source_archive is None
        assert persisted.source_magic_type is None
        assert (
            await load_document_tex_result(session_factory, document_id=document_id)
            is None
        )
    else:
        assert persisted.source_archive == source.payload
        assert persisted.source_size == source.size_bytes
        assert persisted.source_sha256 == source.sha256
        assert source.magic_type is not None
        assert persisted.source_magic_type is source.magic_type


async def test_noncanonical_downloaded_source_urls_are_mechanically_hydrated(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id)
    async with session_factory() as session:
        source = await session.get(ArxivDocumentSource, document_id)
        assert source is not None
        source.source_url = "https://arxiv.org/e-print/2012.40012v2"
        await session.commit()

    expected = _tex_result()

    monkeypatch.setattr(
        "app.ingestion.tex_source._extract_source_archive",
        lambda *args, **kwargs: expected,
    )

    assert (
        await load_document_tex_result(session_factory, document_id=document_id)
        == expected
    )


async def test_supported_persisted_source_hydration_uses_archive_without_rehashing(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=b"archive-bytes")
    expected = _tex_result()
    received: list[bytes] = []
    aux_modes: list[bool] = []
    aux_timeouts: list[float] = []

    def fake_extract(
        payload: bytes,
        *,
        aux_compilation_enabled: bool,
        aux_timeout_seconds: float,
        cancellation_event: Event | None,
        **kwargs,
    ) -> TexExtractionResult:
        received.append(payload)
        aux_modes.append(aux_compilation_enabled)
        aux_timeouts.append(aux_timeout_seconds)
        return expected

    monkeypatch.setattr(
        "app.ingestion.tex_source._extract_source_archive",
        fake_extract,
    )

    def forbidden_hash(*args, **kwargs):
        raise AssertionError("persisted source hydration rehashed canonical bytes")

    hash_functions = (
        hashlib.new,
        hashlib.sha256,
    )
    for name, value in vars(tex_source_module).items():
        if any(value is hash_function for hash_function in hash_functions):
            monkeypatch.setattr(tex_source_module, name, forbidden_hash)
    monkeypatch.setattr(hashlib, "new", forbidden_hash)
    monkeypatch.setattr(hashlib, "sha256", forbidden_hash)

    assert (
        await load_document_tex_result(session_factory, document_id=document_id)
        == expected
    )
    assert (
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_timeout_seconds=8.0,
        )
        == expected
    )
    assert (
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_timeout_seconds=8.0,
        )
        == expected
    )
    assert (
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_compilation_enabled=False,
            aux_timeout_seconds=8.0,
        )
        == expected
    )
    assert (
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_compilation_enabled=False,
            aux_timeout_seconds=99.0,
        )
        == expected
    )
    assert received == [b"archive-bytes"] * 5
    assert aux_modes == [True, True, True, False, False]
    assert aux_timeouts == [45.0, 8.0, 8.0, 8.0, 99.0]


@pytest.mark.parametrize("tex_status", ["available", "partial"])
async def test_statement_service_keeps_tex_intermediates_transient(
    session_factory,
    app_factory,
    monkeypatch,
    tex_status: str,
) -> None:
    markdown = "Statement text."
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown=markdown,
        ocr_blocks_json=canonical_ocr_payload(markdown, index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=b"raw-tex-secret")
    tex_result = replace(_tex_result(), status=tex_status)
    reconciliation = _reconciliation_summary()
    pipeline_results: list[StatementPipelineResult] = []

    async def fake_load(*args, **kwargs):
        assert kwargs["aux_compilation_enabled"] is False
        assert kwargs["aux_timeout_seconds"] == 45.0
        return tex_result

    async def fake_pipeline(**kwargs):
        assert kwargs["tex_result"] == tex_result
        assert isinstance(kwargs["reconciliation_policy"], ReconciliationPolicy)
        assert kwargs["collect_matcher_diagnostics"] is True
        result = build_statement_pipeline_result(
            {
                "chunking": {"chunk_count": 1},
                "extraction": {"processed": 1},
                "enrichment": {"statements_total": 1},
                "resolved_statements": {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "1",
                            "system_number": "1",
                            "statement": markdown,
                        }
                    ],
                    "summary": {"statements_total": 1},
                },
            },
            reconciliation_summary=reconciliation,
        )
        pipeline_results.append(result)
        return result

    monkeypatch.setattr("app.ingestion.statements.load_document_tex_result", fake_load)
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_pipeline,
    )

    statement_count = await StatementExtractionService(
        session_factory,
        settings=Settings(
            _env_file=None,
            tex_aux_compilation_enabled=False,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.VERBOSE,
            diagnostic_event_persistence_enabled=True,
        ),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=await _generation(session_factory, document_id),
        config=StatementPipelineConfig(),
    )

    async with session_factory() as session:
        stored = await session.get(ArxivDocumentSource, document_id)
        assert stored is not None
        assert statement_count == 1

        events = list(
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.correlation_json["document_id"].as_string()
                    == str(document_id),
                    ObservabilityEvent.event_type.in_(
                        [
                            "document_pipeline.statement_extraction.tex_extract.completed",
                            "document_pipeline.statement_extraction.tex_aux.available",
                            "document_pipeline.statement_extraction.tex_reconcile.completed",
                            "document_pipeline.statement_extraction.tex_reference_projection.completed",
                        ]
                    ),
                )
            )
        )
        assert {(event.event_type, event.status) for event in events} == {
            (
                "document_pipeline.statement_extraction.tex_extract.completed",
                "completed",
            ),
            (
                "document_pipeline.statement_extraction.tex_aux.available",
                "available",
            ),
            (
                "document_pipeline.statement_extraction.tex_reconcile.completed",
                "completed",
            ),
            (
                "document_pipeline.statement_extraction.tex_reference_projection.completed",
                "completed",
            ),
        }
        persisted_payloads = " ".join(str(event.payload_json) for event in events)
        assert "raw-tex-secret" not in persisted_payloads
        assert "compiler_trace" in persisted_payloads
        assert all(
            set(event.payload_json).isdisjoint(
                {
                    "aux_attempt_count",
                    "aux_successful_engine",
                    "aux_runner_profile",
                    "aux_compilation_profile",
                }
            )
            for event in events
        )
        events_by_type = {event.event_type: event for event in events}
        assert events_by_type[
            "document_pipeline.statement_extraction.tex_reconcile.completed"
        ].payload_json == {
            "stage": "tex_reconcile",
            **reconciliation.reconciliation_diagnostic_fields(),
        }
        assert events_by_type[
            "document_pipeline.statement_extraction.tex_reference_projection.completed"
        ].payload_json == {
            "stage": "tex_reference_projection",
            **reconciliation.reference_projection_diagnostic_fields(),
        }

    assert len(pipeline_results) == 1
    pipeline_result = pipeline_results[0]
    assert pipeline_result.reconciliation_summary == reconciliation
    assert (
        pipeline_result.to_payload()["resolved_statements"]["summary"]["reconciliation"]
        == reconciliation.to_payload()
    )


async def test_app_ingestion_keeps_aux_rendered_exact_match_in_final_payload(
    session_factory,
    app_factory,
    monkeypatch,
    tmp_path: Path,
) -> None:
    rendered = "Result 4.2."
    proof = "Proof. The result is immediate."
    markdown = f"{rendered}\n\n{proof}"
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown=markdown,
        ocr_blocks_json=canonical_ocr_payload(markdown, index=1),
    )
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{lemma}\label{[lemma]}The auxiliary lemma.\end{lemma}
\begin{theorem}\label{owner}Result~\ref{[lemma]}.\end{theorem}
\end{document}
""",
        encoding="utf-8",
    )

    def compile_aux(_source_root: Path) -> TexCompilationArtifacts:
        mappings = {"[lemma]": "4.2", "owner": "4.3"}
        return TexCompilationArtifacts(
            label_to_display_number=mappings,
            traced_root="paper.tex",
            traced_inputs=("paper.tex",),
        )

    fallback = extract_tex_directory(tmp_path)
    fallback_reconciliation = reconcile_statements(
        [
            FlattenedStatement.from_payload(
                {
                    "type": "Theorem",
                    "author_label": "4.3",
                    "system_number": "1",
                    "inferred": False,
                    "statement": rendered,
                    "proof": proof,
                    "references": [],
                    "equations": [],
                    "index": 0,
                    "part_file": "chunk_001.md",
                    "part_statement_index": 0,
                }
            )
        ],
        markdown_text=markdown,
        tex_result=fallback,
        llm_spans={0: (0, len(rendered))},
    )
    theorem_index = next(
        index
        for index, row in enumerate(fallback.statements)
        if row.canonical_type == "theorem"
    )
    fallback_theorem = fallback_reconciliation.render_admission_decisions[theorem_index]
    assert fallback_theorem.status == "ignored"
    assert fallback_theorem.reason == "projection_not_exact"

    tex_result = extract_tex_directory(tmp_path, aux_compiler=compile_aux)
    raw_statements = tuple(statement.raw_tex for statement in tex_result.statements)

    async def fake_load(*args, **kwargs):
        return tex_result

    monkeypatch.setattr("app.ingestion.statements.load_document_tex_result", fake_load)
    extracted_statements = [
        {
            "type": "Theorem",
            "author_label": "4.3",
            "system_number": "1",
            "inferred": False,
            "statement": rendered,
            "proof": proof,
            "references": [],
            "equations": [],
        }
    ]
    transport_calls = install_statement_litellm_transport(
        monkeypatch,
        statements=extracted_statements,
    )

    statement_count = await StatementExtractionService(
        session_factory,
        settings=Settings(
            _env_file=None,
            diagnostic_event_persistence_enabled=True,
        ),
    ).run_statement_extraction(
        document_id=document_id,
        expected_generation_id=await _generation(session_factory, document_id),
        config=StatementPipelineConfig(extraction=deterministic_extraction_config()),
    )

    # The referenced lemma is independently admitted as a standalone TeX
    # identity; the AUX-rendered theorem is the single linked identity.
    assert statement_count == 2
    assert len(transport_calls) == 1
    assert (
        tuple(statement.raw_tex for statement in tex_result.statements)
        == raw_statements
    )
    async with session_factory() as session:
        persisted_statements = list(
            await session.scalars(
                select(DocumentStatement)
                .where(DocumentStatement.document_id == document_id)
                .order_by(DocumentStatement.statement_index)
            )
        )
        persisted_labels = list(
            await session.scalars(
                select(DocumentStatementLabel).where(
                    DocumentStatementLabel.document_id == document_id
                )
            )
        )
        diagnostic_events = list(
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.correlation_json["document_id"].as_string()
                    == str(document_id)
                )
            )
        )
        reconciliation_event = await session.scalar(
            select(ObservabilityEvent).where(
                ObservabilityEvent.correlation_json["document_id"].as_string()
                == str(document_id),
                ObservabilityEvent.event_type
                == "document_pipeline.statement_extraction.tex_reconcile.completed",
            )
        )
    persisted_projection = [
        {
            column: getattr(statement, column)
            for column in (
                "statement_index",
                "statement_type",
                "author_label",
                "system_number",
                "statement_text",
                "statement_text_origin",
                "proof_text",
                "references",
                "used_by",
                "markdown_start_offset",
                "markdown_end_offset",
                "markdown_start_line",
                "markdown_end_line",
            )
        }
        for statement in persisted_statements
    ]
    assert persisted_projection == [
        {
            "statement_index": 0,
            "statement_type": "Lemma",
            "author_label": "4.2",
            "system_number": "1",
            "statement_text": "The auxiliary lemma.",
            "statement_text_origin": "tex",
            "proof_text": None,
            "references": [],
            "used_by": [1],
            "markdown_start_offset": None,
            "markdown_end_offset": None,
            "markdown_start_line": None,
            "markdown_end_line": None,
        },
        {
            "statement_index": 1,
            "statement_type": "Theorem",
            "author_label": "4.3",
            "system_number": "2",
            "statement_text": rendered,
            "statement_text_origin": "tex",
            "proof_text": proof,
            "references": [0],
            "used_by": [],
            "markdown_start_offset": None,
            "markdown_end_offset": None,
            "markdown_start_line": None,
            "markdown_end_line": None,
        },
    ]
    assert reconciliation_event is not None
    assert reconciliation_event.payload_json["statement_pair_count"] == 1
    public_persistence = repr(
        (
            [
                {
                    column.name: getattr(statement, column.name)
                    for column in DocumentStatement.__table__.columns
                }
                for statement in persisted_statements
            ],
            [
                (
                    label.label_kind,
                    label.normalized_type,
                    label.normalized_label,
                )
                for label in persisted_labels
            ],
            [event.payload_json for event in diagnostic_events],
        )
    )
    assert "[lemma]" not in public_persistence
    assert "paper.tex" not in public_persistence


@pytest.mark.parametrize("tex_status", ["available", "partial"])
async def test_missing_projection_summary_records_no_completed_resolution_event(
    session_factory,
    app_factory,
    monkeypatch,
    tex_status: str,
) -> None:
    markdown = "Statement text."
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown=markdown,
        ocr_blocks_json=canonical_ocr_payload(markdown, index=1),
    )
    tex_result = replace(_tex_result(), status=tex_status)
    summary = _reconciliation_summary(projection=False)

    async def fake_load(*args, **kwargs):
        return tex_result

    async def fake_pipeline(**kwargs):
        return build_statement_pipeline_result(
            {
                "chunking": {"chunk_count": 1},
                "extraction": {"processed": 1},
                "enrichment": {"statements_total": 0},
                "resolved_statements": {
                    "statements": [],
                    "summary": {},
                },
            },
            reconciliation_summary=summary,
        )

    monkeypatch.setattr("app.ingestion.statements.load_document_tex_result", fake_load)
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async", fake_pipeline
    )

    with pytest.raises(ValueError, match="no reference projection totals"):
        await StatementExtractionService(
            session_factory,
            settings=Settings(_env_file=None),
        ).run_statement_extraction(
            document_id=document_id,
            expected_generation_id=await _generation(session_factory, document_id),
            config=StatementPipelineConfig(),
        )

    async with session_factory() as session:
        completed = list(
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.correlation_json["document_id"].as_string()
                    == str(document_id),
                    ObservabilityEvent.event_type.in_(
                        [
                            "document_pipeline.statement_extraction.tex_reconcile.completed",
                            "document_pipeline.statement_extraction.tex_reference_projection.completed",
                            "document_pipeline.statement_extraction.tex_reconcile.failed",
                            "document_pipeline.statement_extraction.tex_reference_projection.failed",
                        ]
                    ),
                )
            )
        )
    assert completed == []
