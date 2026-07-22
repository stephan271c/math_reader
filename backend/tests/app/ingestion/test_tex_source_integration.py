from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json

import pytest
from sqlalchemy import select

from app.arxiv.models import ArxivDocumentSource
from app.core.config import Settings
from app.ingestion.statements import StatementExtractionService
from app.ingestion.tex_source import OptionalTexSourceFailure, load_document_tex_result
from app.ingestion.tex_observability import tex_aux_payload
from app.observability.models import ObservabilityEvent
from core.digests import canonical_json_sha256
from doc_processing.tex_source import TRUSTED_ARXIV_LOCAL_PROFILE
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.tex_source import AuxCompilationResult, TexExtractionResult
from tests.ocr_fixtures import canonical_ocr_payload


def _tex_result(
    *, compiler_identity: str = "texlive-test-runtime-2026.1"
) -> TexExtractionResult:
    return TexExtractionResult(
        schema_version=1,
        status="available",
        selected_root="paper.tex",
        reachable_files=("paper.tex",),
        alternative_roots=(),
        source_tree_hash="source-tree-hash",
        statements=(),
        proof_candidates=(),
        reference_mentions=(),
        reference_targets=(),
        aux=AuxCompilationResult(
            status="available",
            metadata={
                "compiler_identity": compiler_identity,
                "runner_profile": TRUSTED_ARXIV_LOCAL_PROFILE,
                "runner_policy_version": "trusted-arxiv-local-v1",
                "aux_parser_version": "aux-parser-v1",
                "cache_key": "a" * 64,
            },
        ),
    )


async def _seed_arxiv_source(session_factory, document_id, *, payload=b"source"):
    async with session_factory() as session:
        session.add(
            ArxivDocumentSource(
                document_id=document_id,
                base_id="2012.40012",
                requested_version=None,
                resolved_arxiv_id="2012.40012v1",
                resolved_version=1,
                abstract_url="https://arxiv.org/abs/2012.40012v1",
                pdf_url="https://arxiv.org/pdf/2012.40012v1.pdf",
                source_url="https://arxiv.org/e-print/2012.40012v1",
                metadata_title="Fixture",
                license_uri=None,
                source_fetch_status="downloaded",
                source_fetch_diagnostic="downloaded",
                source_archive=payload,
                source_size=len(payload),
                source_magic_type="tex",
                source_sha256=hashlib.sha256(payload).hexdigest(),
            )
        )
        await session.commit()


async def test_ordinary_pdf_document_never_constructs_aux_runner(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )

    def forbidden_compiler(**kwargs):
        raise AssertionError("ordinary PDF reached the AUX runner")

    monkeypatch.setattr(
        "app.ingestion.tex_source.build_aux_compiler",
        forbidden_compiler,
    )

    assert (
        await load_document_tex_result(session_factory, document_id=document_id) is None
    )


async def test_noncanonical_downloaded_source_never_constructs_aux_runner(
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

    def forbidden_compiler(**kwargs):
        raise AssertionError("noncanonical provenance reached the AUX runner")

    monkeypatch.setattr(
        "app.ingestion.tex_source.build_aux_compiler",
        forbidden_compiler,
    )

    with pytest.raises(
        RuntimeError,
        match="not canonical and exact-versioned",
    ):
        await load_document_tex_result(session_factory, document_id=document_id)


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
    compiler_constructions = 0

    class StubTrustedCompiler:
        pass

    def build_stub_compiler(**kwargs):
        nonlocal compiler_constructions
        assert kwargs["compiler_identity"] == "fixture-texlive-identity"
        compiler_constructions += 1
        return StubTrustedCompiler()

    expected = _tex_result(compiler_identity="fixture-texlive-identity")

    def fake_extract(
        archive_path,
        workspace,
        *,
        aux_compiler,
        source_artifact_hash,
    ):
        assert archive_path.read_bytes() == source_payload
        assert source_artifact_hash == hashlib.sha256(source_payload).hexdigest()
        assert isinstance(aux_compiler, StubTrustedCompiler)
        return expected

    monkeypatch.setattr(
        "app.ingestion.tex_source.build_aux_compiler",
        build_stub_compiler,
    )
    monkeypatch.setattr(
        "app.ingestion.tex_source.extract_tex_source",
        fake_extract,
    )

    result = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_compiler_identity="fixture-texlive-identity",
    )

    assert result is expected
    assert compiler_constructions == 1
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
        "app.ingestion.tex_source.extract_tex_source", fail_contract_validation
    )

    with pytest.raises(ValueError, match="raw source span"):
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_compilation_enabled=False,
        )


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

    def forbidden_compiler(**kwargs):
        raise AssertionError("disabled AUX execution constructed the runner")

    monkeypatch.setattr(
        "app.ingestion.tex_source.build_aux_compiler",
        forbidden_compiler,
    )
    expected = replace(_tex_result(), aux=AuxCompilationResult())

    def fake_extract(
        archive_path,
        workspace,
        *,
        aux_compiler,
        source_artifact_hash,
    ):
        assert archive_path.read_bytes() == source_payload
        assert source_artifact_hash == hashlib.sha256(source_payload).hexdigest()
        assert aux_compiler is None
        return expected

    monkeypatch.setattr(
        "app.ingestion.tex_source.extract_tex_source",
        fake_extract,
    )

    result = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_compilation_enabled=False,
    )

    assert result is expected
    assert result.status == "available"
    assert result.aux.status == "unavailable"


def test_public_aux_observability_exposes_only_safe_runner_tokens() -> None:
    result = _tex_result()
    metadata = result.aux.metadata
    assert isinstance(metadata, dict)
    metadata.update(
        {
            "engine": "pdflatex",
            "host_path": "/private/source/main.tex",
        }
    )

    assert tex_aux_payload(result) == {
        "aux_status": "available",
        "aux_label_mapping_count": 0,
        "aux_bibliography_mapping_count": 0,
        "aux_runner_profile": TRUSTED_ARXIV_LOCAL_PROFILE,
        "aux_runner_policy_version": "trusted-arxiv-local-v1",
    }
    metadata["runner_profile"] = "/private/runner"
    metadata["runner_policy_version"] = "/private/policy"
    assert tex_aux_payload(result) == {
        "aux_status": "available",
        "aux_label_mapping_count": 0,
        "aux_bibliography_mapping_count": 0,
    }


async def test_load_document_tex_result_uses_persisted_source_archive(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=b"archive-bytes")
    expected = _tex_result(compiler_identity="texlive-local-runtime-2026.1")
    received: list[bytes] = []
    aux_modes: list[bool] = []
    persisted_payloads: list[dict[str, object] | None] = []
    persisted_hashes: list[str | None] = []

    def fake_extract(
        payload: bytes,
        *,
        aux_compilation_enabled: bool,
        aux_compiler_identity: str,
        persisted_aux_payload: dict[str, object] | None,
        persisted_aux_sha256: str | None,
    ) -> TexExtractionResult:
        received.append(payload)
        aux_modes.append(aux_compilation_enabled)
        persisted_payloads.append(persisted_aux_payload)
        persisted_hashes.append(persisted_aux_sha256)
        assert aux_compiler_identity == "texlive-local-runtime-2026.1"
        return expected

    monkeypatch.setattr(
        "app.ingestion.tex_source._extract_source_archive",
        fake_extract,
    )

    assert (
        await load_document_tex_result(session_factory, document_id=document_id)
        is expected
    )
    assert (
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_compilation_enabled=False,
        )
        is expected
    )
    assert received == [b"archive-bytes", b"archive-bytes"]
    assert aux_modes == [True, False]
    expected_aux_payload = json.loads(json.dumps(asdict(expected.aux)))
    assert persisted_payloads == [None, expected_aux_payload]
    assert persisted_hashes == [None, canonical_json_sha256(expected_aux_payload)]


async def test_reconciliation_failure_keeps_immediately_committed_aux_cache(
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
    received_cache_payloads: list[dict[str, object] | None] = []

    def fake_extract(
        payload: bytes,
        *,
        aux_compilation_enabled: bool,
        aux_compiler_identity: str,
        persisted_aux_payload: dict[str, object] | None,
        persisted_aux_sha256: str | None,
    ) -> TexExtractionResult:
        assert payload == b"archive-bytes"
        assert aux_compilation_enabled
        assert aux_compiler_identity == "texlive-test-runtime-2026.1"
        received_cache_payloads.append(persisted_aux_payload)
        if persisted_aux_payload is None:
            assert persisted_aux_sha256 is None
        else:
            assert persisted_aux_sha256 == canonical_json_sha256(persisted_aux_payload)
        return expected

    async def fail_reconciliation(**kwargs):
        assert kwargs["tex_result"] is expected
        raise RuntimeError("simulated reconciliation failure")

    monkeypatch.setattr(
        "app.ingestion.tex_source._extract_source_archive",
        fake_extract,
    )
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fail_reconciliation,
    )

    with pytest.raises(RuntimeError, match="reconciliation failure"):
        await StatementExtractionService(
            session_factory,
            settings=Settings(
                _env_file=None,
                tex_aux_compilation_enabled=True,
                tex_aux_compiler_identity="texlive-test-runtime-2026.1",
            ),
        ).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(),
        )

    expected_aux_payload = json.loads(json.dumps(asdict(expected.aux)))
    async with session_factory() as session:
        stored = await session.get(ArxivDocumentSource, document_id)
        assert stored is not None
        assert stored.aux_compilation_json == expected_aux_payload
        assert stored.aux_compilation_sha256 == canonical_json_sha256(
            expected_aux_payload
        )
        assert stored.aux_compiler_version == "texlive-test-runtime-2026.1"
        assert stored.tex_extraction_json is None
        assert stored.reconciliation_json is None

    assert (
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_compiler_identity="texlive-test-runtime-2026.1",
        )
        is expected
    )
    assert received_cache_payloads == [None, expected_aux_payload]


@pytest.mark.parametrize("status", ["failed", "timed_out"])
async def test_retryable_aux_result_is_not_committed_to_durable_cache(
    session_factory,
    app_factory,
    monkeypatch,
    status: str,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=b"archive-bytes")
    base = _tex_result()
    expected = replace(
        base,
        aux=replace(base.aux, status=status),  # type: ignore[arg-type]
    )

    monkeypatch.setattr(
        "app.ingestion.tex_source._extract_source_archive",
        lambda *args, **kwargs: expected,
    )

    assert (
        await load_document_tex_result(session_factory, document_id=document_id)
        is expected
    )
    async with session_factory() as session:
        stored = await session.get(ArxivDocumentSource, document_id)
        assert stored is not None
        assert stored.aux_compilation_json is None
        assert stored.aux_compilation_sha256 is None
        assert stored.aux_compiler_version is None


async def test_statement_service_passes_tex_result_and_atomically_stores_provenance(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    markdown = "Statement text."
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown=markdown,
        ocr_blocks_json=canonical_ocr_payload(markdown, index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=b"raw-tex-secret")
    tex_result = _tex_result()
    reconciliation = {
        "schema_version": 1,
        "policy_version": "policy-v1",
        "identity": "reconciliation-id",
        "tex_results": [],
        "tex_index_to_final_index": [],
        "unowned_proofs": [],
        "totals": {
            "tex_total": 0,
            "llm_total": 1,
            "final_total": 1,
            "proposed_recovered": 0,
        },
        "diagnostics": [],
        "reference_projection": {
            "schema_version": 1,
            "decisions": [],
            "totals": {
                "mentions_considered": 0,
                "eligible_statement_edges": 0,
                "corroborated_existing_edges": 0,
                "newly_projected_edges": 0,
                "conflicts": 0,
                "self_targets_dropped": 0,
                "non_statement_targets_dropped": 0,
                "missing_or_excluded_targets": 0,
                "invalid_mappings": 0,
            },
        },
    }

    async def fake_load(*args, **kwargs):
        assert kwargs["aux_compilation_enabled"] is False
        assert kwargs["aux_compiler_identity"] == "texlive-test-runtime-2026.1"
        return tex_result

    async def fake_pipeline(**kwargs):
        assert kwargs["tex_result"] is tex_result
        assert not kwargs["reconciliation_policy"].automatic_recovery_enabled
        return {
            "chunking": {"chunk_count": 1},
            "extraction": {"processed": 1},
            "enrichment": {"statements_total": 1},
            "resolved_statements": {
                "statements": [
                    {
                        "index": 0,
                        "type": "Theorem",
                        "author_label": "1",
                        "statement": markdown,
                    }
                ],
                "summary": {"reconciliation": reconciliation},
            },
        }

    monkeypatch.setattr("app.ingestion.statements.load_document_tex_result", fake_load)
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async",
        fake_pipeline,
    )

    await StatementExtractionService(
        session_factory,
        settings=Settings(
            _env_file=None,
            tex_aux_compilation_enabled=False,
            tex_aux_compiler_identity="texlive-test-runtime-2026.1",
        ),
    ).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    async with session_factory() as session:
        stored = await session.get(ArxivDocumentSource, document_id)
        assert stored is not None
        assert stored.tex_extraction_json == json.loads(json.dumps(asdict(tex_result)))
        assert stored.aux_compilation_json == json.loads(
            json.dumps(asdict(tex_result.aux))
        )
        assert stored.reconciliation_json == reconciliation
        assert stored.tex_extractor_version == "schema-1"
        assert stored.aux_compiler_version == "texlive-test-runtime-2026.1"
        assert stored.matcher_version == "policy-v1"

        events = list(
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id,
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
        assert TRUSTED_ARXIV_LOCAL_PROFILE in persisted_payloads
        assert "texlive-test-runtime-2026.1" not in persisted_payloads
        assert "pdflatex" not in persisted_payloads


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

    with pytest.raises(RuntimeError, match="raw source path"):
        await StatementExtractionService(session_factory).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(),
        )

    async with session_factory() as session:
        events = list(
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id,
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
        raise OptionalTexSourceFailure("bounded structural parser failure")

    async def fake_pipeline(**kwargs):
        assert kwargs["tex_result"] is None
        return {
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
        }

    monkeypatch.setattr(
        "app.ingestion.statements.load_document_tex_result", fail_optional_load
    )
    monkeypatch.setattr(
        "app.ingestion.statements.run_statement_pipeline_async", fake_pipeline
    )

    response = await StatementExtractionService(
        session_factory, settings=Settings(_env_file=None)
    ).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    assert response["resolved_statements"]["statements"][0]["statement"] == markdown
    async with session_factory() as session:
        events = list(
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id,
                    ObservabilityEvent.event_type.in_(
                        [
                            "document_pipeline.statement_extraction.tex_extract.failed",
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
        ("tex_extract", "failed"),
        ("tex_aux", "skipped"),
        ("tex_reconcile", "skipped"),
        ("tex_reference_projection", "skipped"),
    }
