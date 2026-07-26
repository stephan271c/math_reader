from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace
from pathlib import Path
from threading import Event
from uuid import UUID

import pytest
from sqlalchemy import select

import app.ingestion.tex_source as tex_source_module
import doc_processing.tex_source.extraction as tex_extraction_module
from app.arxiv.models import ArxivDocumentSource
from app.arxiv.repository import ArxivDocumentSourceRepository, ArxivSourceIdentity
from app.core.config import Settings
from app.ingestion.statements import StatementExtractionService
from app.ingestion.tex_source import OptionalTexSourceFailure, load_document_tex_result
from app.ingestion.tex_observability import tex_aux_payload
from app.observability.models import ObservabilityEvent
from doc_processing.arxiv import (
    ArxivReference,
    ArxivSourceFetch,
    ArxivSourceMagicType,
    ResolvedArxivMetadata,
)
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.parts import FlattenedStatement
from doc_processing.extraction.statement_pipeline import StatementPipelineResult
from doc_processing.reconciliation import reconcile_statements
from doc_processing.reconciliation.contracts import RECONCILIATION_POLICY_VERSION
from doc_processing.reconciliation.observability import (
    ProofDecisionCounts,
    ReconciliationObservabilitySummary,
    StatementDecisionCounts,
)
from doc_processing.references.tex_overlay import TexReferenceProjectionTotals
from doc_processing.tex_source import (
    AuxCompilationResult,
    HISTORICAL_AUX_COMPILATION_PROFILE,
    TRUSTED_ARXIV_LOCAL_PROFILE,
    TexExtractionResult,
    extract_tex_directory,
)
from tests.app.statement_pipeline_fakes import build_statement_pipeline_result
from tests.ocr_fixtures import canonical_ocr_payload


@pytest.fixture(autouse=True)
def _reset_tex_result_cache():
    tex_source_module._TEX_RESULT_CACHE.clear()
    tex_source_module._PREPARED_TEX_CACHE.clear()
    yield
    tex_source_module._TEX_RESULT_CACHE.clear()
    tex_source_module._PREPARED_TEX_CACHE.clear()


def _reconciliation_summary(
    *, projection: bool = True
) -> ReconciliationObservabilitySummary:
    return ReconciliationObservabilitySummary(
        policy_version=RECONCILIATION_POLICY_VERSION,
        statement_counts=StatementDecisionCounts(0, 0, 0, 0, 0),
        proof_counts=ProofDecisionCounts(0, 0, 0, 0, 0, 0, 0, 0),
        reference_projection_totals=(
            TexReferenceProjectionTotals(0, 0, 0, 0, 0, 0, 0, 0) if projection else None
        ),
    )


def _tex_result() -> TexExtractionResult:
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
            attempt_count=1,
            engine="pdflatex",
            label_to_display_number={"fixture": "1"},
            metadata={
                "compilation_profile": HISTORICAL_AUX_COMPILATION_PROFILE,
                "runner_profile": TRUSTED_ARXIV_LOCAL_PROFILE,
                "runner_policy_version": "trusted-arxiv-local-v4",
                "aux_parser_version": "aux-parser-v4",
            },
        ),
    )


async def _seed_arxiv_source(
    session_factory,
    document_id,
    *,
    payload: bytes = b"source",
    source: ArxivSourceFetch | None = None,
) -> None:
    requested = ArxivReference("2012.40012", None)
    metadata = ResolvedArxivMetadata(
        reference=ArxivReference("2012.40012", 1),
        title="Fixture",
        license_uri=None,
    )
    canonical_source = source or ArxivSourceFetch.downloaded(
        payload,
        magic_type=ArxivSourceMagicType.tex,
    )
    async with session_factory() as session:
        await ArxivDocumentSourceRepository(session).create(
            document_id=document_id,
            requested=requested,
            metadata=metadata,
            source=canonical_source,
        )
        await session.commit()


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
        persisted = await ArxivDocumentSourceRepository(session).get(document_id)

    assert persisted is not None
    assert persisted.source_fetch_status == source.status.value
    assert persisted.source_fetch_diagnostic == source.diagnostic
    if pdf_only:
        assert persisted.source_archive is None
        assert (
            await load_document_tex_result(session_factory, document_id=document_id)
            is None
        )
    else:
        assert persisted.source_archive == source.payload
        assert persisted.source_size == source.size_bytes
        assert persisted.source_sha256 == source.sha256
        assert source.magic_type is not None
        assert persisted.source_magic_type == source.magic_type.value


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
        is expected
    )


def _source_identity() -> ArxivSourceIdentity:
    return ArxivSourceIdentity(
        document_id=UUID(int=1),
        base_id="2012.40011",
        requested_version=None,
        resolved_arxiv_id="2012.40011v1",
        resolved_version=1,
        abstract_url="https://arxiv.org/abs/2012.40011v1",
        pdf_url="https://arxiv.org/pdf/2012.40011v1",
        source_url="https://arxiv.org/e-print/2012.40011v1",
        source_fetch_status="downloaded",
        source_size=13,
        source_magic_type="tex",
        source_sha256="a" * 64,
    )


@pytest.mark.parametrize("missing_field", ["source_sha256", "source_size"])
def test_downloaded_source_digest_requires_cache_and_currentness_fields(
    missing_field: str,
) -> None:
    identity = _source_identity()
    identity = (
        replace(identity, source_sha256=None)
        if missing_field == "source_sha256"
        else replace(identity, source_size=None)
    )
    with pytest.raises(
        tex_source_module.PersistedTexSourceInvariantError,
        match="missing required source fields",
    ):
        tex_source_module._canonical_downloaded_source_digest(identity)


def test_downloaded_source_digest_rejects_unsupported_status() -> None:
    with pytest.raises(
        tex_source_module.PersistedTexSourceInvariantError,
        match="unsupported fetch status",
    ):
        tex_source_module._canonical_downloaded_source_digest(
            replace(_source_identity(), source_fetch_status="unexpected")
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


async def test_explicit_tex_rerun_reuses_stable_process_result(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="True.",
        ocr_blocks_json=canonical_ocr_payload("True.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=b"source")
    calls = 0
    identity_reads = 0
    archive_reads = 0
    original_identity_get = ArxivDocumentSourceRepository.get_source_identity
    original_archive_get = ArxivDocumentSourceRepository.get_source_archive

    async def counted_identity_get(self, requested_document_id):
        nonlocal identity_reads
        identity_reads += 1
        return await original_identity_get(self, requested_document_id)

    async def counted_archive_get(self, identity):
        nonlocal archive_reads
        archive_reads += 1
        if archive_reads > 1:
            raise AssertionError("warm TeX result cache loaded source_archive")
        return await original_archive_get(self, identity)

    def fake_extract(*args, **kwargs):
        nonlocal calls
        calls += 1
        return _tex_result()

    monkeypatch.setattr(
        "app.ingestion.tex_source._extract_source_archive", fake_extract
    )
    monkeypatch.setattr(
        ArxivDocumentSourceRepository,
        "get_source_identity",
        counted_identity_get,
    )
    monkeypatch.setattr(
        ArxivDocumentSourceRepository,
        "get_source_archive",
        counted_archive_get,
    )

    await load_document_tex_result(session_factory, document_id=document_id)
    await load_document_tex_result(session_factory, document_id=document_id)

    assert calls == 1
    assert identity_reads == 2
    assert archive_reads == 1


@pytest.mark.parametrize(
    "aux_status",
    ["failed", "timed_out", "cancelled", "resource_limited", "unavailable"],
)
async def test_retryable_aux_result_does_not_poison_process_cache(
    session_factory,
    app_factory,
    monkeypatch,
    aux_status: str,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="True.",
        ocr_blocks_json=canonical_ocr_payload("True.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=b"source")
    calls = 0
    retryable = replace(
        _tex_result(),
        aux=AuxCompilationResult(
            status=aux_status,
            attempt_count=1,
            had_errors=True,
        ),
    )
    stable = _tex_result()

    def fake_extract(*args, **kwargs):
        nonlocal calls
        calls += 1
        return retryable if calls == 1 else stable

    monkeypatch.setattr(
        "app.ingestion.tex_source._extract_source_archive", fake_extract
    )

    assert (
        await load_document_tex_result(session_factory, document_id=document_id)
        is retryable
    )
    assert (
        await load_document_tex_result(session_factory, document_id=document_id)
        is stable
    )
    assert (
        await load_document_tex_result(session_factory, document_id=document_id)
        is stable
    )
    assert calls == 2


async def test_retryable_aux_reuses_prepared_analysis_but_invokes_aux_twice(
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
    analysis_calls = 0
    aux_calls = 0
    original_analyze = tex_extraction_module._analyze_source_tree

    def counted_analyze(*args, **kwargs):
        nonlocal analysis_calls
        analysis_calls += 1
        return original_analyze(*args, **kwargs)

    def retryable_aux(*args, **kwargs):
        nonlocal aux_calls
        aux_calls += 1
        return AuxCompilationResult(
            status="failed",
            attempt_count=6,
            had_errors=True,
        )

    monkeypatch.setattr(tex_extraction_module, "_analyze_source_tree", counted_analyze)
    monkeypatch.setattr(tex_source_module, "compile_aux", retryable_aux)

    first = await load_document_tex_result(session_factory, document_id=document_id)
    second = await load_document_tex_result(session_factory, document_id=document_id)

    assert first is not None and second is not None
    assert first.statements == second.statements
    assert [statement.raw_tex for statement in first.statements] == ["Stable theorem."]
    assert analysis_calls == 1
    assert aux_calls == 2


async def test_replaced_source_digest_does_not_reuse_prepared_facts(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    first_payload = (
        rb"\documentclass{article}\begin{document}"
        rb"\begin{theorem}First source.\end{theorem}\end{document}"
    )
    second_payload = (
        rb"\documentclass{article}\begin{document}"
        rb"\begin{theorem}Second source.\end{theorem}\end{document}"
    )
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="First source.",
        ocr_blocks_json=canonical_ocr_payload("First source.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=first_payload)
    analysis_calls = 0
    original_analyze = tex_extraction_module._analyze_source_tree

    def counted_analyze(*args, **kwargs):
        nonlocal analysis_calls
        analysis_calls += 1
        return original_analyze(*args, **kwargs)

    monkeypatch.setattr(tex_extraction_module, "_analyze_source_tree", counted_analyze)
    monkeypatch.setattr(
        tex_source_module,
        "compile_aux",
        lambda *args, **kwargs: AuxCompilationResult(status="failed"),
    )

    first = await load_document_tex_result(session_factory, document_id=document_id)
    replacement = ArxivSourceFetch.downloaded(
        second_payload,
        magic_type=ArxivSourceMagicType.tex,
    )
    async with session_factory() as session:
        source = await session.get(ArxivDocumentSource, document_id)
        assert source is not None
        source.source_archive = replacement.payload
        source.source_size = replacement.size_bytes
        source.source_sha256 = replacement.sha256
        await session.commit()
    second = await load_document_tex_result(session_factory, document_id=document_id)

    assert first is not None and second is not None
    assert [statement.raw_tex for statement in first.statements] == ["First source."]
    assert [statement.raw_tex for statement in second.statements] == ["Second source."]
    assert first.source_tree_hash != second.source_tree_hash
    assert analysis_calls == 2


async def test_aux_disabled_reuses_prepared_analysis_without_materializing_or_running(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    source_payload = (
        rb"\documentclass{article}\begin{document}"
        rb"\begin{theorem}Prepared source.\end{theorem}\end{document}"
    )
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Prepared source.",
        ocr_blocks_json=canonical_ocr_payload("Prepared source.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=source_payload)
    aux_calls = 0

    def retryable_aux(*args, **kwargs):
        nonlocal aux_calls
        aux_calls += 1
        return AuxCompilationResult(status="failed", had_errors=True)

    monkeypatch.setattr(tex_source_module, "compile_aux", retryable_aux)
    first = await load_document_tex_result(session_factory, document_id=document_id)

    def forbidden_work(*args, **kwargs):
        raise AssertionError("AUX-disabled prepared finalization rematerialized source")

    async def forbidden_archive_load(*args, **kwargs):
        raise AssertionError("prepared TeX cache loaded source_archive")

    monkeypatch.setattr(tex_source_module, "compile_aux", forbidden_work)
    monkeypatch.setattr(tex_source_module, "prepare_tex_source", forbidden_work)
    monkeypatch.setattr(
        ArxivDocumentSourceRepository,
        "get_source_archive",
        forbidden_archive_load,
    )
    second = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_compilation_enabled=False,
        aux_timeout_seconds=3.0,
    )
    third = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_compilation_enabled=False,
        aux_timeout_seconds=99.0,
    )

    assert first is not None and second is not None
    assert third is second
    assert first.statements == second.statements
    assert second.aux == AuxCompilationResult()
    assert aux_calls == 1


async def test_source_revision_change_during_blob_load_is_rejected(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="Statement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=b"first source")
    original_archive_get = ArxivDocumentSourceRepository.get_source_archive
    replacement = ArxivSourceFetch.downloaded(
        b"second source",
        magic_type=ArxivSourceMagicType.tex,
    )

    async def replace_before_archive_get(self, identity):
        async with session_factory() as session:
            source = await session.get(ArxivDocumentSource, document_id)
            assert source is not None
            source.source_archive = replacement.payload
            source.source_size = replacement.size_bytes
            source.source_sha256 = replacement.sha256
            await session.commit()
        return await original_archive_get(self, identity)

    monkeypatch.setattr(
        ArxivDocumentSourceRepository,
        "get_source_archive",
        replace_before_archive_get,
    )

    with pytest.raises(
        tex_source_module.PersistedTexSourceInvariantError,
        match="changed during exact archive hydration",
    ):
        await load_document_tex_result(session_factory, document_id=document_id)


def test_tex_result_cache_is_bounded_and_retains_only_typed_results(
    tmp_path: Path,
) -> None:
    expected = _tex_result()
    (tmp_path / "main.tex").write_text(
        r"\begin{theorem}Prepared.\end{theorem}", encoding="utf-8"
    )
    prepared = tex_extraction_module.prepare_tex_directory(tmp_path)
    assert prepared is not None

    for value in range(tex_source_module._TEX_RESULT_CACHE_MAX_ENTRIES + 1):
        digest = f"{value:064x}"
        key = tex_source_module._cache_key(
            UUID(int=value),
            digest,
            aux_compilation_enabled=True,
            aux_timeout_seconds=45.0,
        )
        tex_source_module._remember_tex_result(key, expected)
        tex_source_module._remember_prepared_tex(
            tex_source_module._prepared_cache_key(UUID(int=value), digest),
            prepared,
        )

    assert len(tex_source_module._TEX_RESULT_CACHE) == 32
    assert len(tex_source_module._PREPARED_TEX_CACHE) == 32
    assert all(
        isinstance(value, TexExtractionResult)
        for value in tex_source_module._TEX_RESULT_CACHE.values()
    )
    assert all(
        key.document_id != UUID(int=0) for key in tex_source_module._TEX_RESULT_CACHE
    )
    assert all(
        key.document_id != UUID(int=0) for key in tex_source_module._PREPARED_TEX_CACHE
    )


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

    assert tex_aux_payload(result) == {
        "aux_status": "available",
        "aux_available": True,
        "aux_attempt_count": 1,
        "aux_successful_engine": "pdflatex",
        "aux_had_errors": False,
        "aux_label_mapping_count": 1,
        "aux_bibliography_mapping_count": 0,
        "aux_runner_profile": TRUSTED_ARXIV_LOCAL_PROFILE,
        "aux_runner_policy_version": "trusted-arxiv-local-v4",
        "aux_compilation_profile": HISTORICAL_AUX_COMPILATION_PROFILE,
    }
    metadata["runner_profile"] = "/private/runner"
    metadata["runner_policy_version"] = "/private/policy"
    assert tex_aux_payload(result)["aux_runner_profile"] == (
        TRUSTED_ARXIV_LOCAL_PROFILE
    )

    unsafe_result = replace(result, aux=replace(result.aux, metadata=metadata))
    assert tex_aux_payload(unsafe_result) == {
        "aux_status": "available",
        "aux_available": True,
        "aux_attempt_count": 1,
        "aux_successful_engine": "pdflatex",
        "aux_had_errors": False,
        "aux_label_mapping_count": 1,
        "aux_bibliography_mapping_count": 0,
        "aux_compilation_profile": HISTORICAL_AUX_COMPILATION_PROFILE,
    }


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
        is expected
    )
    assert (
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_timeout_seconds=8.0,
        )
        is expected
    )
    assert (
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_timeout_seconds=8.0,
        )
        is expected
    )
    assert (
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_compilation_enabled=False,
            aux_timeout_seconds=8.0,
        )
        is expected
    )
    assert (
        await load_document_tex_result(
            session_factory,
            document_id=document_id,
            aux_compilation_enabled=False,
            aux_timeout_seconds=99.0,
        )
        is expected
    )
    assert received == [b"archive-bytes", b"archive-bytes", b"archive-bytes"]
    assert aux_modes == [True, True, False]
    assert aux_timeouts == [45.0, 8.0, 8.0]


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
        assert kwargs["tex_result"] is tex_result
        assert kwargs["reconciliation_policy"].automatic_recovery_enabled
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
        settings=Settings(_env_file=None, tex_aux_compilation_enabled=False),
    ).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    async with session_factory() as session:
        stored = await session.get(ArxivDocumentSource, document_id)
        assert stored is not None
        for legacy_field in (
            "tex_extraction_json",
            "tex_extraction_sha256",
            "tex_extractor_version",
            "aux_compilation_json",
            "aux_compilation_sha256",
            "aux_compiler_version",
            "reconciliation_json",
            "reconciliation_sha256",
            "matcher_version",
        ):
            assert not hasattr(stored, legacy_field)
        assert statement_count == 1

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
        assert "pdflatex" in persisted_payloads
        events_by_type = {event.event_type: event for event in events}
        assert events_by_type[
            "document_pipeline.statement_extraction.tex_reconcile.completed"
        ].payload_json == {
            "stage": "tex_reconcile",
            "status": "completed",
            **reconciliation.reconciliation_event_payload(),
        }
        assert events_by_type[
            "document_pipeline.statement_extraction.tex_reference_projection.completed"
        ].payload_json == {
            "stage": "tex_reference_projection",
            "status": "completed",
            **reconciliation.reference_projection_event_payload(),
        }

    assert len(pipeline_results) == 1
    pipeline_result = pipeline_results[0]
    assert pipeline_result.reconciliation_summary is reconciliation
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

    def compile_aux(_source_root: Path) -> AuxCompilationResult:
        return AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"[lemma]": "4.2", "owner": "4.3"},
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
    fallback_theorem = next(
        decision
        for decision in fallback_reconciliation.statement_decisions
        if fallback.statements[decision.tex_index].canonical_type == "theorem"
    )
    assert fallback_theorem.decision == "unmatched"

    tex_result = extract_tex_directory(tmp_path, aux_compiler=compile_aux)
    raw_statements = tuple(statement.raw_tex for statement in tex_result.statements)

    async def fake_load(*args, **kwargs):
        return tex_result

    monkeypatch.setattr("app.ingestion.statements.load_document_tex_result", fake_load)
    extraction_payloads = [
        {
            "source_file": "chunk_001.md",
            "model": "fixture-model",
            "usage": {},
            "finish_reason": None,
            "reasoning": [],
            "raw_response_chars": 0,
            "response": [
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
            ],
        }
    ]

    statement_count = await StatementExtractionService(
        session_factory,
        settings=Settings(_env_file=None),
    ).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
        extraction_payloads=extraction_payloads,
    )

    assert statement_count == 1
    assert (
        tuple(statement.raw_tex for statement in tex_result.statements)
        == raw_statements
    )
    async with session_factory() as session:
        reconciliation_event = await session.scalar(
            select(ObservabilityEvent).where(
                ObservabilityEvent.document_id == document_id,
                ObservabilityEvent.event_type
                == "document_pipeline.statement_extraction.tex_reconcile.completed",
            )
        )
    assert reconciliation_event is not None
    assert reconciliation_event.payload_json["matched_statement_count"] == 1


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
        await StatementExtractionService(session_factory).run_statement_extraction(
            document_id=document_id,
            config=StatementPipelineConfig(),
        )

    async with session_factory() as session:
        completed = list(
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id,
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

    statement_count = await StatementExtractionService(
        session_factory, settings=Settings(_env_file=None)
    ).run_statement_extraction(
        document_id=document_id,
        config=StatementPipelineConfig(),
    )

    assert statement_count == 1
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
