from __future__ import annotations

from dataclasses import replace

import pytest

import app.ingestion.tex_source as tex_source_module
import doc_processing.tex_source.extraction as tex_extraction_module
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.ingestion.tex_source import load_document_tex_result
from doc_processing.tex_source import (
    AuxCompilationResult,
    AuxLabelMappingEvidence,
    extract_tex_directory,
)
from tests.app.ingestion.tex_source.scenarios import (
    _seed_arxiv_source,
    _tex_result,
)
from tests.ocr_fixtures import canonical_ocr_payload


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
    source_reads = 0
    original_get = ArxivDocumentSourceRepository.get

    async def counted_get(self, requested_document_id):
        nonlocal source_reads
        source_reads += 1
        if source_reads > 1:
            raise AssertionError("warm TeX result cache loaded the persisted source")
        return await original_get(self, requested_document_id)

    def fake_extract(*args, **kwargs):
        nonlocal calls
        calls += 1
        return _tex_result()

    monkeypatch.setattr(
        "app.ingestion.tex_source._extract_source_archive", fake_extract
    )
    monkeypatch.setattr(
        ArxivDocumentSourceRepository,
        "get",
        counted_get,
    )

    await load_document_tex_result(session_factory, document_id=document_id)
    await load_document_tex_result(session_factory, document_id=document_id)

    assert calls == 1
    assert source_reads == 1


async def test_stable_cache_preserves_statement_number_authority_evidence(
    session_factory,
    app_factory,
    monkeypatch,
    tmp_path,
) -> None:
    source_root = tmp_path / "qualified-source"
    source_root.mkdir()
    (source_root / "main.tex").write_text(
        r"\begin{theorem}\label{main}True.\end{theorem}",
        encoding="utf-8",
    )
    aux = AuxCompilationResult(
        status="available",
        attempt_count=1,
        engine="pdflatex",
        label_to_display_number={"main": "4.2"},
        label_mapping_evidence={
            "main": AuxLabelMappingEvidence(
                source_label="main",
                display_number="4.2",
                origin="fresh_success",
                aux_file="main.aux",
                compile_target="main.tex",
                engine="pdflatex",
                attempt_ordinal=1,
            )
        },
    )
    qualified = extract_tex_directory(
        source_root,
        aux_compiler=lambda _root: aux,
    )
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="True.",
        ocr_blocks_json=canonical_ocr_payload("True.", index=1),
    )
    await _seed_arxiv_source(session_factory, document_id, payload=b"source")

    monkeypatch.setattr(
        "app.ingestion.tex_source._extract_source_archive",
        lambda *args, **kwargs: qualified,
    )

    first = await load_document_tex_result(session_factory, document_id=document_id)
    second = await load_document_tex_result(session_factory, document_id=document_id)

    assert second is first
    assert second is not None
    authority = second.statements[0].number_authority
    assert authority.authoritative is True
    assert authority.label_role == "primary"
    assert authority.active_definition_count == 1
    assert authority.mapping_origin == "fresh_success"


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
        == retryable
    )
    assert (
        await load_document_tex_result(session_factory, document_id=document_id)
        == stable
    )
    assert (
        await load_document_tex_result(session_factory, document_id=document_id)
        == stable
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

    async def forbidden_source_load(*args, **kwargs):
        raise AssertionError("prepared TeX cache loaded the persisted source")

    monkeypatch.setattr(tex_source_module, "compile_aux", forbidden_work)
    monkeypatch.setattr(tex_source_module, "prepare_tex_source", forbidden_work)
    monkeypatch.setattr(
        ArxivDocumentSourceRepository,
        "get",
        forbidden_source_load,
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
    assert third == second
    assert first.statements == second.statements
    assert second.aux == AuxCompilationResult()
    assert aux_calls == 1
