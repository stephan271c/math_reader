from __future__ import annotations

from dataclasses import replace

import pytest

import app.ingestion.tex_source as tex_source_module
import doc_processing.tex_source.extraction as tex_extraction_module
from app.arxiv.models import ArxivDocumentSource
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.ingestion.tex_source import load_document_tex_result
from doc_processing.arxiv import ArxivSourceFetch, ArxivSourceMagicType
from doc_processing.tex_source import AuxCompilationResult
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
    assert third == second
    assert first.statements == second.statements
    assert second.aux == AuxCompilationResult()
    assert aux_calls == 1
