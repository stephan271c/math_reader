from __future__ import annotations

import app.ingestion.tex_source as tex_source_module
import doc_processing.tex_source.extraction as tex_extraction_module
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.ingestion.tex_source import load_document_tex_result
from doc_processing.tex_source import TexCompilationArtifacts
from tests.app.ingestion.tex_source.scenarios import _seed_arxiv_source
from tests.ocr_fixtures import canonical_ocr_payload


async def test_deliberate_second_load_reprocesses_the_document(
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
    source_reads = 0
    analysis_calls = 0
    compiler_calls = 0
    original_get = ArxivDocumentSourceRepository.get
    original_analyze = tex_extraction_module._analyze_source_tree

    async def counted_get(self, requested_document_id):
        nonlocal source_reads
        source_reads += 1
        return await original_get(self, requested_document_id)

    def counted_analyze(*args, **kwargs):
        nonlocal analysis_calls
        analysis_calls += 1
        return original_analyze(*args, **kwargs)

    def failed_compilation(*args, **kwargs):
        nonlocal compiler_calls
        compiler_calls += 1
        return TexCompilationArtifacts(warning_codes=("latex_compile_failed",))

    monkeypatch.setattr(ArxivDocumentSourceRepository, "get", counted_get)
    monkeypatch.setattr(tex_extraction_module, "_analyze_source_tree", counted_analyze)
    monkeypatch.setattr(tex_source_module, "compile_aux", failed_compilation)

    first = await load_document_tex_result(session_factory, document_id=document_id)
    second = await load_document_tex_result(session_factory, document_id=document_id)

    assert first is not None and second is not None
    assert [statement.raw_tex for statement in first.statements] == ["Stable theorem."]
    assert second.statements == first.statements
    assert source_reads == 2
    assert compiler_calls == 2
    assert analysis_calls == 2
