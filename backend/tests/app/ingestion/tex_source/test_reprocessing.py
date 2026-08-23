from __future__ import annotations

from sqlalchemy import select

import doc_processing.tex_source.extraction as tex_extraction_module
from app.arxiv.repository import ArxivDocumentSourceRepository
from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.models import Document, DocumentTexSourceCheckpoint
from app.ingestion.tex_source import load_document_tex_result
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

    monkeypatch.setattr(ArxivDocumentSourceRepository, "get", counted_get)
    monkeypatch.setattr(tex_extraction_module, "_analyze_source_tree", counted_analyze)

    first = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_compilation_enabled=False,
    )
    second = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        aux_compilation_enabled=False,
    )

    assert first is not None and second is not None
    assert [statement.raw_tex for statement in first.statements] == ["Stable theorem."]
    assert second.statements == first.statements
    assert source_reads == 2
    assert analysis_calls == 2


async def test_fresh_generation_atomically_seeds_checkpoint_from_provenance(
    session_factory,
    app_factory,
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
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        original_generation = document.pipeline_generation_id

    result = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        expected_generation_id=original_generation,
        aux_compilation_enabled=False,
    )
    assert result is not None

    async with session_factory() as session:
        next_generation = await DocumentPipelineStateService(
            session
        ).begin_fresh_pipeline_generation(document_id)
        await session.commit()

    assert next_generation != original_generation
    reprocessed = await load_document_tex_result(
        session_factory,
        document_id=document_id,
        expected_generation_id=next_generation,
        aux_compilation_enabled=False,
    )
    assert reprocessed is not None
    assert [statement.raw_tex for statement in reprocessed.statements] == [
        "Stable theorem."
    ]
    async with session_factory() as session:
        checkpoint = await session.scalar(
            select(DocumentTexSourceCheckpoint).where(
                DocumentTexSourceCheckpoint.document_id == document_id
            )
        )
        assert checkpoint is not None
        assert checkpoint.pipeline_generation_id == next_generation
        assert await ArxivDocumentSourceRepository(session).get(document_id) is not None
