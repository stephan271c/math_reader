from __future__ import annotations

from dataclasses import asdict
import json

from app.arxiv.models import ArxivDocumentSource
from app.ingestion.statements import StatementExtractionService
from app.ingestion.tex_source import load_document_tex_result
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.tex_source import AuxCompilationResult, TexExtractionResult
from tests.ocr_fixtures import canonical_ocr_payload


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
            metadata={"compiler_identity": "compiler-v1"},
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
                pdf_url="https://arxiv.org/pdf/2012.40012v1",
                source_url="https://export.arxiv.org/src/2012.40012v1",
                metadata_title="Fixture",
                license_uri=None,
                source_fetch_status="downloaded",
                source_fetch_diagnostic="downloaded",
                source_archive=payload,
                source_size=len(payload),
                source_magic_type="tex",
                source_sha256="0" * 64,
            )
        )
        await session.commit()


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
    expected = _tex_result()
    received: list[bytes] = []

    def fake_extract(payload: bytes) -> TexExtractionResult:
        received.append(payload)
        return expected

    monkeypatch.setattr(
        "app.ingestion.tex_source._extract_source_archive",
        fake_extract,
    )

    assert (
        await load_document_tex_result(session_factory, document_id=document_id)
        is expected
    )
    assert received == [b"archive-bytes"]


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
    await _seed_arxiv_source(session_factory, document_id)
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
        },
        "diagnostics": [],
    }

    async def fake_load(*args, **kwargs):
        return tex_result

    async def fake_pipeline(**kwargs):
        assert kwargs["tex_result"] is tex_result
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

    await StatementExtractionService(session_factory).run_statement_extraction(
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
        assert stored.aux_compiler_version == "compiler-v1"
        assert stored.matcher_version == "policy-v1"
