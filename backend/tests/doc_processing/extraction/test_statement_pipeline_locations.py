from __future__ import annotations

from doc_processing.extraction.contracts import (
    EnrichmentConfig,
    ExtractionStageResult,
    StatementPipelineConfig,
)
from doc_processing.extraction.region_enrichment import (
    StructuralReconciliationStageResult,
    run_geometry_enrichment_stage,
)
from doc_processing.extraction.statement_pipeline import (
    run_post_extraction_pipeline_async,
)
from doc_processing.reconciliation import reconcile_statements
from tests.doc_processing.extraction.statement_pipeline_scenarios import (
    _normalized_payload,
    _ocr_block,
    _pdf_backed_layout_context,
    _statement_payload,
    build_test_extraction_stage_result,
)
from tests.doc_processing.reconciliation.scenarios import (
    llm_statement,
    tex_result,
    tex_statement,
)


async def _run(
    markdown: str,
    *,
    responses: list[dict[str, object]],
    tex=None,
):
    return await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(1, markdown)]],
        ),
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(
            markdown,
            [_normalized_payload(source_file="chunk_001.md", response=responses)],
        ),
        tex_result=tex,
    )


async def test_final_llm_fragment_is_the_only_statement_geometry_authority() -> None:
    body = "Every final LLM fragment projects through canonical Markdown offsets."

    result = await _run(body, responses=[_statement_payload(statement=body)])

    [statement] = result.to_payload()["resolved_statements"]["statements"]
    assert (statement["markdown_start_offset"], statement["markdown_end_offset"]) == (
        0,
        len(body),
    )
    assert statement["pdf_regions"]


async def test_llm_text_outside_its_admitted_part_retains_null_geometry() -> None:
    first = "Lemma 1. The first extraction part remains here."
    target = "Theorem 2. This statement occurs only in the second extraction part."
    markdown = f"# First\n\n{first}\n\n# Second\n\n{target}"
    chunk_limit = 70
    extraction = build_test_extraction_stage_result(
        markdown,
        [
            _normalized_payload(
                source_file="chunk_001.md",
                response=[_statement_payload(statement=target)],
            ),
            _normalized_payload(source_file="chunk_002.md", response=[]),
        ],
        chunk_limit=chunk_limit,
    )
    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(1, markdown)]],
        ),
        config=StatementPipelineConfig(extraction_chunk_limit=chunk_limit),
        extraction=extraction,
    )

    [statement] = result.to_payload()["resolved_statements"]["statements"]
    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []


async def test_standalone_tex_uses_markdown_fragment_not_source_span_for_geometry() -> (
    None
):
    body = "A standalone TeX theorem has a safe exact visible Markdown fragment."
    source = tex_statement(1, body, statement_type="theorem")

    result = await _run(body, responses=[], tex=tex_result((source,)))

    [statement] = result.to_payload()["resolved_statements"]["statements"]
    assert source.span.char_start == 100
    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == len(body)
    assert statement["pdf_regions"]


async def test_unaligned_good_tex_statement_survives_with_null_geometry() -> None:
    body = "A good TeX statement whose visible body is absent from OCR remains represented."
    markdown = "The OCR surface contains unrelated text only."
    source = tex_statement(0, body, statement_type="definition")

    result = await _run(markdown, responses=[], tex=tex_result((source,)))

    [statement] = result.to_payload()["resolved_statements"]["statements"]
    assert statement["type"] == "Definition"
    assert statement["statement"] == body
    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert statement["pdf_regions"] == []


async def test_containment_projects_complete_tex_aligned_fragment_once() -> None:
    prefix = "The initial synthetic tray clause fixes every painted chamber."
    suffix = "Let G^+(T) denote the shimmer cone selected by that invented clause."
    markdown = f"{prefix}\n\n{suffix}"
    source = tex_statement(0, markdown, statement_type="definition")

    result = await _run(
        markdown,
        responses=[_statement_payload(statement=suffix, statement_type="Observation")],
        tex=tex_result((source,)),
    )

    [statement] = result.to_payload()["resolved_statements"]["statements"]
    assert statement["type"] == "Definition"
    assert statement["statement"] == markdown
    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == len(markdown)


def test_multiway_abstention_reaches_region_projection_without_offsets() -> None:
    body = "Repeated extraction geometry cannot safely assign three-way ownership."
    reconciliation = reconcile_statements(
        [llm_statement(body, index) for index in range(3)],
        markdown_text=body,
        llm_spans={index: (0, len(body)) for index in range(3)},
    )
    structural = StructuralReconciliationStageResult(
        extraction=ExtractionStageResult(
            summary={
                "provider": "test-fixture",
                "model": "fixture-model",
                "prompt_file": "fixture",
                "processed": 0,
                "skipped": 0,
                "errors": 0,
            },
            parts=(),
        ),
        reconciliation=reconciliation,
        statements=reconciliation.statements,
        statement_source_scopes={},
        parts_processed=0,
        parts_skipped=0,
    )
    geometry = run_geometry_enrichment_stage(
        structural,
        markdown_text=body,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=body,
            ocr_blocks=[[_ocr_block(1, body)]],
        ),
        config=EnrichmentConfig(),
    )

    statements = geometry.statements
    assert len(statements) == 3
    assert [statement["statement"] for statement in statements] == [body] * 3
    assert all(statement["markdown_start_offset"] is None for statement in statements)
    assert all(statement["markdown_end_offset"] is None for statement in statements)
    assert all(statement["pdf_regions"] == [] for statement in statements)
    assert all(statement["line_regions"] == [] for statement in statements)
    assert reconciliation.residual_geometry_abstention_count == 3
