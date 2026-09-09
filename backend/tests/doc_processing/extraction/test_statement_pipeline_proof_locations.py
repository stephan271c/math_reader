from __future__ import annotations

from dataclasses import replace

import pytest

import doc_processing.extraction.statement_spans as statement_spans_module
from doc_processing.extraction.chunks import build_markdown_chunks
from doc_processing.extraction.contracts import (
    EnrichmentConfig,
    StatementPipelineConfig,
)
from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
    StatementSearchSourceScope,
    extraction_part_source_scope,
    prepare_statement_search_scope,
)
from doc_processing.extraction.statement_pipeline import (
    run_post_extraction_pipeline_async,
)
from doc_processing.extraction.region_enrichment import (
    run_geometry_enrichment_stage,
    run_structural_reconciliation_stage,
)
from doc_processing.extraction.statement_location import (
    StatementLocationRequest,
    locate_statement_rows_joint,
)
from doc_processing.extraction.statement_spans import (
    SpanLocationEvidence,
    locate_standalone_proof_span,
)
from doc_processing.layout.document_layout import build_document_layout_context
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index
from tests.doc_processing.extraction.statement_pipeline_scenarios import (
    _build_pdf,
    _build_pdf_pages,
    build_test_extraction_stage_result,
    _normalized_payload,
    _ocr_1000_bbox_from_pdf_bbox,
    _ocr_block,
    _ocr_blocks_from_lines,
    _pdf_backed_layout_context,
    _statement_payload,
)
from tests.doc_processing.reconciliation.scenarios import (
    tex_proof,
    tex_result,
    tex_statement,
)


def _proof_location_part(
    markdown: str,
    *,
    part_name: str = "chunk_001.json",
    source_chunk_id: str = "chunk_001",
) -> StatementSearchSourceScope:
    return extraction_part_source_scope(
        part_name=part_name,
        source_chunk_id=source_chunk_id,
        raw_text=markdown,
        document_start=0,
        document_end=len(markdown),
        document_markdown=markdown,
    )


def _exact_span(markdown: str, text: str) -> SpanLocationEvidence:
    start = markdown.index(text)
    return SpanLocationEvidence(
        source_span=(start, start + len(text)),
        document_span=(start, start + len(text)),
        location_method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
    )


async def test_statement_pipeline_rejects_proof_text_from_another_chunk() -> None:
    statement_text = "Lemma 1. The first chunk stays here."
    proof_text = "Proof. This proof belongs only to the second chunk."
    markdown = "\n\n".join(["# First", statement_text, "# Second", proof_text])
    chunk_limit = 70
    chunks = build_markdown_chunks(markdown, limit=chunk_limit)
    assert len(chunks) == 2
    assert proof_text not in chunks[0].source_text
    assert proof_text in chunks[1].source_text

    ocr_blocks = [[_ocr_block(1, markdown)]]
    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(extraction_chunk_limit=chunk_limit),
        extraction=build_test_extraction_stage_result(
            markdown,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[
                        {
                            **_statement_payload(
                                statement=statement_text,
                                proof=proof_text,
                            ),
                            "references": [
                                {
                                    "raw": "Theorem 99",
                                    "kind": "absolute",
                                    "citation": None,
                                    "target": "99",
                                }
                            ],
                        }
                    ],
                ),
                _normalized_payload(source_file="chunk_002.md", response=[]),
            ],
            chunk_limit=chunk_limit,
        ),
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    [unresolved] = statement["references"]
    assert unresolved["analysis_status"] == "failure"
    assert unresolved["resolved_index"] is None
    assert "cross_part_mismatch" not in payload["enrichment"]["proof_span_counts"]
    assert payload["enrichment"]["proof_span_counts"]["unlocated"] == 1


async def test_statement_pipeline_suppresses_llm_row_supported_only_inside_proof() -> (
    None
):
    statement_text = "Alpha beta gamma delta epsilon zeta eta theta."
    proof_text = f"Proof. We restate that {statement_text} Then the argument finishes."
    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=proof_text,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=proof_text,
            ocr_blocks=[[_ocr_block(1, proof_text)]],
        ),
        config=StatementPipelineConfig(extraction_chunk_limit=1000),
        extraction=build_test_extraction_stage_result(
            proof_text,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[
                        _statement_payload(
                            statement=statement_text,
                            proof=proof_text,
                        )
                    ],
                )
            ],
            chunk_limit=1000,
        ),
    )

    payload = result.to_payload()
    assert payload["resolved_statements"]["statements"] == []
    assert payload["enrichment"]["statements_total"] == 0


async def test_proof_hazard_suppression_preserves_admitted_tex_statement() -> None:
    statement_text = "Alpha beta gamma delta epsilon zeta eta theta."
    proof_text = f"Proof. We restate that {statement_text} Then the argument finishes."
    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=proof_text,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=proof_text,
            ocr_blocks=[[_ocr_block(1, proof_text)]],
        ),
        config=StatementPipelineConfig(extraction_chunk_limit=1000),
        extraction=build_test_extraction_stage_result(
            proof_text,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[
                        _statement_payload(
                            statement=statement_text,
                            proof=proof_text,
                            statement_type="Theorem",
                        )
                    ],
                )
            ],
            chunk_limit=1000,
        ),
        tex_result=tex_result(
            (tex_statement(0, statement_text, statement_type="theorem"),)
        ),
    )

    [statement] = result.to_payload()["resolved_statements"]["statements"]
    statement_start = proof_text.index(statement_text)
    assert statement["statement"] == statement_text
    assert statement["markdown_start_offset"] == statement_start
    assert statement["markdown_end_offset"] == statement_start + len(statement_text)
    assert statement["proof"] is None


async def test_statement_pipeline_attaches_adjacent_proof_before_corollary() -> None:
    proof_text = "From Proposition 8.2.4 and Lemma 5.7.3 we infer:"
    statement_text = "Every violet tray has exactly one mirror glim."
    heading = "Corollary 9.4.2"
    markdown = "\n\n".join(
        [
            "where q_J: glow T -> T(J) are the synthetic probes.",
            proof_text,
            f"{heading} {statement_text}",
            "The invented tray rule (9.4) suggests the next synthetic result.",
        ]
    )
    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[
                [
                    _ocr_block(1, proof_text, bbox_2d=[10, 10, 300, 30]),
                    _ocr_block(2, statement_text, bbox_2d=[10, 40, 300, 60]),
                ]
            ],
        ),
        config=StatementPipelineConfig(extraction_chunk_limit=1000),
        extraction=build_test_extraction_stage_result(
            markdown,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[
                        {
                            **_statement_payload(
                                statement=statement_text,
                                proof=proof_text,
                                statement_type="Corollary",
                            ),
                            "author_label": "9.4.2",
                        }
                    ],
                )
            ],
            chunk_limit=1000,
        ),
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]
    proof_start = markdown.index(proof_text)
    statement_start = markdown.index(statement_text)
    assert statement["proof_markdown_start_offset"] == proof_start
    assert statement["proof_markdown_end_offset"] == proof_start + len(proof_text)
    assert statement["markdown_start_offset"] == statement_start
    assert statement["proof_markdown_end_offset"] < statement["markdown_start_offset"]
    assert statement["proof_pdf_regions"]
    assert payload["enrichment"]["proof_span_counts"]["preceding"] == 1
    assert statement["proof_location"]["text_locations"][0]["role"] == "canonical"


def test_preceding_proof_matches_thousands_of_characters_before_owner() -> None:
    proof_text = "The local derivation supplies all required identities."
    statement_text = "The conclusion holds."
    markdown = "\n\n".join(
        [proof_text, "intervening calculation " + ("x" * 6_000), statement_text]
    )

    located = locate_standalone_proof_span(
        source_scope=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
    )

    assert located.document_span == (0, len(proof_text))


def test_preceding_proof_outside_owner_window_abstains() -> None:
    proof_text = "The local derivation supplies all required identities."
    statement_text = "The conclusion holds."
    markdown = "\n\n".join(
        [proof_text, "remote calculation " + ("x" * 20_100), statement_text]
    )

    located = locate_standalone_proof_span(
        source_scope=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
    )

    assert located.document_span is None
    assert located.anomalies == ("proof_outside_owner_window",)


def test_preceding_proof_ignores_intervening_statement_boundary() -> None:
    proof_text = "The local derivation supplies all required identities."
    previous = "Lemma 1 The earlier statement holds."
    statement_text = "The conclusion holds."
    markdown = "\n\n".join([proof_text, previous, f"Theorem 2 {statement_text}"])

    located = locate_standalone_proof_span(
        source_scope=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
    )

    assert located.document_span == (0, len(proof_text))


def test_multiple_following_proof_occurrences_abstain() -> None:
    statement_text = "The conclusion holds."
    proof_text = "The following derivation supplies all required identities."
    markdown = "\n\n".join([f"Theorem 2 {statement_text}", proof_text, proof_text])

    located = locate_standalone_proof_span(
        source_scope=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
    )

    assert located.document_span is None
    assert located.tie_count == 2
    assert located.anomalies == ("proof_candidate_ambiguous",)


def test_repeated_long_exact_proof_occurrences_preserve_abstention_policy() -> None:
    statement_text = "The long conclusion holds."
    proof_text = " ".join(f"proofstep{index}" for index in range(160))
    markdown = "\n\n".join([f"Theorem 3 {statement_text}", proof_text, proof_text])

    located = locate_standalone_proof_span(
        source_scope=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
    )

    assert located.document_span is None
    assert located.tie_count == 2
    assert located.anomalies == ("proof_candidate_ambiguous",)


def test_direct_and_carried_proof_occurrences_select_identically() -> None:
    statement_text = "The conclusion holds."
    proof_text = "The following derivation supplies all required identities."
    markdown = "\n\n".join(
        [proof_text, f"Theorem 2 {statement_text}", proof_text, proof_text]
    )
    part = _proof_location_part(markdown)
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="part:chunk_001.json:chunk_001",
        raw_text=markdown,
        document_start=0,
    )
    direct = locate_standalone_proof_span(
        source_scope=part,
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
        prepared_scope=scope,
    )
    [carried_row] = locate_statement_rows_joint(
        [StatementLocationRequest(statement_text, part, proof_text)],
        document_markdown=markdown,
        search_context=context,
    )
    carried = carried_row.proof_location

    assert carried == direct
    assert carried is not None
    assert direct.tie_count == 3
    assert direct.anomalies == ("proof_candidate_ambiguous",)


def test_wrapped_proof_profiles_canonicalize_to_one_attachable_occurrence() -> None:
    statement_text = "The conclusion holds."
    proof_text = "**Proof. The complete local argument works.**"
    markdown = f"Theorem 2 {statement_text}\n\n{proof_text}"

    located = locate_standalone_proof_span(
        source_scope=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
    )

    proof_start = markdown.index(proof_text)
    assert located.document_span == (proof_start, proof_start + len(proof_text))
    assert located.tie_count == 1
    assert located.location_method == "exact_raw"


def test_following_proof_matches_after_intervening_statement() -> None:
    first = "The first conclusion holds."
    second = "The second conclusion holds."
    proof_text = "The following derivation supplies all required identities."
    markdown = "\n\n".join([f"Theorem 1 {first}", f"Theorem 2 {second}", proof_text])

    located = locate_standalone_proof_span(
        source_scope=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, first),
    )

    proof_start = markdown.index(proof_text)
    assert located.document_span == (proof_start, proof_start + len(proof_text))


def test_unlocated_owner_admits_one_unique_proof_in_originating_part() -> None:
    proof_text = "The unique derivation supplies all required identities."
    markdown = "\n\n".join(["Unrelated OCR paragraph.", proof_text])

    located = locate_standalone_proof_span(
        source_scope=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=SpanLocationEvidence(source_span=None, document_span=None),
    )

    proof_start = markdown.index(proof_text)
    assert located.document_span == (proof_start, proof_start + len(proof_text))


async def test_unlocated_owner_publishes_unique_proof_marker_and_geometry() -> None:
    statement_text = "Theorem 9. This provider theorem is absent from OCR."
    target_text = "Lemma 4.2. The located target remains available."
    proof_text = "The unique derivation supplies all required identities."
    markdown = "\n\n".join([target_text, proof_text])
    source_pdf = _build_pdf_pages([[target_text, proof_text]])
    target_payload = _statement_payload(
        statement=target_text,
        statement_type="Lemma",
    )
    target_payload.update(author_label="4.2", system_number="4.2")
    source_payload = _statement_payload(statement=statement_text, proof=proof_text)
    source_payload.update(
        author_label="9",
        system_number="9",
        references=[
            {
                "raw": "Lemma 4.2",
                "kind": "absolute",
                "citation": None,
                "target": "4.2",
            }
        ],
    )

    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=_ocr_blocks_from_lines(
                page_lines=[[target_text, proof_text]],
                source_pdf=source_pdf,
            ),
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(
            markdown,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[target_payload, source_payload],
                )
            ],
        ),
    )

    target, statement = result.to_payload()["resolved_statements"]["statements"]
    proof_start = markdown.index(proof_text)
    assert statement["statement"] == statement_text
    assert statement["proof"] == proof_text
    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []
    assert statement["proof_markdown_start_offset"] == proof_start
    assert statement["proof_markdown_end_offset"] == proof_start + len(proof_text)
    assert statement["proof_pdf_regions"]
    assert statement["proof_line_regions"]
    assert statement["proof_location"]["text_locations"][0]["role"] == "canonical"
    assert statement["references"][0]["resolved_index"] == 0
    assert target["used_by"][0]["statement_index"] == 1


@pytest.mark.parametrize(
    ("proof_text", "fragment"),
    [
        (
            "Proof opening omitted from OCR. "
            "middle calculation supplies all six required stable identities. "
            "The final conclusion is also omitted from OCR.",
            "middle calculation supplies all six required stable identities",
        ),
        (
            "Opening words are absent. The middle calculation now supplies all "
            "required stable identities clearly. Closing words are absent.",
            "middle calculation now supplies OCR all required stable identities "
            "clearly",
        ),
    ],
    ids=("exact-fragment", "fuzzy-fragment"),
)
def test_proof_fragment_recovers_tight_noncanonical_boundaries(
    proof_text: str,
    fragment: str,
) -> None:
    statement_text = "Theorem 4.5. The conclusion holds."
    markdown = "\n\n".join([statement_text, fragment])

    located = locate_standalone_proof_span(
        source_scope=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
    )

    fragment_start = markdown.index(fragment)
    assert located.document_span == (
        fragment_start,
        fragment_start + len(fragment),
    )
    assert located.location_method == "weak_interval"


def test_complete_proof_with_small_ocr_insertion_stays_near_equivalent() -> None:
    query_tokens = [f"t{chr(0x400 + index)}" for index in range(90)]
    proof_text = " ".join(query_tokens)
    source_proof = " ".join(
        [*query_tokens[:45], "ocr", "heading", "noise", *query_tokens[45:]]
    )
    statement_text = "The conclusion holds."
    markdown = f"{statement_text}\n\n{source_proof}"

    located = locate_standalone_proof_span(
        source_scope=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
    )
    validation = statement_spans_module.validate_statement_span(
        document_markdown=markdown,
        statement_text=proof_text,
        statement_span=located,
    )

    assert located.document_span == (markdown.index(source_proof), len(markdown))
    assert located.location_method == "aligned_two_sided"
    assert validation.kind == "fuzzy"
    assert validation.accepted


async def test_proof_fragment_publishes_one_selected_range_with_geometry() -> None:
    statement_text = "Theorem 4.5. The conclusion holds."
    fragment = "middle calculation supplies all six required stable identities"
    proof_text = (
        "Proof opening omitted from OCR. "
        f"{fragment}. "
        "The final conclusion is also omitted from OCR."
    )
    markdown = "\n".join([statement_text, fragment])
    source_pdf = _build_pdf_pages([[statement_text, fragment]])

    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=_ocr_blocks_from_lines(
                page_lines=[[statement_text, fragment]],
                source_pdf=source_pdf,
            ),
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(
            markdown,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[
                        _statement_payload(statement=statement_text, proof=proof_text)
                    ],
                )
            ],
        ),
    )

    statement = result.to_payload()["resolved_statements"]["statements"][0]
    fragment_start = markdown.index(fragment)
    assert statement["proof_markdown_start_offset"] == fragment_start
    assert statement["proof_markdown_end_offset"] == fragment_start + len(fragment)
    [proof_location] = statement["proof_location"]["text_locations"]
    assert proof_location["span"]["start_offset"] == fragment_start
    assert proof_location["span"]["end_offset"] == fragment_start + len(fragment)
    assert proof_location["role"] == "best_effort"
    assert proof_location["atomic_chunk_protection"] is True
    assert statement["proof_pdf_regions"]


def test_unrelocatable_tex_proof_retains_carried_llm_range() -> None:
    statement_text = (
        "The compactness conclusion has enough stable words for exact location."
    )
    ocr_proof = (
        "By compactness every open cover has a finite subcover which proves the claim."
    )
    tex_proof_text = (
        "By compactness every open covering admits a finite subcover; hence the "
        "claim follows."
    )
    markdown = f"{statement_text}\n\n{ocr_proof}"
    extraction = build_test_extraction_stage_result(
        markdown,
        [
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(statement=statement_text, proof=ocr_proof)
                ],
            )
        ],
    )
    tex_owner = tex_statement(0, statement_text, display_number="1")
    structural = run_structural_reconciliation_stage(
        extraction,
        markdown_text=markdown,
        tex_result=tex_result(
            (tex_owner,),
            (tex_proof(0, tex_proof_text, owner_id=tex_owner.tex_id),),
        ),
    )
    assert structural.reconciliation.canonical_proof_decisions[0].origin == (
        "projected_tex"
    )

    geometry = run_geometry_enrichment_stage(
        structural,
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(1, markdown)]],
        ),
        config=StatementPipelineConfig().enrichment,
    )

    [published] = geometry.statements
    proof_start = markdown.index(ocr_proof)
    assert published["proof"] == tex_proof_text
    assert published["proof_markdown_start_offset"] == proof_start
    assert published["proof_markdown_end_offset"] == proof_start + len(ocr_proof)
    assert published["proof_location"]["text_locations"]


async def test_duplicate_proof_text_abstains_for_all_contending_owners() -> None:
    first = "Theorem 1. The first conclusion holds."
    second = "Theorem 2. The second conclusion holds."
    proof_text = "Proof. The shared derivation supplies all required identities."
    markdown = "\n\n".join([first, second, proof_text])

    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(
            markdown,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[
                        {
                            **_statement_payload(statement=first, proof=proof_text),
                            "author_label": "1",
                        },
                        {
                            **_statement_payload(statement=second, proof=proof_text),
                            "author_label": "2",
                        },
                    ],
                )
            ],
        ),
    )

    statements = result.to_payload()["resolved_statements"]["statements"]
    assert all(row["proof_markdown_start_offset"] is None for row in statements)


def test_geometry_stage_abstains_for_overlapping_trusted_proof_reservations(
    caplog: pytest.LogCaptureFixture,
) -> None:
    first = "The first conclusion has enough distinct words for exact reconciliation."
    second = "The second conclusion remains independently visible in the document."
    first_proof = (
        "The first authored argument follows from compactness and exact finiteness."
    )
    second_proof = (
        "The second authored argument follows from continuity and local boundedness."
    )
    markdown = "\n\n".join([first, first_proof, second, second_proof])
    extraction = build_test_extraction_stage_result(
        markdown,
        [
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(statement=first, proof=None),
                    _statement_payload(statement=second, proof=None),
                ],
            )
        ],
    )
    first_tex = tex_statement(0, first, display_number="1")
    second_tex = tex_statement(1, second, display_number="2")
    structural = run_structural_reconciliation_stage(
        extraction,
        markdown_text=markdown,
        tex_result=tex_result(
            (first_tex, second_tex),
            (
                tex_proof(0, first_proof, owner_id=first_tex.tex_id),
                tex_proof(1, second_proof, owner_id=second_tex.tex_id),
            ),
        ),
    )
    assert all(
        decision.origin == "ocr_from_tex"
        for decision in structural.reconciliation.canonical_proof_decisions
    )
    assert (
        structural.statement_source_scopes[0] is structural.statement_source_scopes[1]
    )

    # Reconciliation normally orders TeX proofs. This typed fixture models two
    # independently trusted upstream decisions that reserve the same OCR span.
    shared_start = markdown.index(first_proof)
    shared_end = shared_start + len(first_proof)
    reconciled_statements = tuple(
        {**statement, "proof": first_proof} for statement in structural.statements
    )
    canonical_proofs = tuple(
        replace(
            decision,
            location_method="exact_tokens",
            markdown_start_offset=shared_start,
            markdown_end_offset=shared_end,
        )
        for decision in structural.reconciliation.canonical_proof_decisions
    )
    reconciliation = replace(
        structural.reconciliation,
        statements=reconciled_statements,
        canonical_proof_decisions=canonical_proofs,
    )
    structural = replace(
        structural,
        reconciliation=reconciliation,
        statements=reconciled_statements,
    )

    with caplog.at_level("WARNING"):
        geometry = run_geometry_enrichment_stage(
            structural,
            markdown_text=markdown,
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text=markdown,
                ocr_blocks=[[_ocr_block(1, markdown)]],
            ),
            config=StatementPipelineConfig().enrichment,
        )

    assert geometry.proof_span_counts["unlocated"] == 2
    assert "Conflicting trusted proof reservations omitted" in caplog.text
    for statement in geometry.statements:
        assert statement["proof_markdown_start_offset"] is None
        assert statement["proof_markdown_end_offset"] is None
        assert statement["proof_pdf_regions"] == []
        assert statement["proof_line_regions"] == []
        assert statement["proof_location"]["text_locations"] == []


def test_geometry_stage_trusted_proof_supersedes_overlapping_carried_selection() -> (
    None
):
    trusted_statement = (
        "The trusted conclusion has enough distinct words for exact reconciliation."
    )
    carried_statement = (
        "The carried conclusion remains independently visible in the document."
    )
    trusted_proof = (
        "The shared compactness argument establishes every required local identity "
        "clearly."
    )
    carried_proof = (
        "compactness argument establishes every required local identity clearly and "
        "finally."
    )
    proof_surface = (
        "The shared compactness argument establishes every required local identity "
        "clearly and finally."
    )
    markdown = "\n\n".join([trusted_statement, carried_statement, proof_surface])
    extraction = build_test_extraction_stage_result(
        markdown,
        [
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(statement=trusted_statement, proof=None),
                    _statement_payload(
                        statement=carried_statement,
                        proof=carried_proof,
                    ),
                ],
            )
        ],
    )
    trusted_tex = tex_statement(0, trusted_statement, display_number="1")
    structural = run_structural_reconciliation_stage(
        extraction,
        markdown_text=markdown,
        tex_result=tex_result(
            (trusted_tex,),
            (tex_proof(0, trusted_proof, owner_id=trusted_tex.tex_id),),
        ),
    )
    trusted_decision, carried_decision = (
        structural.reconciliation.canonical_proof_decisions
    )
    assert trusted_decision.origin == "ocr_from_tex"
    assert carried_decision.origin == "retained_llm"
    carried_location = structural.statement_location_results[1]
    assert carried_location.proof_decision is not None
    assert carried_location.proof_decision.selected_candidate is not None
    assert (
        structural.statement_source_scopes[0] is structural.statement_source_scopes[1]
    )

    geometry = run_geometry_enrichment_stage(
        structural,
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(1, markdown)]],
        ),
        config=StatementPipelineConfig().enrichment,
    )

    trusted, carried = geometry.statements
    assert (
        trusted["proof_markdown_start_offset"],
        trusted["proof_markdown_end_offset"],
    ) == (
        trusted_decision.markdown_start_offset,
        trusted_decision.markdown_end_offset,
    )
    assert trusted["proof_pdf_regions"]
    assert trusted["proof_location"]["text_locations"]
    assert carried["proof_markdown_start_offset"] is None
    assert carried["proof_markdown_end_offset"] is None
    assert carried["proof_pdf_regions"] == []
    assert carried["proof_line_regions"] == []
    assert carried["proof_location"]["text_locations"] == []
    assert geometry.proof_span_counts["following"] == 1
    assert geometry.proof_span_counts["unlocated"] == 1


async def test_proof_heading_does_not_resolve_shared_text_contention() -> None:
    first = "Theorem 1. The first conclusion holds."
    second = "Theorem 2. The second conclusion holds."
    proof_heading = "# Proof of Theorem 2"
    proof_text = "The shared derivation supplies all required identities."
    markdown = "\n\n".join([first, second, proof_heading, proof_text])

    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(
            markdown,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[
                        {
                            **_statement_payload(statement=first, proof=proof_text),
                            "author_label": "1",
                        },
                        {
                            **_statement_payload(statement=second, proof=proof_text),
                            "author_label": "2",
                        },
                    ],
                )
            ],
        ),
    )

    statements = result.to_payload()["resolved_statements"]["statements"]
    assert statements[0]["proof_markdown_start_offset"] is None
    assert statements[1]["proof_markdown_start_offset"] is None
    assert statements[1]["proof_markdown_end_offset"] is None


def test_unique_following_proof_before_next_statement_remains_owned() -> None:
    first = "The first conclusion holds."
    proof_text = "The following derivation supplies all required identities."
    second = "The second conclusion holds."
    markdown = "\n\n".join([f"Theorem 1 {first}", proof_text, f"Theorem 2 {second}"])

    located = locate_standalone_proof_span(
        source_scope=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, first),
    )

    assert located.document_span == (
        markdown.index(proof_text),
        markdown.index(proof_text) + len(proof_text),
    )


def test_proof_location_reuses_shared_prepared_scope_and_query() -> None:
    proof_text = "The local derivation supplies all required identities."
    statement_text = "The conclusion holds."
    markdown = "\n\n".join([proof_text, f"Theorem 2 {statement_text}"])
    part = _proof_location_part(markdown)
    context = PreparedStatementSearchContext()
    scope = prepare_statement_search_scope(
        context,
        document_markdown=markdown,
        source_scope=part,
    )
    query = context.prepare_query(proof_text)

    locations = [
        locate_standalone_proof_span(
            source_scope=part,
            document_markdown=markdown,
            proof_text=proof_text,
            statement_span=_exact_span(markdown, statement_text),
            search_context=context,
            prepared_scope=scope,
        )
        for _ in range(2)
    ]

    assert all(location.document_span == (0, len(proof_text)) for location in locations)
    assert (
        prepare_statement_search_scope(
            context,
            document_markdown=markdown,
            source_scope=part,
        )
        is scope
    )
    assert context.prepare_query(proof_text) is query


async def test_statement_pipeline_sets_empty_proof_metadata_without_proof() -> None:
    statement_text = "Lemma 1. Every finite group has an identity."
    markdown = "\n\n".join(["# Section", statement_text])
    ocr_blocks = [[_ocr_block(1, statement_text)]]

    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(
            markdown,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[_statement_payload(statement=statement_text, proof=None)],
                )
            ],
        ),
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []
    assert statement["proof_line_regions"] == []
    assert "source_chunk" not in statement
    assert "source_offsets" not in statement
    assert "proof_source_offsets" not in statement


async def test_statement_pipeline_leaves_unalignable_proof_metadata_empty() -> None:
    statement_text = "Proposition 1. Every idempotent map fixes its image."
    proof_text = "Proof. This proof was summarized and cannot be aligned."
    markdown = "\n\n".join(["# Section", statement_text, "A different proof is here."])
    ocr_blocks = [[_ocr_block(1, statement_text)]]

    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(
            markdown,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[
                        _statement_payload(
                            statement=statement_text,
                            proof=proof_text,
                            statement_type="Proposition",
                        )
                    ],
                )
            ],
        ),
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == markdown.index(statement_text)
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []
    assert statement["proof_line_regions"] == []
    assert "source_chunk" not in statement
    assert "source_offsets" not in statement
    assert "proof_source_offsets" not in statement


async def test_statement_pipeline_does_not_fallback_to_ocr_for_part_scoped_proof_miss() -> (
    None
):
    statement_text = "Proposition 2. Every projection is idempotent."
    proof_text = "Proof. Applying the projection twice gives the same result."
    markdown = "\n\n".join(["# Section", statement_text])
    ocr_blocks = [
        [
            _ocr_block(1, statement_text, bbox_2d=[10, 10, 200, 30]),
            _ocr_block(2, proof_text, bbox_2d=[10, 40, 200, 60]),
        ]
    ]

    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(
            enrichment=EnrichmentConfig(highlight_max_block_span=1)
        ),
        extraction=build_test_extraction_stage_result(
            markdown,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[
                        _statement_payload(
                            statement=statement_text,
                            proof=proof_text,
                            statement_type="Proposition",
                        )
                    ],
                )
            ],
        ),
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []
    assert statement["proof_line_regions"] == []
    assert "source_chunk" not in statement
    assert "source_offsets" not in statement
    assert "proof_source_offsets" not in statement


async def test_statement_pipeline_resolves_proof_line_regions_separately() -> None:
    statement_text = "Theorem 1. The operator is bounded."
    proof_text = "Proof. Apply the uniform boundedness principle."
    markdown = "\n".join([statement_text, proof_text])
    pdf_bytes = _build_pdf([statement_text, proof_text])
    line_index = build_pdf_line_index(pdf_bytes)
    statement_line, proof_line = line_index.lines
    ocr_blocks = [
        [
            _ocr_block(
                1,
                statement_text,
                bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                    line_index,
                    statement_line.bbox_2d,
                    page_index=statement_line.page_index,
                ),
            ),
            _ocr_block(
                2,
                proof_text,
                bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                    line_index,
                    proof_line.bbox_2d,
                    page_index=proof_line.page_index,
                ),
            ),
        ]
    ]

    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(pdf_bytes),
        ),
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(
            markdown,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[
                        _statement_payload(statement=statement_text, proof=proof_text)
                    ],
                )
            ],
        ),
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert [
        region["global_line_index"] for region in statement["proof_line_regions"]
    ] == [1]
    [statement_geometry] = statement["statement_location"]["geometry_slices"]
    [proof_geometry] = statement["proof_location"]["geometry_slices"]
    assert [
        region["global_line_index"] for region in statement_geometry["line_regions"]
    ] == [0]
    assert [
        region["global_line_index"] for region in proof_geometry["line_regions"]
    ] == [1]
