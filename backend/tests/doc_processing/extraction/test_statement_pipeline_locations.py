from __future__ import annotations

from pathlib import Path

import pytest

import doc_processing.extraction.region_enrichment as region_enrichment_module
import doc_processing.extraction.statement_spans as statement_spans_module
from doc_processing.extraction.chunks import build_markdown_chunks
from doc_processing.extraction.contracts import (
    EnrichmentConfig,
    StatementPipelineConfig,
)
from doc_processing.extraction.extraction_runner import ExtractionPart
from doc_processing.extraction.region_enrichment import _attach_statement_regions
from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
    StatementSearchPreparationCounters,
)
from doc_processing.extraction.statement_pipeline import run_statement_pipeline_async
from doc_processing.extraction.statement_location import (
    StatementLocationRequest,
    locate_statement_rows_joint,
)
from doc_processing.extraction.statement_spans import (
    LocatedSpan,
    _exact_suffix_anchor_candidates,
    _NextStatementBoundary,
    _partial_statement_recovery_window,
    locate_proof_span,
    locate_proof_span_from_occurrences,
)
from doc_processing.layout.document_layout import build_document_layout_context
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index
from doc_processing.reconciliation import ReconciliationPolicy
from doc_processing.tex_source.extraction import extract_tex_directory
from tests.doc_processing.extraction.statement_pipeline_scenarios import (
    _build_pdf,
    _build_pdf_pages,
    _normalized_payload,
    _ocr_1000_bbox_from_pdf_bbox,
    _ocr_block,
    _ocr_blocks_from_lines,
    _pdf_backed_layout_context,
    _statement_payload,
)


def _proof_location_part(markdown: str) -> ExtractionPart:
    return ExtractionPart(
        part_name="chunk_001.json",
        source_chunk_id="chunk_001",
        source_text=markdown,
        source_start=0,
        source_end=len(markdown),
        payload=_normalized_payload(source_file="chunk_001.md", response=[]),
    )


def _exact_span(markdown: str, text: str) -> LocatedSpan:
    start = markdown.index(text)
    return LocatedSpan(
        source_span=(start, start + len(text)),
        document_span=(start, start + len(text)),
        location_method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
    )


async def test_statement_pipeline_continues_when_statement_text_is_in_another_chunk() -> (
    None
):
    first_statement = "Lemma 1. The first chunk stays here."
    second_statement = "Theorem 2. This text belongs only to the second chunk."
    markdown = "\n\n".join(["# First", first_statement, "# Second", second_statement])
    chunk_limit = 70
    chunks = build_markdown_chunks(markdown, limit=chunk_limit)
    assert len(chunks) == 2
    assert second_statement not in chunks[0].source_text
    assert second_statement in chunks[1].source_text

    ocr_blocks = [[_ocr_block(1, markdown)]]
    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(extraction_chunk_limit=chunk_limit),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[_statement_payload(statement=second_statement)],
            ),
            _normalized_payload(source_file="chunk_002.md", response=[]),
        ],
    )

    [statement] = result.to_payload()["resolved_statements"]["statements"]
    assert statement["statement"] == second_statement
    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None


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
    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(extraction_chunk_limit=chunk_limit),
        extraction_payloads=[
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
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["references"] == []
    assert payload["enrichment"]["proof_span_counts"]["cross_part_mismatch"] == 1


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
    result = await run_statement_pipeline_async(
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
        extraction_payloads=[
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
    assert statement["proof_location"]["located_span"]["anomalies"] == []


@pytest.mark.parametrize(
    ("proof_text", "markdown", "expected_anomaly"),
    [
        (
            "The local derivation supplies all required identities.",
            "The local derivation supplies all required identities.\n\n"
            "The local derivation supplies all required identities.\n\n"
            "Theorem 2 The conclusion holds.",
            "proof_preceding_ambiguous",
        ),
        (
            "Proof.",
            "Proof.\n\nTheorem 2 The conclusion holds.",
            "proof_preceding_generic",
        ),
        (
            "The local derivation supplies all required identities.",
            "The local derivation supplies all required identities."
            + ("x" * 300)
            + "Theorem 2 The conclusion holds.",
            "proof_preceding_remote",
        ),
    ],
)
def test_preceding_proof_location_abstains_on_weak_evidence(
    proof_text: str,
    markdown: str,
    expected_anomaly: str,
) -> None:
    statement_text = "The conclusion holds."

    located = locate_proof_span(
        extraction_part=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
    )

    assert located.document_span is None
    assert expected_anomaly in located.anomalies


def test_preceding_proof_does_not_cross_previous_statement_boundary() -> None:
    proof_text = "The local derivation supplies all required identities."
    previous = "Lemma 1 The earlier statement holds."
    statement_text = "The conclusion holds."
    markdown = "\n\n".join([proof_text, previous, f"Theorem 2 {statement_text}"])
    previous_end = markdown.index(previous) + len(previous)

    located = locate_proof_span(
        extraction_part=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
        preceding_statement_end=previous_end,
    )

    assert located.document_span is None
    assert located.anomalies == ("proof_preceding_intervening_statement",)


def test_multiple_following_proof_occurrences_abstain() -> None:
    statement_text = "The conclusion holds."
    proof_text = "The following derivation supplies all required identities."
    markdown = "\n\n".join([f"Theorem 2 {statement_text}", proof_text, proof_text])

    located = locate_proof_span(
        extraction_part=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
    )

    assert located.document_span is None
    assert located.tie_count == 2
    assert located.anomalies == ("proof_following_ambiguous",)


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
    direct = locate_proof_span(
        extraction_part=part,
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
        prepared_scope=scope,
    )
    starts = tuple(
        index
        for index in range(len(markdown))
        if markdown.startswith(proof_text, index)
    )
    carried = locate_proof_span_from_occurrences(
        prepared_scope=scope,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
        occurrence_spans=tuple((start, start + len(proof_text)) for start in starts),
        global_occurrence_count=len(starts),
    )

    assert carried == direct
    assert direct.tie_count == 2
    assert direct.anomalies == ("proof_following_ambiguous",)


def test_wrapped_proof_profiles_canonicalize_to_one_attachable_occurrence() -> None:
    statement_text = "The conclusion holds."
    proof_text = "**Proof. The complete local argument works.**"
    markdown = f"Theorem 2 {statement_text}\n\n{proof_text}"

    located = locate_proof_span(
        extraction_part=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, statement_text),
    )

    proof_start = markdown.index(proof_text)
    assert located.document_span == (proof_start, proof_start + len(proof_text))
    assert located.tie_count == 1
    assert located.location_method == "exact_raw"


def test_geometry_preserves_empty_carried_proof_evidence_without_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement_text = "Theorem. Every compact metric space is complete."
    proof_text = "Proof. This extracted proof is absent from the OCR text."
    [carried] = locate_statement_rows_joint(
        [StatementLocationRequest(statement_text, None, proof_text)],
        document_markdown=statement_text,
    )
    assert carried.proof_occurrence_spans == ()
    statements = [_statement_payload(statement=statement_text, proof=proof_text)]
    statements[0]["index"] = 0
    calls = 0

    def counted_search(**kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return original_search(**kwargs)

    original_search = region_enrichment_module.locate_proof_span
    monkeypatch.setattr(
        region_enrichment_module,
        "locate_proof_span",
        counted_search,
    )
    _attach_statement_regions(
        statements,
        document_markdown=statement_text,
        statement_part_contexts={},
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=statement_text,
            ocr_blocks=[[_ocr_block(0, statement_text)]],
        ),
        config=EnrichmentConfig(highlight_max_block_span=1),
        carried_statement_locations={0: carried},
    )

    assert calls == 0
    assert statements[0]["proof_markdown_start_offset"] is None
    assert statements[0]["proof_markdown_end_offset"] is None


def test_following_proof_stops_at_next_statement() -> None:
    first = "The first conclusion holds."
    second = "The second conclusion holds."
    proof_text = "The following derivation supplies all required identities."
    markdown = "\n\n".join([f"Theorem 1 {first}", f"Theorem 2 {second}", proof_text])
    second_start = markdown.index(second)

    located = locate_proof_span(
        extraction_part=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, first),
        next_statement_start=second_start,
    )

    assert located.document_span is None
    assert located.anomalies == ("proof_following_intervening_statement",)


def test_unique_following_proof_before_next_statement_remains_owned() -> None:
    first = "The first conclusion holds."
    proof_text = "The following derivation supplies all required identities."
    second = "The second conclusion holds."
    markdown = "\n\n".join([f"Theorem 1 {first}", proof_text, f"Theorem 2 {second}"])

    located = locate_proof_span(
        extraction_part=_proof_location_part(markdown),
        document_markdown=markdown,
        proof_text=proof_text,
        statement_span=_exact_span(markdown, first),
        next_statement_start=markdown.index(second),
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
    counters = StatementSearchPreparationCounters()
    context = PreparedStatementSearchContext(counters=counters)

    locations = [
        locate_proof_span(
            extraction_part=part,
            document_markdown=markdown,
            proof_text=proof_text,
            statement_span=_exact_span(markdown, statement_text),
            search_context=context,
        )
        for _ in range(2)
    ]

    assert all(location.document_span == (0, len(proof_text)) for location in locations)
    assert counters.scope_preparations == 1
    assert counters.query_preparations == 1


async def test_statement_pipeline_does_not_recover_partial_statement_across_chunks() -> (
    None
):
    prefix_text = "Lemma 1. " + " ".join(f"alpha{idx}" for idx in range(1, 31))
    suffix_text = " ".join(f"omega{idx}" for idx in range(1, 21)) + "."
    statement_text = "\n".join([prefix_text, suffix_text])
    markdown_lines = ["# First", prefix_text, "# Second", suffix_text]
    markdown = "\n".join(markdown_lines)
    chunk_limit = 250
    chunks = build_markdown_chunks(markdown, limit=chunk_limit)
    assert len(chunks) == 2
    assert prefix_text in chunks[0].source_text
    assert suffix_text not in chunks[0].source_text
    assert suffix_text in chunks[1].source_text
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(extraction_chunk_limit=chunk_limit),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=None,
                        statement_type="Lemma",
                    )
                ],
            ),
            _normalized_payload(source_file="chunk_002.md", response=[]),
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert payload["enrichment"]["statement_span_counts"]["partial"] == 1
    assert statement["pdf_regions"]
    assert statement["line_regions"]
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }
    assert statement["statement_location"]["located_span"]["end"] <= chunks[0].end


async def test_statement_pipeline_sets_empty_proof_metadata_without_proof() -> None:
    statement_text = "Lemma 1. Every finite group has an identity."
    markdown = "\n\n".join(["# Section", statement_text])
    ocr_blocks = [[_ocr_block(1, statement_text)]]

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[_statement_payload(statement=statement_text, proof=None)],
            )
        ],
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

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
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

    result = await run_statement_pipeline_async(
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
        extraction_payloads=[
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


async def test_statement_pipeline_does_not_attach_proof_regions_from_before_statement() -> (
    None
):
    statement_text = "Proposition 3. Every retract preserves fixed points."
    proof_text = "Proof. The retraction identity gives the fixed point relation."
    markdown = "\n\n".join(["# Section", proof_text, statement_text])
    statements = [
        _statement_payload(
            statement=statement_text,
            proof=proof_text,
            statement_type="Proposition",
        )
    ]
    statements[0]["index"] = 0
    layout_context = _pdf_backed_layout_context(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks=[
            [
                _ocr_block(1, proof_text, bbox_2d=[10, 10, 200, 30]),
                _ocr_block(2, statement_text, bbox_2d=[10, 40, 200, 60]),
            ]
        ],
    )

    _attach_statement_regions(
        statements,
        document_markdown=markdown,
        statement_part_contexts={},
        layout_context=layout_context,
        config=EnrichmentConfig(highlight_max_block_span=1),
    )

    statement = statements[0]

    assert statement["markdown_start_offset"] == markdown.index(statement_text)
    assert statement["markdown_end_offset"] == markdown.index(statement_text) + len(
        statement_text
    )
    assert statement["pdf_regions"]
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []
    assert statement["proof_line_regions"] == []


async def test_recovered_canonical_statement_location_is_authoritative_for_regions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement_text = "Every compact group is bounded."
    heading = "Results"
    markdown = "\n".join([heading, statement_text])
    (tmp_path / "paper.tex").write_text(
        rf"\begin{{theorem}}{statement_text}\end{{theorem}}",
        encoding="utf-8",
    )
    tex_result = extract_tex_directory(tmp_path)
    source_pdf = _build_pdf([heading, statement_text])
    layout_context = build_document_layout_context(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks=_ocr_blocks_from_lines(
            page_lines=[[heading, statement_text]],
            source_pdf=source_pdf,
        ),
        pdf_line_index=build_pdf_line_index(source_pdf),
    )

    def reject_statement_relocation(
        requests: list[object], **_kwargs: object
    ) -> list[LocatedSpan]:
        if requests:
            raise AssertionError("region enrichment relocated a recovered statement")
        return []

    monkeypatch.setattr(
        region_enrichment_module,
        "locate_statement_spans_joint",
        reject_statement_relocation,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=layout_context,
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(source_file="chunk_001.md", response=[])
        ],
        tex_result=tex_result,
        reconciliation_policy=ReconciliationPolicy(automatic_recovery_enabled=True),
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]
    summary = payload["resolved_statements"]["summary"]["reconciliation"]
    statement_start = markdown.index(statement_text)

    assert summary["link_counts"]["unlinked"] == 1
    assert statement["statement_text_origin"] == "ocr"
    assert "body_repair" not in statement
    assert statement["markdown_start_offset"] == statement_start
    assert statement["markdown_end_offset"] == statement_start + len(statement_text)
    assert statement["pdf_regions"]
    assert [region["global_line_index"] for region in statement["line_regions"]] == [1]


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

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(pdf_bytes),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(statement=statement_text, proof=proof_text)
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert [
        region["global_line_index"] for region in statement["proof_line_regions"]
    ] == [1]


async def test_statement_pipeline_clears_offsets_for_partial_statement_match_with_untrusted_suffix() -> (
    None
):
    markdown_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
        "(1) If alpha is empty, then alpha is a unit.",
        "(2) If alpha is not empty, then there exist blocks.",
        "(i) First block condition holds.",
        "(ii) Second block condition closes the statement.",
        "Proof. The proof starts here.",
    ]
    statement_text = "\n".join(
        [
            markdown_lines[0],
            markdown_lines[1],
            "(2) If alpha is not empty, then exist blocks.",
            markdown_lines[3],
            markdown_lines[4],
        ]
    )
    proof_text = markdown_lines[5]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert payload["enrichment"]["statement_span_counts"]["mismatch"] == 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [
        0,
        1,
        2,
        3,
        4,
    ]
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }
    assert statement["statement_location"]["content_validation"]["classification"] == (
        "over_wide"
    )
    assert statement["proof"] == proof_text
    assert statement["proof_markdown_start_offset"] == markdown.index(proof_text)
    assert statement["proof_markdown_end_offset"] == len(markdown)
    assert statement["proof_pdf_regions"]
    assert [
        region["global_line_index"] for region in statement["proof_line_regions"]
    ] == [5]


async def test_statement_pipeline_recovers_prefix_fallback_with_latex_prime_drift() -> (
    None
):
    common_prefix = (
        "Definition 1.2. Let alpha beta gamma delta epsilon zeta eta theta iota "
        "kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi"
    )
    extracted_line = (
        common_prefix + r" and let \underline {{a}}^\prime define the filtered datum."
    )
    markdown_line = (
        common_prefix + r" and let \underline {{a}}^{\prime} define the filtered datum."
    )
    proof_text = "Proof. The proof starts here."
    markdown_lines = [markdown_line, proof_text]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=extracted_line,
                        proof=proof_text,
                        statement_type="Definition",
                    )
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == len(markdown_line)
    assert payload["enrichment"]["statement_span_counts"]["fuzzy"] == 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]


async def test_statement_pipeline_recovers_prefix_fallback_with_tolerant_suffix_drift() -> (
    None
):
    prefix_line = (
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega be "
        "fixed."
    )
    middle_line = (
        "Assume that every admissible object satisfies the bounded filtration "
        "condition and the comparison map is injective."
    )
    extracted_suffix = (
        "The projective dimension pdim closes this final condition with many "
        "stable trailing words."
    )
    markdown_suffix = (
        "The projective dimension p dim closes this final condition with many "
        "stable trailing words."
    )
    proof_text = "Proof. The proof starts here."
    statement_text = "\n".join([prefix_line, middle_line, extracted_suffix])
    markdown_lines = [prefix_line, middle_line, markdown_suffix, proof_text]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(proof_text) - 1
    assert payload["enrichment"]["statement_span_counts"]["fuzzy"] == 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [
        0,
        1,
        2,
    ]


async def test_statement_pipeline_tries_later_suffix_candidate_after_validation_failure() -> (
    None
):
    prefix_line = (
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega be "
        "fixed."
    )
    middle_line = (
        "Assume that every admissible object satisfies the bounded filtration "
        "condition and the comparison map is injective across all stable cases."
    )
    extracted_suffix = (
        "The projective dimension pdim closes this final condition with many "
        "stable trailing words."
    )
    markdown_suffix = (
        "The projective dimension p dim closes this final condition with many "
        "stable trailing words."
    )
    decoy_suffix = extracted_suffix
    proof_text = "Proof. The proof starts here."
    statement_text = "\n".join([prefix_line, middle_line, extracted_suffix])
    markdown_lines = [
        prefix_line,
        middle_line,
        markdown_suffix,
        decoy_suffix,
        proof_text,
    ]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(decoy_suffix) - 1
    assert payload["enrichment"]["statement_span_counts"]["fuzzy"] == 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [
        0,
        1,
        2,
    ]


async def test_statement_pipeline_accepts_compact_whitespace_display_math_drift() -> (
    None
):
    statement_text = (
        "Lemma 1. Let alpha be nonzero. \\[ x = y \\] Then alpha equals beta."
    )
    markdown_lines = [
        "Lemma 1. Let alpha be nonzero.",
        r"\[",
        "x = y",
        r"\]",
        "Then alpha equals beta.",
        "Proof. The proof starts here.",
    ]
    proof_text = markdown_lines[-1]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(proof_text) - 1
    assert payload["enrichment"]["statement_span_counts"]["compact_whitespace"] == 1


async def test_statement_pipeline_recovers_prefix_fallback_above_coverage_with_overlap() -> (
    None
):
    statement_tokens = [f"term{idx}" for idx in range(1, 31)]
    document_tokens = statement_tokens.copy()
    statement_tokens[24] = "alpha"
    document_tokens[24] = "\u03b1"
    statement_text = " ".join(statement_tokens)
    statement_line = " ".join(document_tokens)
    proof_text = "Proof. The proof starts here."
    markdown_lines = [statement_line, proof_text]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == len(statement_line)
    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert [
        region["global_line_index"] for region in statement["proof_line_regions"]
    ] == [1]


async def test_statement_pipeline_clears_prefix_only_offsets_without_suffix_anchor() -> (
    None
):
    prefix_line = (
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon phi be fixed."
    )
    missing_suffix = "Final suffix anchor is absent from OCR markdown."
    statement_text = "\n".join([prefix_line, missing_suffix])
    markdown_lines = [prefix_line, "Proof. The proof starts here."]
    proof_text = markdown_lines[1]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert payload["enrichment"]["statement_span_counts"]["partial"] == 1
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }
    assert statement["statement_location"]["located_span"]["end_evidence"] == (
        "proof_boundary"
    )
    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert statement["proof"] == proof_text
    assert statement["proof_markdown_start_offset"] == markdown.index(proof_text)
    assert statement["proof_markdown_end_offset"] == len(markdown)
    assert statement["proof_pdf_regions"]
    assert [
        region["global_line_index"] for region in statement["proof_line_regions"]
    ] == [1]


async def test_statement_pipeline_rejects_far_away_tolerant_suffix_anchor() -> None:
    prefix_line = (
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega be "
        "fixed."
    )
    extracted_suffix = (
        "The projective dimension pdim closes this final condition with many "
        "stable trailing words."
    )
    markdown_suffix = (
        "The projective dimension p dim closes this final condition with many "
        "stable trailing words."
    )
    statement_text = "\n".join(
        [
            prefix_line,
            "A short middle condition belongs to the extracted statement.",
            extracted_suffix,
        ]
    )
    far_filler = [
        f"Unrelated paragraph {idx} keeps the attractive suffix far away."
        for idx in range(1, 35)
    ]
    markdown_lines = [prefix_line, *far_filler, markdown_suffix]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines], page_height=900.0)
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=None,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert payload["enrichment"]["statement_span_counts"]["mismatch"] == 1
    assert statement["statement_location"]["content_validation"]["classification"] == (
        "mismatch"
    )
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }
    assert statement["statement_location"]["located_span"]["end"] < markdown.index(
        markdown_suffix
    )
    assert statement["line_regions"]


async def test_statement_pipeline_never_persists_tiny_prefix_for_long_statement() -> (
    None
):
    prefix_line = "Definition 1.2. Let mathcal E be a rank r bundle on X."
    long_tail = " ".join(f"condition{idx}" for idx in range(1, 230))
    statement_text = "\n\n".join(
        [
            prefix_line,
            "The following paragraphs are part of the definition.",
            long_tail,
        ]
    )
    markdown_lines = [prefix_line, "Proof. The proof starts here."]
    proof_text = markdown_lines[1]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Definition",
                    )
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert len(statement_text) > 1600
    assert len(prefix_line) < 80
    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert payload["enrichment"]["statement_span_counts"]["partial"] == 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }
    assert statement["statement_location"]["located_span"]["location_method"] == (
        "weak_interval"
    )


def test_exact_suffix_anchor_candidates_skip_non_extending_overlap_match() -> None:
    suffix = "taila tailb alpha tailc taild taile tailf tailg"
    document_markdown = f"{suffix} middle {suffix}"
    first_suffix_end = len(suffix)

    candidates = _exact_suffix_anchor_candidates(
        document_markdown=document_markdown,
        statement_text=suffix,
        search_start=0,
        search_end=len(document_markdown),
        min_anchor_end=first_suffix_end,
        expected_end=first_suffix_end,
    )

    assert candidates
    candidate = candidates[0]
    assert candidate.span == (
        document_markdown.index(suffix, first_suffix_end),
        len(document_markdown),
    )
    assert candidate.token_precision == 1.0
    assert candidate.token_recall == 1.0


def test_tolerant_suffix_candidate_limit_is_observable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        statement_spans_module,
        "_MAX_TOLERANT_SUFFIX_CANDIDATES",
        1,
    )
    statement = "alpha beta gamma delta epsilon zeta eta theta"
    document = f"{statement} {statement}"

    _candidates, truncated = statement_spans_module._tolerant_suffix_anchor_candidates(
        document_markdown=document,
        statement_text=statement,
        search_start=0,
        search_end=len(document),
        min_anchor_end=0,
        expected_end=len(statement),
    )

    assert truncated is True


def test_suffix_recovery_window_excludes_far_exact_suffix_candidate() -> None:
    prefix_line = "Lemma 1. " + " ".join(f"alpha{idx}" for idx in range(1, 31))
    middle_line = " ".join(f"beta{idx}" for idx in range(1, 21))
    suffix_line = " ".join(f"omega{idx}" for idx in range(1, 17))
    statement_text = "\n".join([prefix_line, middle_line, suffix_line])
    far_filler = [
        f"Unrelated paragraph {idx} keeps an exact suffix outside the search band."
        for idx in range(1, 45)
    ]
    document_markdown = "\n".join([prefix_line, *far_filler, suffix_line])

    recovery_window = _partial_statement_recovery_window(
        extraction_part=None,
        document_markdown=document_markdown,
        statement_text=statement_text,
        start=0,
        end=len(prefix_line),
        proof_start=None,
        next_statement_boundary=_NextStatementBoundary(
            has_later_statement=False,
            start=None,
        ),
    )

    assert recovery_window is not None
    assert document_markdown.index(suffix_line) > recovery_window.search_end
    assert (
        _exact_suffix_anchor_candidates(
            document_markdown=document_markdown,
            statement_text=statement_text,
            search_start=recovery_window.search_start,
            search_end=recovery_window.search_end,
            min_anchor_end=len(prefix_line),
            expected_end=recovery_window.expected_end,
        )
        == []
    )


async def test_statement_pipeline_marks_large_statement_extent_as_anomaly() -> None:
    markdown_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
        *[f"Filler condition {idx} occupies statement space." for idx in range(1, 11)],
        "Final suffix anchor closes the statement with enough trailing tokens.",
        "Proof. The proof starts here.",
    ]
    statement_text = "\n".join(
        [
            markdown_lines[0],
            "Filler condition 1 occupies summarized statement space.",
            *markdown_lines[2:-2],
            markdown_lines[-2],
        ]
    )
    proof_text = markdown_lines[-1]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines], y_starts=[36.0])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(proof_text) - 1
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": True,
    }
    assert statement["statement_location"]["located_span"]["location_method"] == (
        "aligned_two_sided"
    )
    assert statement["statement_location"]["located_span"]["anomalies"] == [
        "large_page_extent"
    ]
    assert len(statement["line_regions"]) == len(markdown_lines) - 1


async def test_statement_pipeline_allows_cross_page_infill_under_half_page() -> None:
    first_page_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
    ]
    second_page_lines = [
        "(1) If alpha is empty, then there exist units.",
        "Final suffix anchor closes the statement.",
        "Proof. The proof starts here.",
    ]
    page_lines = [first_page_lines, second_page_lines]
    statement_text = "\n".join(
        [
            first_page_lines[0],
            "(1) If alpha is empty, then exist units.",
            second_page_lines[1],
        ]
    )
    proof_text = second_page_lines[2]
    markdown = "\n".join([*first_page_lines, *second_page_lines])
    source_pdf = _build_pdf_pages(page_lines, y_starts=[330.0, 36.0])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=page_lines,
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(proof_text) - 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [
        0,
        1,
        2,
    ]


async def test_statement_pipeline_does_not_recover_past_next_statement_without_proof() -> (
    None
):
    markdown_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
        "Theorem 2. Every compact space has a finite subcover.",
        "Final suffix anchor closes the statement with enough trailing tokens.",
    ]
    statement_text = "\n".join(
        [
            markdown_lines[0],
            markdown_lines[2],
        ]
    )
    next_statement_text = markdown_lines[1]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=None,
                        statement_type="Lemma",
                    ),
                    _statement_payload(
                        statement=next_statement_text,
                        proof=None,
                        statement_type="Theorem",
                    ),
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert [region["global_line_index"] for region in statement["line_regions"]] == [0]
    assert statement["statement_location"]["located_span"]["end"] < markdown.index(
        next_statement_text
    )
    assert statement["statement_location"]["located_span"]["end_evidence"] == (
        "next_statement"
    )
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }


async def test_statement_pipeline_retains_location_when_next_statement_is_unlocated() -> (
    None
):
    markdown_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
        "Theorem 2. Every compact space has a finite subcover.",
        "Final suffix anchor closes the statement with enough trailing tokens.",
    ]
    statement_text = "\n".join(
        [
            markdown_lines[0],
            markdown_lines[2],
        ]
    )
    next_statement_text = "Corollary 2. Every compact space has a finite subcover."
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=None,
                        statement_type="Lemma",
                    ),
                    _statement_payload(
                        statement=next_statement_text,
                        proof=None,
                        statement_type="Corollary",
                    ),
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert [region["global_line_index"] for region in statement["line_regions"]] == [
        0,
        1,
        2,
    ]
    assert statement["statement_location"]["consumer_eligibility"] == {
        "best_effort_highlight": True,
        "canonical_offsets": False,
    }
    unlocated = payload["resolved_statements"]["statements"][1]
    assert unlocated["statement_location"]["located_span"]["location_method"] == (
        "unlocated"
    )


async def test_statement_pipeline_recovers_without_located_proof_before_next_statement() -> (
    None
):
    markdown_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
        "(1) If alpha is empty, then alpha is a unit.",
        "Final suffix anchor closes the statement with enough trailing tokens.",
        "Theorem 2. Every compact space has a finite subcover.",
    ]
    statement_text = "\n".join(
        [
            markdown_lines[0],
            "(1) If alpha is empty, then alpha is summarized.",
            markdown_lines[2],
        ]
    )
    next_statement_text = markdown_lines[3]
    markdown = "\n".join(markdown_lines)
    source_pdf = _build_pdf_pages([markdown_lines])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=[markdown_lines],
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof="Proof. This proof text is not present.",
                        statement_type="Lemma",
                    ),
                    _statement_payload(
                        statement=next_statement_text,
                        proof=None,
                        statement_type="Theorem",
                    ),
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] == 0
    assert statement["markdown_end_offset"] == markdown.index(next_statement_text) - 1
    assert [region["global_line_index"] for region in statement["line_regions"]] == [
        0,
        1,
        2,
    ]
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None


async def test_statement_pipeline_rejects_infill_across_blank_intermediate_page() -> (
    None
):
    first_page_lines = [
        "Lemma 1. Let alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi be a non-empty word.",
    ]
    blank_page_lines: list[str] = []
    third_page_lines = [
        "Final suffix anchor closes the statement with enough trailing tokens.",
        "Proof. The proof starts here.",
    ]
    page_lines = [first_page_lines, blank_page_lines, third_page_lines]
    statement_text = "\n".join(
        [
            first_page_lines[0],
            "An omitted condition is summarized here.",
            third_page_lines[0],
        ]
    )
    proof_text = third_page_lines[1]
    markdown = "\n".join([*first_page_lines, *blank_page_lines, *third_page_lines])
    source_pdf = _build_pdf_pages(page_lines, y_starts=[330.0, 36.0, 36.0])
    ocr_blocks = _ocr_blocks_from_lines(
        page_lines=page_lines,
        source_pdf=source_pdf,
    )

    result = await run_statement_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=build_document_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
            pdf_line_index=build_pdf_line_index(source_pdf),
        ),
        config=StatementPipelineConfig(),
        extraction_payloads=[
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(
                        statement=statement_text,
                        proof=proof_text,
                        statement_type="Lemma",
                    )
                ],
            )
        ],
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]

    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []
