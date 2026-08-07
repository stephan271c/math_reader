from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

import doc_processing.extraction.region_enrichment as region_enrichment_module
from doc_processing.extraction.contracts import StatementPipelineConfig
from doc_processing.extraction.statement_pipeline import (
    StatementPipelineResult,
    run_post_extraction_pipeline_async,
)
from doc_processing.reconciliation import ReconciliationPolicy
from doc_processing.tex_source.contracts import (
    AuxCompilationResult,
    AuxLabelMappingEvidence,
)
from doc_processing.tex_source.extraction import extract_tex_directory
from tests.doc_processing.extraction.statement_pipeline_scenarios import (
    _normalized_payload,
    _ocr_block,
    _pdf_backed_layout_context,
    _statement_payload,
    build_test_extraction_stage_result,
)


async def test_statement_pipeline_attaches_used_by_links_from_resolved_references() -> (
    None
):
    markdown = "\n\n".join(
        [
            "# Section",
            "Lemma 1. Every compact space is bounded.",
            "Lemma 1. Every compact Hausdorff space is normal.",
            "Lemma 3. Every finite cover has a subcover.",
            "Theorem 2. By Lemma 1, the claim follows.",
        ]
    )
    extraction_payloads = [
        _normalized_payload(
            source_file="chunk_001.md",
            response=[
                {
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "inferred": False,
                    "statement": "Lemma 1. Every compact space is bounded.",
                    "proof": None,
                    "references": [],
                    "equations": [],
                },
                {
                    "type": "Theorem",
                    "author_label": "2",
                    "system_number": "2",
                    "inferred": False,
                    "statement": "Theorem 2. By Lemma 1, the claim follows.",
                    "proof": None,
                    "references": [
                        {
                            "raw": "Lemma 1",
                            "kind": "absolute",
                            "citation": None,
                            "target": "1",
                        },
                        {
                            "raw": "Lemma 3",
                            "kind": "absolute",
                            "citation": None,
                            "target": "3",
                        },
                        {
                            "raw": "Lemma 99",
                            "kind": "absolute",
                            "citation": None,
                            "target": "99",
                        },
                        {
                            "raw": "Injected out-of-range",
                            "kind": "semantic",
                            "citation": None,
                            "target": None,
                        },
                    ],
                    "equations": [],
                },
                {
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1b",
                    "inferred": False,
                    "statement": "Lemma 1. Every compact Hausdorff space is normal.",
                    "proof": None,
                    "references": [],
                    "equations": [],
                },
                {
                    "type": "Lemma",
                    "author_label": "3",
                    "system_number": "3",
                    "inferred": False,
                    "statement": "Lemma 3. Every finite cover has a subcover.",
                    "proof": None,
                    "references": [],
                    "equations": [],
                },
            ],
        )
    ]

    ocr_blocks = [[_ocr_block(1, markdown)]]
    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(markdown, extraction_payloads),
    )

    payload = result.to_payload()
    statements = payload["resolved_statements"]["statements"]
    lemma_one, theorem, duplicate_lemma_one, lemma_three = statements

    assert lemma_one["used_by"] == [
        {
            "statement_index": 1,
            "references": [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "resolved_type": "Lemma",
                    "resolution_method": "duplicate_direction_tiebreak",
                }
            ],
        }
    ]
    assert duplicate_lemma_one["used_by"] == []
    assert theorem["used_by"] == []
    assert lemma_three["used_by"] == [
        {
            "statement_index": 1,
            "references": [
                {
                    "raw": "Lemma 3",
                    "kind": "absolute",
                    "resolved_type": "Lemma",
                    "resolution_method": "exact_unique_author_label",
                }
            ],
        }
    ]
    assert [ref["raw"] for ref in theorem["references"]] == [
        "Lemma 1",
        "Lemma 3",
        "Lemma 99",
        "Injected out-of-range",
    ]
    assert theorem["references"][0]["resolution_method"] == (
        "duplicate_direction_tiebreak"
    )
    assert theorem["references"][1]["resolved_index"] == 3
    assert theorem["references"][2]["resolution_method"] == "not_found"


async def test_statement_pipeline_keeps_resolved_references_and_regions() -> None:
    lemma_text = "Lemma 1. Every metric space is Hausdorff."
    theorem_text = "Theorem 2. By Lemma 1, the result follows."
    markdown = "\n\n".join(["# Section", lemma_text, theorem_text])
    extraction_payloads = [
        _normalized_payload(
            source_file="chunk_001.md",
            response=[
                {
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "inferred": False,
                    "statement": lemma_text,
                    "proof": None,
                    "references": [],
                    "equations": [],
                },
                {
                    "type": "Theorem",
                    "author_label": "2",
                    "system_number": "2",
                    "inferred": False,
                    "statement": theorem_text,
                    "proof": None,
                    "references": [
                        {
                            "raw": "Lemma 1",
                            "kind": "absolute",
                            "citation": None,
                            "target": "1",
                        }
                    ],
                    "equations": [],
                },
            ],
        )
    ]

    ocr_blocks = [
        [
            _ocr_block(1, lemma_text, bbox_2d=[10, 10, 200, 30]),
            _ocr_block(2, theorem_text, bbox_2d=[10, 40, 200, 60]),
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
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(markdown, extraction_payloads),
    )

    payload = result.to_payload()
    lemma, theorem = payload["resolved_statements"]["statements"]
    ref = theorem["references"][0]

    assert ref["resolved_index"] == 0
    assert ref["resolution_method"] == "exact_unique_author_label"
    assert "resolution_confidence" not in ref
    assert lemma["used_by"] == [
        {
            "statement_index": 1,
            "references": [
                {
                    "raw": "Lemma 1",
                    "kind": "absolute",
                    "resolved_type": "Lemma",
                    "resolution_method": "exact_unique_author_label",
                }
            ],
        }
    ]
    assert theorem["pdf_regions"]
    assert theorem["line_regions"] == []
    assert theorem["markdown_start_offset"] == markdown.index(theorem_text)
    assert theorem["markdown_end_offset"] == markdown.index(theorem_text) + len(
        theorem_text
    )
    for statement in (lemma, theorem):
        assert "part_file" not in statement
        assert "part_statement_index" not in statement
        assert "source_chunk" not in statement
        assert "source_offsets" not in statement
        assert "proof_source_offsets" not in statement


async def test_statement_pipeline_keeps_reference_when_both_rows_are_unlocated() -> (
    None
):
    markdown = "Unrelated OCR content without either extracted statement."
    target = _statement_payload(
        statement="Lemma 4.2. The semantic target is absent from OCR.",
        statement_type="Lemma",
    )
    target.update(author_label="4.2", system_number="4.2")
    source = _statement_payload(
        statement="Theorem 4.5. The semantic source is absent from OCR.",
        statement_type="Theorem",
    )
    source.update(
        author_label="4.5",
        system_number="4.5",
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
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(1, markdown)]],
        ),
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(
            markdown,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[target, source],
                )
            ],
        ),
    )

    published_target, published_source = result.to_payload()["resolved_statements"][
        "statements"
    ]
    assert published_target["markdown_start_offset"] is None
    assert published_source["markdown_start_offset"] is None
    assert published_source["references"][0]["resolved_index"] == 0
    assert published_target["used_by"][0]["statement_index"] == 1


async def test_post_extraction_pipeline_forwards_layout_context_for_regions() -> None:
    statement_text = "Theorem 1. Every compact metric space is bounded."
    markdown = "\n\n".join(["# Section", statement_text])
    ocr_blocks = [[_ocr_block(1, statement_text, bbox_2d=[10, 10, 200, 30])]]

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
    statements = payload["resolved_statements"]["statements"]
    assert len(statements) == 1

    statement = statements[0]
    statement_start = markdown.index(statement_text)
    assert statement["statement"] == statement_text
    assert statement["markdown_start_offset"] == statement_start
    assert statement["markdown_end_offset"] == statement_start + len(statement_text)
    assert statement["pdf_regions"]
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []


async def test_statement_pipeline_does_not_mutate_extraction_stage_result() -> None:
    lemma_text = "Lemma 1. Every vector space has a zero vector."
    theorem_text = "Theorem 2. By Lemma 1, the claim follows."
    markdown = "\n\n".join([lemma_text, theorem_text])
    extraction_payloads = [
        _normalized_payload(
            source_file="chunk_001.md",
            response=[
                {
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "inferred": False,
                    "statement": lemma_text,
                    "proof": None,
                    "references": [],
                    "equations": [],
                },
                {
                    "type": "Theorem",
                    "author_label": "2",
                    "system_number": "2",
                    "inferred": False,
                    "statement": theorem_text,
                    "proof": None,
                    "references": [
                        {
                            "raw": "Lemma 1",
                            "kind": "absolute",
                            "citation": None,
                            "target": "1",
                        }
                    ],
                    "equations": [],
                },
            ],
        )
    ]
    extraction = build_test_extraction_stage_result(markdown, extraction_payloads)
    original_extraction = deepcopy(extraction)

    ocr_blocks = [[_ocr_block(1, markdown)]]
    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=ocr_blocks,
        ),
        config=StatementPipelineConfig(),
        extraction=extraction,
    )

    assert extraction == original_extraction
    payload = result.to_payload()
    resolved_theorem = payload["resolved_statements"]["statements"][1]
    assert resolved_theorem["references"][0]["resolved_index"] == 0
    assert "pdf_regions" in resolved_theorem
    assert "programmatic_references" not in resolved_theorem
    assert "reference_audit" not in resolved_theorem


async def test_statement_pipeline_abstains_from_repeated_proof_in_same_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement_text = "Theorem 1. Every compact group is bounded."
    proof_text = "Proof. Choose any compatible metric and take its diameter."
    markdown = "\n\n".join(["# Section", proof_text, statement_text, proof_text])

    ocr_blocks = [
        [
            _ocr_block(0, proof_text, bbox_2d=[10, 0, 200, 8]),
            _ocr_block(1, statement_text, bbox_2d=[10, 10, 200, 30]),
            _ocr_block(2, proof_text, bbox_2d=[10, 40, 200, 60]),
        ]
    ]
    location_batch_calls = 0
    original_locate_rows = region_enrichment_module.locate_statement_rows_joint

    def counting_locate_rows(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal location_batch_calls
        location_batch_calls += 1
        return original_locate_rows(*args, **kwargs)

    monkeypatch.setattr(
        region_enrichment_module,
        "locate_statement_rows_joint",
        counting_locate_rows,
    )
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
                        _statement_payload(statement=statement_text, proof=proof_text)
                    ],
                )
            ],
        ),
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]
    statement_start = markdown.index(statement_text)
    assert statement["markdown_start_offset"] == statement_start
    assert statement["markdown_end_offset"] == statement_start + len(statement_text)
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["pdf_regions"]
    assert statement["proof_pdf_regions"] == []
    assert location_batch_calls == 1
    assert "source_chunk" not in statement
    assert "source_offsets" not in statement
    assert "proof_source_offsets" not in statement


async def test_statement_pipeline_accepts_at_most_one_tex_proof_per_owner(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem{theorem}{Theorem}"
        r"\begin{document}"
        r"\begin{theorem}\label{main}Every compact group is bounded.\end{theorem}"
        r"\begin{proof}[Proof of Theorem~\ref{main}]First complete proof.\end{proof}"
        r"\begin{proof}[Proof of Theorem~\ref{main}]Second complete proof.\end{proof}"
        r"\end{document}",
        encoding="utf-8",
    )
    tex_result = extract_tex_directory(tmp_path)
    owner = tex_result.statements[0]
    first_proof, second_proof = tex_result.proof_candidates
    markdown = f"{owner.raw_tex}\n{first_proof.raw_tex}\n{second_proof.raw_tex}"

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
                    response=[_statement_payload(statement=owner.raw_tex, proof=None)],
                )
            ],
        ),
        tex_result=tex_result,
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]
    proof_counts = payload["resolved_statements"]["summary"]["reconciliation"][
        "proof_admission_counts"
    ]
    assert isinstance(result, StatementPipelineResult)
    assert (
        result.reconciliation_summary.to_payload()
        == payload["resolved_statements"]["summary"]["reconciliation"]
    )
    assert statement["proof"] is None
    assert proof_counts["usable"] == 0
    assert proof_counts["by_reason"]["projection_not_exact"] == 2


async def test_statement_pipeline_matches_aux_rendered_reference_body(
    tmp_path: Path,
) -> None:
    (tmp_path / "paper.tex").write_text(
        r"""
\documentclass{article}
\newtheorem{lemma}{Lemma}
\newtheorem{theorem}{Theorem}
\begin{document}
\begin{lemma}\label{[lemma]}The auxiliary lemma.\end{lemma}
\begin{theorem}\label{owner}By Lemma~\ref{[lemma]}, the conclusion follows.\end{theorem}
\end{document}
""",
        encoding="utf-8",
    )

    def compile_aux(_source_root: Path) -> AuxCompilationResult:
        evidence = {
            label: AuxLabelMappingEvidence(
                source_label=label,
                display_number=number,
                origin="fresh_success",
                aux_file="paper.aux",
                compile_target="paper.tex",
                engine="fixture",
                attempt_ordinal=1,
            )
            for label, number in {"[lemma]": "4.2", "owner": "4.3"}.items()
        }
        return AuxCompilationResult(
            status="available",
            attempt_count=1,
            engine="fixture",
            label_to_display_number={"[lemma]": "4.2", "owner": "4.3"},
            label_mapping_evidence=evidence,
        )

    tex_result = extract_tex_directory(tmp_path, aux_compiler=compile_aux)
    raw_statements = tuple(statement.raw_tex for statement in tex_result.statements)
    rendered = "By Lemma 4.2, the conclusion follows."
    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=rendered,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=rendered,
            ocr_blocks=[[_ocr_block(0, rendered)]],
        ),
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(
            rendered,
            [
                _normalized_payload(
                    source_file="chunk_001.md",
                    response=[
                        {
                            **_statement_payload(statement=rendered),
                            "author_label": "4.3",
                        }
                    ],
                )
            ],
        ),
        tex_result=tex_result,
    )

    payload = result.to_payload()
    summary = payload["resolved_statements"]["summary"]["reconciliation"]
    assert summary["statement_pair_counts"]["paired"] == 1
    assert any(
        statement["statement"] == rendered
        for statement in payload["resolved_statements"]["statements"]
    )
    assert (
        tuple(statement.raw_tex for statement in tex_result.statements)
        == raw_statements
    )


async def test_visible_proof_heading_alone_does_not_attach_or_publish_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixture_root = Path(__file__).parents[2] / "fixtures"
    fixture = json.loads(
        (
            fixture_root / "reconciliation" / "synthetic_proof_ownership_theorem3.json"
        ).read_text(encoding="utf-8")
    )
    tex_result = extract_tex_directory(
        fixture_root / "research_statement_compatibility" / "proof-ownership" / "source"
    )
    markdown = fixture["markdown"]

    location_batch_calls = 0
    original_locate_rows = region_enrichment_module.locate_statement_rows_joint

    def counting_locate_rows(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal location_batch_calls
        location_batch_calls += 1
        return original_locate_rows(*args, **kwargs)

    monkeypatch.setattr(
        region_enrichment_module,
        "locate_statement_rows_joint",
        counting_locate_rows,
    )

    result = await run_post_extraction_pipeline_async(
        document_id="synthetic-proof-ownership",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="synthetic-proof-ownership",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=StatementPipelineConfig(),
        extraction=build_test_extraction_stage_result(
            markdown,
            [
                _normalized_payload(
                    source_file="synthetic-proof-page-4.json",
                    response=[fixture["extraction_statement"]],
                )
            ],
        ),
        tex_result=tex_result,
        reconciliation_policy=ReconciliationPolicy(),
    )

    payload = result.to_payload()
    statements = payload["resolved_statements"]["statements"]
    target = next(
        statement
        for statement in statements
        if statement["statement"] == fixture["extraction_statement"]["statement"]
    )
    assert target["proof"] is None
    assert target["proof_markdown_start_offset"] is None
    assert target["proof_markdown_end_offset"] is None
    assert target["proof_pdf_regions"] == []
    assert location_batch_calls == 1


async def test_unresolved_visible_proof_reference_abstains_with_wrong_ocr_heading(
    tmp_path: Path,
) -> None:
    owner_body = "Every violet token has one compact mirror property."
    proof_body = (
        "First observe that independent compactness supplies the complete "
        "exact owner proof."
    )
    (tmp_path / "paper.tex").write_text(
        r"\documentclass{article}"
        r"\newtheorem{theorem}{Theorem}"
        r"\begin{document}"
        rf"\begin{{theorem}}\label{{owner}}{owner_body}\end{{theorem}}"
        rf"Detached source prose."
        rf"\begin{{proof}}[Proof of Theorem~\ref{{owner}}]"
        rf"{proof_body}\end{{proof}}"
        r"\end{document}",
        encoding="utf-8",
    )
    tex_result = extract_tex_directory(tmp_path)
    owner = tex_result.statements[0]
    proof = tex_result.proof_candidates[0]
    ocr_proof = f"Proof of Theorem 999. {proof_body}"
    markdown = f"{owner.raw_tex}\n{ocr_proof}"

    result = await run_post_extraction_pipeline_async(
        document_id="exact-proof-owner",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="exact-proof-owner",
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
                        _statement_payload(
                            statement=owner.raw_tex,
                            proof=proof_body,
                        )
                    ],
                )
            ],
        ),
        tex_result=tex_result,
    )

    payload = result.to_payload()
    statement = payload["resolved_statements"]["statements"][0]
    reconciliation = payload["resolved_statements"]["summary"]["reconciliation"]
    proof_counts = reconciliation["proof_admission_counts"]
    assert proof.ownership.method == "exact_source_label"
    assert proof_counts["usable"] == 0
    assert proof_counts["by_reason"]["projection_not_exact"] == 1
    assert reconciliation["canonical_proof_counts"]["by_origin"] == {"retained_llm": 1}
    assert statement["proof"] == proof_body
