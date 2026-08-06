from __future__ import annotations

from dataclasses import replace

import pytest

import doc_processing.extraction.location_evidence as location_evidence_module
import doc_processing.extraction.region_enrichment as region_enrichment_module
import doc_processing.extraction.statement_location as statement_location_module
import doc_processing.extraction.statement_spans as statement_spans_module
import doc_processing.reconciliation.reconciler as reconciler_module
from doc_processing.extraction.chunks import build_markdown_chunks
from doc_processing.extraction.contracts import (
    EnrichmentConfig,
    StatementPipelineConfig,
)
from doc_processing.extraction.region_enrichment import _attach_statement_regions
from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
    StatementSearchSourceScope,
    extraction_part_source_scope,
    prepare_statement_search_scope,
)
from doc_processing.extraction.statement_pipeline import (
    run_post_extraction_pipeline_async,
)
from doc_processing.extraction.statement_location import (
    CanonicalStatementLocation,
    StatementLocationRequest,
    locate_statement_rows_joint,
)
from doc_processing.extraction.statement_spans import (
    LocatedSpan,
    locate_standalone_proof_span,
    validate_statement_span,
)
from doc_processing.layout.document_layout import build_document_layout_context
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index
from doc_processing.text_spans import TextSpan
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
    tex_result as _tex,
    tex_statement as _tex_statement,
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


def _exact_span(markdown: str, text: str) -> LocatedSpan:
    start = markdown.index(text)
    return LocatedSpan(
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
    assert statement["proof_location"]["atoms"][0]["anomalies"] == []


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


async def test_preceding_and_ambiguous_following_proofs_reuse_one_enumeration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement_text = "Theorem 4.5. The conclusion holds."
    proof_text = "Proof. The shared derivation supplies all required identities."
    markdown = "\n\n".join([proof_text, statement_text, proof_text, proof_text])
    proof_starts = tuple(
        index
        for index in range(len(markdown))
        if markdown.startswith(proof_text, index)
    )
    expected_hazards = tuple(
        TextSpan(start, start + len(proof_text)) for start in proof_starts
    )
    enumeration_count = 0
    captured_hazards: tuple[TextSpan, ...] = ()
    original_enumerator = statement_location_module.enumerate_proof_recovery_candidates
    original_hazard_repair = reconciler_module.repair_proof_hazards

    def counted_enumerator(scope, query, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal enumeration_count
        if query.raw_text == proof_text:
            enumeration_count += 1
        return original_enumerator(scope, query, **kwargs)

    def capture_hazards(**kwargs):  # type: ignore[no-untyped-def]
        nonlocal captured_hazards
        captured_hazards = original_hazard_repair(**kwargs)
        return captured_hazards

    monkeypatch.setattr(
        statement_location_module,
        "enumerate_proof_recovery_candidates",
        counted_enumerator,
    )
    monkeypatch.setattr(
        statement_spans_module,
        "enumerate_proof_recovery_candidates",
        counted_enumerator,
    )
    monkeypatch.setattr(reconciler_module, "repair_proof_hazards", capture_hazards)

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
                        _statement_payload(statement=statement_text, proof=proof_text)
                    ],
                )
            ],
        ),
        tex_result=_tex((_tex_statement(0, statement_text),)),
    )

    statement = result.to_payload()["resolved_statements"]["statements"][0]
    assert len(proof_starts) == 3
    assert captured_hazards == expected_hazards
    assert enumeration_count == 1
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_pdf_regions"] == []
    assert statement["proof_line_regions"] == []
    assert statement["proof_location"]["atoms"] == []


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


def test_geometry_preserves_empty_carried_proof_evidence_without_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement_text = "Theorem. Every compact metric space is complete."
    proof_text = "Proof. This extracted proof is absent from the OCR text."
    [carried] = locate_statement_rows_joint(
        [StatementLocationRequest(statement_text, None, proof_text)],
        document_markdown=statement_text,
    )
    assert carried.proof_candidate_result.candidates == ()
    statements = [_statement_payload(statement=statement_text, proof=proof_text)]
    statements[0]["index"] = 0
    calls = 0

    def counted_search(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return original_search(*args, **kwargs)

    original_search = region_enrichment_module.locate_statement_rows_joint
    monkeypatch.setattr(
        region_enrichment_module,
        "locate_statement_rows_joint",
        counted_search,
    )
    _attach_statement_regions(
        statements,
        document_markdown=statement_text,
        statement_source_scopes={},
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


def test_final_empty_proof_atom_decision_is_not_recreated_for_publication() -> None:
    location = LocatedSpan(
        source_span=(0, 24),
        document_span=(0, 24),
        location_method="weak_interval",
        start_evidence="ordered_alignment",
        end_evidence="ordered_alignment",
    )

    assert (
        region_enrichment_module._publication_atoms(
            carried_atoms=(),
            source_kind="proof",
            location=location,
            canonical=False,
            final_atom_decision=True,
        )
        == ()
    )
    assert (
        len(
            region_enrichment_module._publication_atoms(
                carried_atoms=(),
                source_kind="proof",
                location=location,
                canonical=False,
            )
        )
        == 1
    )


def test_geometry_joint_fallback_carries_exact_owner_identity_and_one_decision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_text = "The first conclusion holds."
    second_text = "The second conclusion holds."
    proof_text = "The shared derivation supplies all required identities."
    markdown = "\n\n".join(
        [
            f"Theorem 4.5(a). {first_text}",
            f"Theorem 5. {second_text}",
            "# Proof of Theorem 4.5(a)",
            proof_text,
        ]
    )
    statements = [
        _statement_payload(
            statement=first_text,
            proof=proof_text,
            statement_type="Theorem",
        ),
        _statement_payload(
            statement=second_text,
            proof=proof_text,
            statement_type="Theorem",
        ),
    ]
    for index, (statement, label) in enumerate(
        zip(statements, ("4.5(a)", "5"), strict=True)
    ):
        statement["index"] = index
        statement["author_label"] = label

    captured_owner_fields: list[bool] = []
    original_locate_rows = region_enrichment_module.locate_statement_rows_joint

    def capture_requests(requests, **kwargs):  # type: ignore[no-untyped-def]
        captured_owner_fields.extend(
            hasattr(request, "owner_type") or hasattr(request, "owner_label")
            for request in requests
        )
        return original_locate_rows(requests, **kwargs)

    monkeypatch.setattr(
        region_enrichment_module,
        "locate_statement_rows_joint",
        capture_requests,
    )
    _attach_statement_regions(
        statements,
        document_markdown=markdown,
        statement_source_scopes={},
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=EnrichmentConfig(highlight_max_block_span=1),
    )

    assert captured_owner_fields == [False, False]
    assert statements[0]["proof_markdown_start_offset"] is None
    assert statements[1]["proof_markdown_start_offset"] is None


def test_geometry_fallback_cannot_reuse_carried_fixed_proof_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_text = "The first conclusion holds."
    second_text = "The synthesized conclusion holds."
    proof_text = "The unique local derivation establishes the conclusion."
    markdown = "\n\n".join([first_text, second_text, proof_text])
    part = _proof_location_part(markdown)
    [carried] = locate_statement_rows_joint(
        [StatementLocationRequest(first_text, part, proof_text)],
        document_markdown=markdown,
    )
    assert carried.proof_location is not None
    assert carried.proof_location.document_span is not None
    assert carried.proof_decision is not None
    assert carried.proof_decision.selected_candidate is not None

    statements = [
        _statement_payload(
            statement=first_text,
            proof=proof_text,
            statement_type="Theorem",
        ),
        _statement_payload(
            statement=second_text,
            proof=proof_text,
            statement_type="Theorem",
        ),
    ]
    for index, statement in enumerate(statements):
        statement["index"] = index
        statement["author_label"] = str(index + 1)

    atom_owner_counts: list[int] = []
    original_project = region_enrichment_module.project_part_local_proof_atoms

    def capture_atom_owners(rows, *, context):  # type: ignore[no-untyped-def]
        atom_owner_counts.append(len(rows))
        return original_project(rows, context=context)

    monkeypatch.setattr(
        region_enrichment_module,
        "project_part_local_proof_atoms",
        capture_atom_owners,
    )
    _attach_statement_regions(
        statements,
        document_markdown=markdown,
        statement_source_scopes={0: part, 1: part},
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=EnrichmentConfig(highlight_max_block_span=1),
        carried_statement_locations={0: carried},
    )

    proof_start = markdown.index(proof_text)
    assert statements[0]["proof_markdown_start_offset"] == proof_start
    assert statements[1]["proof_markdown_start_offset"] is None
    assert atom_owner_counts == [2]


def test_trusted_proof_reserves_same_part_evidence_during_final_geometry() -> None:
    first_text = "The first conclusion holds."
    second_text = "The second conclusion holds."
    proof_text = "The shared derivation establishes the conclusion."
    markdown = "\n\n".join([first_text, second_text, proof_text])
    part = _proof_location_part(markdown)
    [first_location] = locate_statement_rows_joint(
        [StatementLocationRequest(first_text, part)],
        document_markdown=markdown,
    )
    assert first_location.canonical_location is not None
    proof_start = markdown.index(proof_text)
    statements = [
        _statement_payload(statement=first_text, proof=proof_text),
        _statement_payload(statement=second_text, proof=proof_text),
    ]
    for index, statement in enumerate(statements):
        statement["index"] = index

    _attach_statement_regions(
        statements,
        document_markdown=markdown,
        statement_source_scopes={0: part, 1: part},
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=EnrichmentConfig(highlight_max_block_span=1),
        trusted_statement_locations={0: first_location.canonical_location},
        trusted_proof_claims={
            0: region_enrichment_module._TrustedProofClaim(
                span=TextSpan(proof_start, proof_start + len(proof_text)),
                geometry_method="exact_raw",
                source_location_method="exact_raw",
                proof_text_origin="ocr",
                decision="attached",
            )
        },
    )

    assert statements[0]["proof_markdown_start_offset"] == proof_start
    assert statements[0]["proof_location"]["atoms"][0]["method"] == "exact_raw"
    assert statements[1]["proof_markdown_start_offset"] is None


def test_trusted_proof_supersedes_carried_same_part_selection_without_research(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trusted_text = "The trusted conclusion holds."
    carried_text = "The carried conclusion holds."
    fallback_text = "The fallback statement remains independently locatable."
    proof_text = "The shared derivation establishes the conclusion."
    markdown = "\n\n".join([trusted_text, carried_text, fallback_text, proof_text])
    part = _proof_location_part(markdown)
    [trusted_location] = locate_statement_rows_joint(
        [StatementLocationRequest(trusted_text, part)],
        document_markdown=markdown,
    )
    [carried_location] = locate_statement_rows_joint(
        [StatementLocationRequest(carried_text, part, proof_text)],
        document_markdown=markdown,
    )
    assert trusted_location.canonical_location is not None
    assert carried_location.proof_decision is not None
    assert carried_location.proof_decision.selected_candidate is not None

    statements = [
        _statement_payload(statement=trusted_text, proof=proof_text),
        _statement_payload(statement=carried_text, proof=proof_text),
        _statement_payload(statement=fallback_text),
    ]
    for index, statement in enumerate(statements):
        statement["index"] = index

    searched_statement_texts: list[str] = []
    fixed_peer_reasons: list[str] = []
    original_locate = region_enrichment_module.locate_statement_rows_joint

    def capture_location_authority(requests, **kwargs):  # type: ignore[no-untyped-def]
        searched_statement_texts.extend(request.statement_text for request in requests)
        fixed_peer_reasons.extend(
            peer.fixed_decision.reason
            for peer in kwargs["proof_owner_peers"]
            if peer.fixed_decision is not None
        )
        return original_locate(requests, **kwargs)

    monkeypatch.setattr(
        region_enrichment_module,
        "locate_statement_rows_joint",
        capture_location_authority,
    )
    proof_start = markdown.index(proof_text)
    _attach_statement_regions(
        statements,
        document_markdown=markdown,
        statement_source_scopes={0: part, 1: part, 2: part},
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=EnrichmentConfig(highlight_max_block_span=1),
        trusted_statement_locations={0: trusted_location.canonical_location},
        trusted_proof_claims={
            0: region_enrichment_module._TrustedProofClaim(
                span=TextSpan(proof_start, proof_start + len(proof_text)),
                geometry_method="exact_normalized",
                source_location_method="exact_tokens",
                proof_text_origin="llm",
                decision="already_complete",
            )
        },
        carried_statement_locations={1: carried_location},
    )

    assert searched_statement_texts == [fallback_text]
    assert set(fixed_peer_reasons) == {
        "fixed_llm_already_complete_exact_tokens",
        "superseded_by_trusted_proof",
    }
    assert statements[0]["proof_markdown_start_offset"] == proof_start
    assert statements[0]["proof_markdown_end_offset"] == proof_start + len(proof_text)
    [trusted_atom] = statements[0]["proof_location"]["atoms"]
    assert trusted_atom["method"] == "exact_normalized"
    assert trusted_atom["anomalies"] == ["fixed_proof_origin:llm:exact_tokens"]
    assert statements[1]["proof"] == proof_text
    assert statements[1]["proof_markdown_start_offset"] is None
    assert statements[1]["proof_markdown_end_offset"] is None
    assert statements[1]["proof_pdf_regions"] == []
    assert statements[1]["proof_line_regions"] == []
    assert statements[1]["proof_location"]["atoms"] == []


def test_partial_trusted_proof_overlap_supersedes_carried_selection() -> None:
    trusted_statement = "The trusted statement holds."
    carried_statement = "The carried statement holds."
    trusted_proof = "Trusted derivation with a shared overlap"
    carried_proof = "shared overlap and a carried ending"
    proof_source = "Trusted derivation with a shared overlap and a carried ending"
    markdown = "\n\n".join([trusted_statement, carried_statement, proof_source])
    part = _proof_location_part(markdown)
    [trusted_location] = locate_statement_rows_joint(
        [StatementLocationRequest(trusted_statement, part)],
        document_markdown=markdown,
    )
    [carried_location] = locate_statement_rows_joint(
        [StatementLocationRequest(carried_statement, part, carried_proof)],
        document_markdown=markdown,
    )
    assert trusted_location.canonical_location is not None
    assert carried_location.proof_location is not None
    trusted_start = markdown.index(trusted_proof)

    statements = [
        _statement_payload(statement=trusted_statement, proof=trusted_proof),
        _statement_payload(statement=carried_statement, proof=carried_proof),
    ]
    for index, statement in enumerate(statements):
        statement["index"] = index

    _attach_statement_regions(
        statements,
        document_markdown=markdown,
        statement_source_scopes={0: part, 1: part},
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=EnrichmentConfig(highlight_max_block_span=1),
        trusted_statement_locations={0: trusted_location.canonical_location},
        trusted_proof_claims={
            0: region_enrichment_module._TrustedProofClaim(
                span=TextSpan(trusted_start, trusted_start + len(trusted_proof)),
                geometry_method="exact_raw",
                source_location_method="exact_raw",
                proof_text_origin="ocr",
                decision="attached",
            )
        },
        carried_statement_locations={1: carried_location},
    )

    assert statements[0]["proof_markdown_start_offset"] == trusted_start
    assert statements[0]["proof_markdown_end_offset"] == trusted_start + len(
        trusted_proof
    )
    assert statements[1]["proof_markdown_start_offset"] is None
    assert statements[1]["proof_location"]["atoms"] == []


def test_identical_trusted_and_carried_offsets_in_other_parts_both_publish() -> None:
    trusted_statement = "The first source statement holds."
    carried_statement = "The second source statement holds."
    proof_text = "The shared document derivation is independently owned."
    markdown = "\n\n".join([trusted_statement, carried_statement, proof_text])
    trusted_part = _proof_location_part(
        markdown,
        part_name="trusted.json",
        source_chunk_id="trusted",
    )
    carried_part = _proof_location_part(
        markdown,
        part_name="carried.json",
        source_chunk_id="carried",
    )
    [trusted_location] = locate_statement_rows_joint(
        [StatementLocationRequest(trusted_statement, trusted_part)],
        document_markdown=markdown,
    )
    [carried_location] = locate_statement_rows_joint(
        [StatementLocationRequest(carried_statement, carried_part, proof_text)],
        document_markdown=markdown,
    )
    assert trusted_location.canonical_location is not None
    proof_start = markdown.index(proof_text)
    statements = [
        _statement_payload(statement=trusted_statement, proof=proof_text),
        _statement_payload(statement=carried_statement, proof=proof_text),
    ]
    for index, statement in enumerate(statements):
        statement["index"] = index

    _attach_statement_regions(
        statements,
        document_markdown=markdown,
        statement_source_scopes={0: trusted_part, 1: carried_part},
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=EnrichmentConfig(highlight_max_block_span=1),
        trusted_statement_locations={0: trusted_location.canonical_location},
        trusted_proof_claims={
            0: region_enrichment_module._TrustedProofClaim(
                span=TextSpan(proof_start, proof_start + len(proof_text)),
                geometry_method="exact_raw",
                source_location_method="exact_raw",
                proof_text_origin="ocr",
                decision="attached",
            )
        },
        carried_statement_locations={1: carried_location},
    )

    assert statements[0]["proof_markdown_start_offset"] == proof_start
    assert statements[1]["proof_markdown_start_offset"] == proof_start
    assert statements[0]["proof_location"]["atoms"]
    assert statements[1]["proof_location"]["atoms"]


def test_conflicting_trusted_proofs_omit_geometry_with_body_free_diagnostic(
    caplog: pytest.LogCaptureFixture,
) -> None:
    first_statement = "The first trusted statement holds."
    second_statement = "The second trusted statement holds."
    proof_text = "The inconsistent trusted derivation must not choose by order."
    markdown = "\n\n".join([first_statement, second_statement, proof_text])
    part = _proof_location_part(markdown)
    first_location, second_location = locate_statement_rows_joint(
        [
            StatementLocationRequest(first_statement, part),
            StatementLocationRequest(second_statement, part),
        ],
        document_markdown=markdown,
    )
    assert first_location.canonical_location is not None
    assert second_location.canonical_location is not None
    proof_start = markdown.index(proof_text)
    trusted_claim = region_enrichment_module._TrustedProofClaim(
        span=TextSpan(proof_start, proof_start + len(proof_text)),
        geometry_method="exact_raw",
        source_location_method="exact_raw",
        proof_text_origin="ocr",
        decision="attached",
    )
    statements = [
        _statement_payload(statement=first_statement, proof=proof_text),
        _statement_payload(statement=second_statement, proof=proof_text),
    ]
    for index, statement in enumerate(statements):
        statement["index"] = index

    with caplog.at_level("WARNING"):
        _attach_statement_regions(
            statements,
            document_markdown=markdown,
            statement_source_scopes={0: part, 1: part},
            layout_context=_pdf_backed_layout_context(
                document_id="doc",
                markdown_text=markdown,
                ocr_blocks=[[_ocr_block(0, markdown)]],
            ),
            config=EnrichmentConfig(highlight_max_block_span=1),
            trusted_statement_locations={
                0: first_location.canonical_location,
                1: second_location.canonical_location,
            },
            trusted_proof_claims={0: trusted_claim, 1: trusted_claim},
        )

    for statement in statements:
        assert statement["proof"] == proof_text
        assert statement["proof_markdown_start_offset"] is None
        assert statement["proof_markdown_end_offset"] is None
        assert statement["proof_pdf_regions"] == []
        assert statement["proof_line_regions"] == []
        assert statement["proof_location"]["atoms"] == []
    conflict_messages = [
        record.getMessage()
        for record in caplog.records
        if "Conflicting trusted proof reservations" in record.getMessage()
    ]
    assert len(conflict_messages) == 1
    assert "owner_count=2" in conflict_messages[0]
    assert "overlap_count=1" in conflict_messages[0]
    assert proof_text not in caplog.text
    assert first_statement not in caplog.text
    assert second_statement not in caplog.text


def test_trusted_proof_does_not_suppress_fallback_statement_location() -> None:
    statement_text = "The owner statement remains locatable."
    proof_text = "The trusted derivation establishes the conclusion."
    markdown = f"{statement_text}\n\n{proof_text}"
    part = _proof_location_part(markdown)
    proof_start = markdown.index(proof_text)
    statement = _statement_payload(statement=statement_text, proof=proof_text)
    statement["index"] = 0

    _attach_statement_regions(
        [statement],
        document_markdown=markdown,
        statement_source_scopes={0: part},
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=EnrichmentConfig(highlight_max_block_span=1),
        trusted_proof_claims={
            0: region_enrichment_module._TrustedProofClaim(
                span=TextSpan(proof_start, proof_start + len(proof_text)),
                geometry_method="exact_normalized",
                source_location_method="exact_tokens",
                proof_text_origin="llm",
                decision="already_complete",
            )
        },
    )

    assert statement["markdown_start_offset"] == 0
    assert statement["proof_markdown_start_offset"] == proof_start
    assert statement["proof_location"]["atoms"][0]["method"] == "exact_normalized"


@pytest.mark.parametrize(
    ("source_method", "geometry_method"),
    [
        ("exact_tokens", "exact_normalized"),
        ("edge_tokens", "aligned_two_sided"),
        ("heading", "aligned_two_sided"),
        ("internal_tokens", "aligned_two_sided"),
    ],
)
def test_reconciliation_proof_methods_map_to_geometry_vocabulary(
    source_method: str,
    geometry_method: str,
) -> None:
    assert region_enrichment_module._trusted_geometry_method(source_method) == (
        geometry_method
    )


def test_final_geometry_accepts_identical_statement_offsets_from_other_parts() -> None:
    statement_text = "The common conclusion holds."
    first_part = _proof_location_part(
        statement_text,
        part_name="first.json",
        source_chunk_id="first",
    )
    second_part = _proof_location_part(
        statement_text,
        part_name="second.json",
        source_chunk_id="second",
    )
    [first_location] = locate_statement_rows_joint(
        [StatementLocationRequest(statement_text, first_part)],
        document_markdown=statement_text,
    )
    [second_location] = locate_statement_rows_joint(
        [StatementLocationRequest(statement_text, second_part)],
        document_markdown=statement_text,
    )
    statements = [
        _statement_payload(statement=statement_text),
        _statement_payload(statement=statement_text),
    ]
    for index, statement in enumerate(statements):
        statement["index"] = index

    _attach_statement_regions(
        statements,
        document_markdown=statement_text,
        statement_source_scopes={0: first_part, 1: second_part},
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=statement_text,
            ocr_blocks=[[_ocr_block(0, statement_text)]],
        ),
        config=EnrichmentConfig(highlight_max_block_span=1),
        carried_statement_locations={
            0: first_location,
            1: second_location,
        },
    )

    assert statements[0]["markdown_start_offset"] == 0
    assert statements[1]["markdown_start_offset"] == 0


def test_final_statement_promotion_projects_overlapping_proof_atoms() -> None:
    owner_text = "The first conclusion holds."
    left = "p0 p1 p2 p3 p4 p5"
    promoted_text = "The promoted canonical statement"
    right = "p6 p7 p8 p9 p10 p11"
    proof_text = f"{left} {promoted_text} {right}"
    markdown = f"{owner_text}\n\n{proof_text}"
    part = _proof_location_part(markdown)
    [owner_location] = locate_statement_rows_joint(
        [StatementLocationRequest(owner_text, part, proof_text)],
        document_markdown=markdown,
    )
    promoted_span = _exact_span(markdown, promoted_text)
    promoted_location = CanonicalStatementLocation.admit(
        promoted_span,
        validate_statement_span(
            document_markdown=markdown,
            statement_text=promoted_text,
            statement_span=promoted_span,
        ),
    )
    assert owner_location.proof_decision is not None
    assert promoted_location is not None
    proof_start = markdown.index(proof_text)
    proof_end = proof_start + len(proof_text)
    weak_proof_span = LocatedSpan(
        source_span=(proof_start, proof_end),
        document_span=(proof_start, proof_end),
        location_method="weak_interval",
        start_evidence="ordered_alignment",
        end_evidence="ordered_alignment",
    )
    owner_location = replace(
        owner_location,
        proof_location=weak_proof_span,
        proof_atoms=(
            location_evidence_module.StatementLocationAtom(
                source_kind="proof",
                span=TextSpan(proof_start, proof_end),
                method="weak_interval",
                start_evidence="ordered_alignment",
                end_evidence="ordered_alignment",
                canonical=False,
                fragment_shape=None,
                source_order=0,
            ),
        ),
    )
    statements = [
        _statement_payload(statement=owner_text, proof=proof_text),
        _statement_payload(statement=promoted_text),
    ]
    for index, statement in enumerate(statements):
        statement["index"] = index

    _attach_statement_regions(
        statements,
        document_markdown=markdown,
        statement_source_scopes={0: part, 1: part},
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=EnrichmentConfig(highlight_max_block_span=1),
        trusted_statement_locations={1: promoted_location},
        carried_statement_locations={0: owner_location},
    )

    promoted_start = markdown.index(promoted_text)
    promoted_end = promoted_start + len(promoted_text)
    proof_atoms = statements[0]["proof_location"]["atoms"]
    assert len(proof_atoms) == 2
    assert all(
        atom["span"]["end_offset"] <= promoted_start
        or atom["span"]["start_offset"] >= promoted_end
        for atom in proof_atoms
    )


def test_discarded_provisional_statement_does_not_erase_final_proof_atom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner_text = "The retained conclusion holds."
    discarded_text = "The discarded provisional statement"
    proof_text = f"p0 p1 p2 p3 p4 p5 {discarded_text} p6 p7 p8 p9 p10 p11"
    markdown = f"{owner_text}\n\n{proof_text}"
    part = _proof_location_part(markdown)
    provisional_projection_calls = 0
    original_resolve = location_evidence_module.resolve_part_local_atom_conflicts

    def count_provisional_projection(rows, *, context):  # type: ignore[no-untyped-def]
        nonlocal provisional_projection_calls
        provisional_projection_calls += 1
        return original_resolve(rows, context=context)

    monkeypatch.setattr(
        location_evidence_module,
        "resolve_part_local_atom_conflicts",
        count_provisional_projection,
    )
    owner_location, provisional_location = locate_statement_rows_joint(
        [
            StatementLocationRequest(owner_text, part, proof_text),
            StatementLocationRequest(discarded_text, part),
        ],
        document_markdown=markdown,
    )
    assert provisional_location.statement_atoms
    assert provisional_projection_calls == 0
    proof_start = markdown.index(proof_text)
    proof_end = proof_start + len(proof_text)
    weak_proof_span = LocatedSpan(
        source_span=(proof_start, proof_end),
        document_span=(proof_start, proof_end),
        location_method="weak_interval",
        start_evidence="ordered_alignment",
        end_evidence="ordered_alignment",
    )
    owner_location = replace(
        owner_location,
        proof_location=weak_proof_span,
        proof_atoms=(
            location_evidence_module.StatementLocationAtom(
                source_kind="proof",
                span=TextSpan(proof_start, proof_end),
                method="weak_interval",
                start_evidence="ordered_alignment",
                end_evidence="ordered_alignment",
                canonical=False,
                fragment_shape=None,
                source_order=0,
            ),
        ),
    )
    statement = _statement_payload(statement=owner_text, proof=proof_text)
    statement["index"] = 0

    _attach_statement_regions(
        [statement],
        document_markdown=markdown,
        statement_source_scopes={0: part},
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=EnrichmentConfig(highlight_max_block_span=1),
        carried_statement_locations={0: owner_location},
    )

    [proof_atom] = statement["proof_location"]["atoms"]
    assert proof_atom["span"] == {
        "start_offset": proof_start,
        "end_offset": proof_end,
    }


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
        statement_span=LocatedSpan(source_span=None, document_span=None),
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
    assert statement["proof_location"]["atoms"][0]["method"] == "exact_raw"
    assert statement["references"][0]["resolved_index"] == 0
    assert target["used_by"][0]["statement_index"] == 1


def test_statement_only_geometry_rejection_does_not_erase_owned_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement_text = "Theorem 8. The conclusion holds."
    proof_text = "Proof. The unique derivation establishes the conclusion."
    markdown = f"{statement_text}\n\n{proof_text}"
    statements = [_statement_payload(statement=statement_text, proof=proof_text)]
    statements[0]["index"] = 0
    statement_span = (0, len(statement_text))

    def fixed_regions(**kwargs):  # type: ignore[no-untyped-def]
        del kwargs
        return (
            [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
            [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
        )

    original_safety = region_enrichment_module._location_with_geometry_anomalies

    def reject_statement_only(location, **kwargs):  # type: ignore[no-untyped-def]
        if location.document_span == statement_span:
            return replace(
                location,
                anomalies=(*location.anomalies, "structural_page_gap"),
            ), True
        return original_safety(location, **kwargs)

    monkeypatch.setattr(region_enrichment_module, "_text_regions", fixed_regions)
    monkeypatch.setattr(
        region_enrichment_module,
        "_location_with_geometry_anomalies",
        reject_statement_only,
    )

    _attach_statement_regions(
        statements,
        document_markdown=markdown,
        statement_source_scopes={0: _proof_location_part(markdown)},
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=EnrichmentConfig(),
    )

    assert statements[0]["pdf_regions"] == []
    assert statements[0]["line_regions"] == []
    assert statements[0]["proof_markdown_start_offset"] == markdown.index(proof_text)
    assert statements[0]["proof_pdf_regions"]
    assert statements[0]["proof_line_regions"]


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


async def test_proof_fragment_retains_geometry_with_null_canonical_offsets() -> None:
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
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    [proof_atom] = statement["proof_location"]["atoms"]
    assert proof_atom["span"]["start_offset"] == fragment_start
    assert proof_atom["span"]["end_offset"] == fragment_start + len(fragment)
    assert proof_atom["method"] == "weak_interval"
    assert proof_atom["atomic_chunk_protection"] is True
    assert statement["proof_pdf_regions"]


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


async def test_statement_pipeline_attaches_proof_regions_from_before_statement() -> (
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
        statement_source_scopes={},
        layout_context=layout_context,
        config=EnrichmentConfig(highlight_max_block_span=1),
    )

    statement = statements[0]

    assert statement["markdown_start_offset"] == markdown.index(statement_text)
    assert statement["markdown_end_offset"] == markdown.index(statement_text) + len(
        statement_text
    )
    assert statement["pdf_regions"]
    proof_start = markdown.index(proof_text)
    assert statement["proof_markdown_start_offset"] == proof_start
    assert statement["proof_markdown_end_offset"] == proof_start + len(proof_text)
    assert statement["proof_pdf_regions"]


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
    [statement_atom] = statement["statement_location"]["atoms"]
    [proof_atom] = statement["proof_location"]["atoms"]
    assert [
        region["global_line_index"] for region in statement_atom["line_regions"]
    ] == [0]
    assert [region["global_line_index"] for region in proof_atom["line_regions"]] == [1]
