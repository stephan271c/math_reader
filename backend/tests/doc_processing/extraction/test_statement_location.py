from __future__ import annotations

import json
from dataclasses import replace

import pytest

import doc_processing.extraction.statement_location as statement_location_module
from doc_processing.extraction.location_evidence import (
    StatementLocationAtom,
    apply_statement_highlight_safety_guard,
    normalize_statement_location_atoms,
    resolve_part_local_atom_conflicts,
    statement_location_is_canonical,
    statement_location_payload,
)
from doc_processing.extraction.statement_location import (
    CanonicalStatementLocation,
    SpanLocationEvidence,
    StatementLocationRequest,
    StatementRowLocationResult,
    locate_statement_rows_joint,
)
from doc_processing.extraction.prepared_statement_search import (
    PreparedStatementSearchContext,
    StatementSearchSourceScope,
    extraction_part_source_scope,
    prepare_statement_search_scope,
)
from doc_processing.extraction.proof_assignment import proof_candidate_hazard_spans
from doc_processing.extraction.statement_offsets import (
    enumerate_statement_recovery_candidates,
)
from doc_processing.text_spans import TextSpan
from doc_processing.matching.evidence import collect_token_evidence
from doc_processing.layout.artifacts.ocr_normalization import (
    normalize_ocr_math_whitespace,
)
from doc_processing.extraction.statement_location_contracts import (
    MAX_LOCATION_EVIDENCE_ATOMS,
    SHORT_MISMATCH_UNBOUNDED_ANOMALY,
    StatementLocationMethod,
)
from doc_processing.statement_span_validation import (
    classify_statement_span_offsets,
    classify_statement_span_text,
)


def _request_locations(
    requests: list[StatementLocationRequest],
    *,
    document_markdown: str,
    search_context: PreparedStatementSearchContext | None = None,
) -> list[SpanLocationEvidence]:
    return [
        row.location
        for row in locate_statement_rows_joint(
            requests,
            document_markdown=document_markdown,
            search_context=search_context,
        )
    ]


def _part_scope(
    text: str,
    *,
    document_markdown: str,
    part_name: str = "chunk.json",
    source_chunk_id: str = "chunk",
    document_start: int = 0,
) -> StatementSearchSourceScope:
    return extraction_part_source_scope(
        part_name=part_name,
        source_chunk_id=source_chunk_id,
        raw_text=text,
        document_start=document_start,
        document_end=document_start + len(text),
        document_markdown=document_markdown,
    )


def _locate(markdown: str, *statements: str):
    return _request_locations(
        [StatementLocationRequest(statement, None) for statement in statements],
        document_markdown=markdown,
    )


def test_compact_tex_statement_locates_in_normalized_spaced_ocr() -> None:
    raw_markdown = (
        r"Theorem. Every vector space over $\mathbb { C }$ has a basis "
        r"$x _ { 1 }, x _ { 2 }$."
    )
    normalized_markdown = normalize_ocr_math_whitespace(raw_markdown)
    compact_statement = (
        r"Theorem. Every vector space over $\mathbb{C}$ has a basis "
        r"$x_{1}, x_{2}$."
    )

    [location] = _locate(normalized_markdown, compact_statement)

    assert location.document_span == (0, len(normalized_markdown))
    assert normalized_markdown[slice(*location.document_span)] == compact_statement


def test_proof_occurrences_union_both_exact_profiles() -> None:
    statement = "Theorem. Alpha is true."
    proof = r"Proof. x \in A."
    unicode_proof = "Proof. x ∈ A."
    markdown = f"{statement}\n\n{proof}\n\n{unicode_proof}"
    part = _part_scope(markdown, document_markdown=markdown)
    [result] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, part, proof)],
        document_markdown=markdown,
    )

    assert proof_candidate_hazard_spans(result.proof_candidate_result) == (
        (markdown.index(proof), markdown.index(proof) + len(proof)),
        (
            markdown.index(unicode_proof),
            markdown.index(unicode_proof) + len(unicode_proof) - 1,
        ),
    )


def test_proof_occurrence_found_by_both_profiles_is_deduplicated() -> None:
    statement = "Theorem. Alpha is true."
    proof = "Proof. The direct argument is complete."
    markdown = f"{statement}\n\n{proof}"
    [result] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None, proof)],
        document_markdown=markdown,
    )

    start = markdown.index(proof)
    assert proof_candidate_hazard_spans(result.proof_candidate_result) == (
        (start, start + len(proof)),
    )


def test_document_and_part_requests_preserve_locations_atoms_and_proof_decisions() -> (
    None
):
    statement = "Theorem. Alpha is true."
    proof = "Proof. The direct argument is complete."
    part_text = f"{statement}\n\n{proof}"
    markdown = f"Preface.\n\n{part_text}\n\nAppendix."
    part_start = markdown.index(statement)
    source_scope = _part_scope(
        part_text,
        document_markdown=markdown,
        document_start=part_start,
    )

    [document_row] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None, proof)],
        document_markdown=markdown,
    )
    [part_row] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, source_scope, proof)],
        document_markdown=markdown,
    )

    assert part_row.location.document_span == document_row.location.document_span
    assert part_row.location.source_span == (0, len(statement))
    assert part_row.statement_atoms == document_row.statement_atoms
    assert part_row.proof_location is not None
    assert document_row.proof_location is not None
    assert (
        part_row.proof_location.document_span
        == document_row.proof_location.document_span
    )
    assert part_row.proof_location.source_span == (
        len(statement) + 2,
        len(part_text),
    )
    assert part_row.proof_atoms == document_row.proof_atoms
    assert part_row.proof_decision is not None
    assert document_row.proof_decision is not None
    assert part_row.proof_decision.reason == document_row.proof_decision.reason
    assert (
        part_row.proof_decision.selected_candidate.document_span
        == document_row.proof_decision.selected_candidate.document_span
    )


def test_repeated_proof_content_abstains_without_semantic_owner_inputs() -> None:
    first = "Theorem 1. The first conclusion holds."
    second = "Theorem 2. The second conclusion holds."
    proof = "The shared derivation supplies all required identities."
    markdown = "\n\n".join(
        [
            first,
            "Neutral separator one.",
            proof,
            second,
            "Neutral separator two.",
            proof,
        ]
    )
    part = _part_scope(markdown, document_markdown=markdown)

    rows = locate_statement_rows_joint(
        [
            StatementLocationRequest(first, part, proof),
            StatementLocationRequest(second, part, proof),
        ],
        document_markdown=markdown,
    )

    assert all(
        row.proof_location is not None and row.proof_location.document_span is None
        for row in rows
    )
    assert [row.proof_decision.reason for row in rows if row.proof_decision] == [
        "proof_evidence_contended",
        "proof_evidence_contended",
    ]


def test_joint_location_prepares_shared_scope_and_query_once() -> None:
    statement = "Lemma. Every compact metric space is complete."
    markdown = f"{statement}\n\n{statement}"
    context = PreparedStatementSearchContext()

    located = _request_locations(
        [
            StatementLocationRequest(statement, None),
            StatementLocationRequest(statement, None),
        ],
        document_markdown=markdown,
        search_context=context,
    )

    assert all(item.document_span is None for item in located)
    first_scope = prepare_statement_search_scope(
        context, document_markdown=markdown, source_scope=None
    )
    assert (
        prepare_statement_search_scope(
            context, document_markdown=markdown, source_scope=None
        )
        is first_scope
    )
    first_query = context.prepare_query(statement)
    assert context.prepare_query(statement) is first_query


def test_located_span_derives_prefix_state_and_rejects_contradictions() -> None:
    bounded = SpanLocationEvidence(
        source_span=None,
        document_span=(2, 8),
        location_method="bounded_one_sided",
        start_evidence="prefix_anchor",
        end_evidence="part_boundary",
    )

    assert bounded.has_partial_boundary
    with pytest.raises(ValueError, match="unlocated result"):
        SpanLocationEvidence(source_span=None, document_span=(2, 8))
    with pytest.raises(ValueError, match="requires a document span"):
        SpanLocationEvidence(
            source_span=None,
            document_span=None,
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        )


@pytest.mark.parametrize(
    "method",
    ["exact_raw", "exact_normalized", "aligned_two_sided"],
)
def test_canonical_statement_location_admits_only_validated_canonical_methods(
    method: StatementLocationMethod,
) -> None:
    validation = classify_statement_span_text(
        ocr_slice="alpha beta",
        statement_text="alpha beta",
    )
    located = SpanLocationEvidence(
        source_span=(2, 12),
        document_span=(4, 14),
        location_method=method,
        start_evidence="raw_exact",
        end_evidence="raw_exact",
    )

    admitted = CanonicalStatementLocation.admit(located, validation)

    assert admitted is not None
    assert admitted.span == TextSpan(4, 14)
    assert admitted.source_span == TextSpan(2, 12)
    assert admitted.location is located
    assert admitted.validation is validation


@pytest.mark.parametrize("method", ["bounded_one_sided", "weak_interval"])
def test_canonical_statement_location_rejects_best_effort_methods(
    method: StatementLocationMethod,
) -> None:
    validation = classify_statement_span_text(
        ocr_slice="alpha beta",
        statement_text="alpha beta",
    )
    located = SpanLocationEvidence(
        source_span=None,
        document_span=(0, 10),
        location_method=method,
        start_evidence="prefix_anchor",
        end_evidence="part_boundary",
    )

    assert CanonicalStatementLocation.admit(located, validation) is None
    with pytest.raises(ValueError, match="accepted canonical span"):
        CanonicalStatementLocation(located, validation)


def test_canonical_statement_location_rejects_unlocated_or_rejected_content() -> None:
    accepted = classify_statement_span_text(
        ocr_slice="alpha beta",
        statement_text="alpha beta",
    )
    rejected = classify_statement_span_text(
        ocr_slice="omega delta",
        statement_text="alpha beta",
    )
    unlocated = SpanLocationEvidence(source_span=None, document_span=None)
    located = SpanLocationEvidence(
        source_span=None,
        document_span=(0, 10),
        location_method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
    )

    assert CanonicalStatementLocation.admit(unlocated, accepted) is None
    assert CanonicalStatementLocation.admit(located, rejected) is None
    with pytest.raises(ValueError, match="accepted canonical span"):
        CanonicalStatementLocation(located, rejected)


def test_exact_document_span_constructs_non_null_canonical_geometry() -> None:
    markdown = "prefix exact statement suffix"
    span = TextSpan(7, 22)

    location = CanonicalStatementLocation.from_exact_document_span(
        markdown,
        span,
        anomalies=("reference_backed_recovery",),
    )

    assert location.span == span
    assert location.validation.kind == "exact"
    assert location.location.location_method == "exact_raw"
    assert location.location.start_evidence == "raw_exact"
    assert location.location.end_evidence == "raw_exact"
    assert location.location.anomalies == ("reference_backed_recovery",)


def test_exact_document_span_rejects_geometry_outside_markdown() -> None:
    with pytest.raises(ValueError, match="outside the Markdown buffer"):
        CanonicalStatementLocation.from_exact_document_span(
            "short",
            TextSpan(0, 6),
        )


def test_statement_row_location_result_retains_shared_location_evidence() -> None:
    statement = "Lemma. Alpha is bounded."
    source = f"{statement}\n\nProof. Immediate."
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="part:intro:0",
        raw_text=source,
        document_start=20,
    )
    location = SpanLocationEvidence(
        source_span=(0, len(statement)),
        document_span=(20, 20 + len(statement)),
        location_method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
        structural_bounds=(20, 20 + len(source)),
    )
    validation = classify_statement_span_text(
        ocr_slice=statement,
        statement_text=statement,
    )
    canonical = CanonicalStatementLocation(location, validation)
    proof_candidates = enumerate_statement_recovery_candidates(
        scope,
        context.prepare_query("Proof. Immediate."),
    )

    result = StatementRowLocationResult(
        statement_text=statement,
        location=location,
        validation=validation,
        canonical_location=canonical,
        prepared_scope=scope,
        proof_candidate_result=proof_candidates,
    )

    assert result.location is location
    assert result.validation is validation
    assert result.canonical_location is canonical
    assert result.prepared_scope is scope
    assert proof_candidate_hazard_spans(result.proof_candidate_result) == (
        (20 + source.index("Proof."), 20 + len(source)),
    )
    assert result.abstention_reason is None
    with pytest.raises(AttributeError):
        result.abstention_reason = "late_abstention"  # type: ignore[misc]


def test_statement_row_location_result_retains_bounded_abstention() -> None:
    source = "Lemma. Alpha source-only ending."
    statement = "Lemma. Alpha."
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="document",
        raw_text=source,
        document_start=0,
    )
    location = SpanLocationEvidence(
        source_span=(0, len(source)),
        document_span=(0, len(source)),
        location_method="bounded_one_sided",
        start_evidence="prefix_anchor",
        end_evidence="part_boundary",
        structural_bounds=(0, len(source)),
    )
    validation = classify_statement_span_text(
        ocr_slice=source,
        statement_text=statement,
    )

    result = StatementRowLocationResult(
        statement_text=statement,
        location=location,
        validation=validation,
        canonical_location=None,
        prepared_scope=scope,
        abstention_reason="statement_content_mismatch",
    )

    assert result.location is location
    assert result.canonical_location is None
    assert result.abstention_reason == "statement_content_mismatch"


def test_statement_row_location_result_rejects_inconsistent_canonical_projection() -> (
    None
):
    statement = "Lemma. Alpha is bounded."
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="document",
        raw_text=statement,
        document_start=0,
    )
    location = SpanLocationEvidence(
        source_span=(0, len(statement)),
        document_span=(0, len(statement)),
        location_method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
    )
    validation = classify_statement_span_text(
        ocr_slice=statement,
        statement_text=statement,
    )

    with pytest.raises(ValueError, match="requires a canonical row projection"):
        StatementRowLocationResult(
            statement_text=statement,
            location=location,
            validation=validation,
            canonical_location=None,
            prepared_scope=scope,
        )

    equivalent_location = SpanLocationEvidence(
        source_span=(0, len(statement)),
        document_span=(0, len(statement)),
        location_method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
    )
    with pytest.raises(ValueError, match="must project the selected location"):
        StatementRowLocationResult(
            statement_text=statement,
            location=location,
            validation=validation,
            canonical_location=CanonicalStatementLocation(
                equivalent_location,
                validation,
            ),
            prepared_scope=scope,
        )


def test_identical_rows_and_occurrences_remain_ambiguous() -> None:
    statement = "Lemma. Every compact metric space is complete."
    markdown = f"{statement}\n\nInterlude.\n\n{statement}"

    located = _locate(markdown, statement, statement)

    assert [item.document_span for item in located] == [None, None]
    assert located[0].tie_count == 2
    assert located[1].tie_count == 2


def test_single_repeated_exact_surface_abstains() -> None:
    statement = "Lemma. Every compact metric space is complete."
    markdown = f"{statement}\n\nInterlude.\n\n{statement}"
    [located] = _request_locations(
        [StatementLocationRequest(statement, None)],
        document_markdown=markdown,
    )

    assert located.document_span is None
    assert located.tie_count == 2
    assert len(located.alternatives) >= 2
    assert sum(item.method == "exact_raw" for item in located.alternatives) == 2


def test_crossing_unique_exact_anchors_degrade_monotonically() -> None:
    first = "Theorem A. Alpha body is unique."
    second = "Theorem B. Beta body is unique."
    markdown = f"{first}\n\n{second}"

    located = _locate(markdown, second, first)

    assert located[0].document_span is None
    assert located[0].alternatives[0].start == len(first) + 2
    assert located[1].document_span == (0, len(first))
    assert located[1].location_method == "exact_raw"


def test_order_incompatible_strong_exact_evidence_vetoes_weaker_tiers() -> None:
    target = "Theorem. Alpha beta gamma."
    token_equivalent = "Theorem Alpha beta gamma"
    neighbor = "Lemma. Accepted neighboring row."
    markdown = "\n\n".join([token_equivalent, neighbor, target])
    locations = _request_locations(
        [
            StatementLocationRequest(target, None),
            StatementLocationRequest(neighbor, None),
        ],
        document_markdown=markdown,
    )

    target_start = markdown.index(target)
    assert locations[0].document_span is None
    assert [
        (alternative.start, alternative.end, alternative.method)
        for alternative in locations[0].alternatives
    ] == [(target_start, target_start + len(target), "exact_raw")]
    assert locations[1].document_span == (
        markdown.index(neighbor),
        markdown.index(neighbor) + len(neighbor),
    )


def test_monotonic_assignment_resets_between_originating_parts() -> None:
    first = "Theorem A. The first source part has one exact statement."
    second = "Theorem B. The second source part has one exact statement."
    markdown = f"{first}\n\n{second}"
    second_start = len(first) + 2
    first_part = _part_scope(
        first,
        document_markdown=markdown,
        part_name="chunk_001.json",
        source_chunk_id="chunk_001",
    )
    second_part = _part_scope(
        second,
        document_markdown=markdown,
        part_name="chunk_002.json",
        source_chunk_id="chunk_002",
        document_start=second_start,
    )

    located = _request_locations(
        [
            StatementLocationRequest(second, second_part),
            StatementLocationRequest(first, first_part),
        ],
        document_markdown=markdown,
    )

    assert [item.document_span for item in located] == [
        (second_start, len(markdown)),
        (0, len(first)),
    ]


def test_unique_ordered_neighbor_narrows_repeated_exact_row() -> None:
    repeated = "Lemma. Every compact metric space is complete."
    neighbor = "Theorem. This unique ordered neighbor separates occurrences."
    markdown = f"{repeated}\n\n{neighbor}\n\n{repeated}"

    located = _locate(markdown, repeated, neighbor)

    assert located[0].document_span == (0, len(repeated))
    neighbor_start = markdown.index(neighbor)
    assert located[1].document_span == (
        neighbor_start,
        neighbor_start + len(neighbor),
    )


def test_outside_part_exact_match_does_not_block_weaker_local_candidate() -> None:
    exact = (
        "Theorem. Every compact metric space admits a finite epsilon net for "
        "each positive epsilon."
    )
    near_local = exact.replace("finite epsilon net", "finite local cover")
    markdown = f"{near_local}\n\n{exact}"
    part = _part_scope(
        near_local,
        document_markdown=markdown,
        part_name="chunk_001.json",
        source_chunk_id="chunk_001",
    )
    [located] = _request_locations(
        [StatementLocationRequest(exact, part)],
        document_markdown=markdown,
    )

    assert located.document_span == (0, len(near_local))
    assert located.location_method == "aligned_two_sided"
    assert all(
        0 <= alternative.start < alternative.end <= len(near_local)
        for alternative in located.alternatives
    )


def test_part_scoped_miss_ignores_exact_statement_and_proof_in_other_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_text = "# Local\nNo matching statement or proof is present here."
    statement = "Theorem. The remote exact statement must remain invisible."
    proof = "Proof. The remote exact proof must remain invisible."
    markdown = f"{local_text}\n\n# Remote\n{statement}\n\n{proof}"
    part = _part_scope(
        local_text,
        document_markdown=markdown,
        part_name="chunk_001.json",
        source_chunk_id="chunk_001",
    )
    original_prepare = statement_location_module.prepare_statement_search_scope
    seen_source_scopes: list[StatementSearchSourceScope | None] = []

    def prepare_spy(context, *, document_markdown, source_scope):
        seen_source_scopes.append(source_scope)
        return original_prepare(
            context,
            document_markdown=document_markdown,
            source_scope=source_scope,
        )

    monkeypatch.setattr(
        statement_location_module,
        "prepare_statement_search_scope",
        prepare_spy,
    )

    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, part, proof)],
        document_markdown=markdown,
    )

    assert seen_source_scopes
    assert all(source_scope is part for source_scope in seen_source_scopes)
    assert row.location.document_span is None
    assert row.location.alternatives == ()
    assert row.statement_atoms == ()
    assert row.proof_location is not None
    assert row.proof_location.document_span is None
    assert row.proof_location.alternatives == ()
    assert row.proof_atoms == ()


def test_exact_hard_anchor_returns_direct_exact_location() -> None:
    statement = "Theorem. Exact source text resolves immediately."

    [located] = _request_locations(
        [StatementLocationRequest(statement, None)],
        document_markdown=statement,
    )

    assert located.document_span == (0, len(statement))
    assert located.location_method == "exact_raw"


def test_competing_case_surfaces_do_not_both_claim_one_occurrence() -> None:
    markdown = "THEOREM. ALPHA BETA GAMMA."

    located = _locate(
        markdown,
        "Theorem. Alpha beta gamma.",
        markdown,
    )

    assert located[0].document_span is None
    assert located[1].document_span == (0, len(markdown))
    assert located[1].location_method == "exact_raw"


def test_distinct_normalized_occurrences_remain_ambiguous() -> None:
    statement = "Alpha Beta"
    markdown = "alpha beta\n\nAlpha   Beta"

    [located] = _request_locations(
        [StatementLocationRequest(statement, None)],
        document_markdown=markdown,
    )

    assert located.document_span is None
    assert located.tie_count == 2
    assert [alternative.method for alternative in located.alternatives] == [
        "exact_normalized",
        "exact_normalized",
    ]


def test_joint_location_resolves_exact_and_approximate_rows() -> None:
    exact = "Theorem. Exact alpha beta gamma."
    source_fuzzy = "Lemma. alpha beta gamma source-only middle clause final omega."
    query_fuzzy = "Lemma. alpha beta gamma final omega."
    markdown = f"{exact}\n\n{source_fuzzy}"
    located = _request_locations(
        [
            StatementLocationRequest(exact, None),
            StatementLocationRequest(query_fuzzy, None),
        ],
        document_markdown=markdown,
    )

    assert located[0].document_span == (0, len(exact))
    assert located[1].document_span is not None


def test_repeated_prefix_rows_and_paragraphs_remain_ambiguous() -> None:
    opening = "Lemma. shared alpha beta gamma delta"
    first = f"{opening} first source-only ending."
    second = f"{opening} second source-only ending."
    llm_text = f"{opening} hallucinated conclusion absent."
    markdown = f"{first}\n\n{second}"

    located = _locate(markdown, llm_text, llm_text)

    assert [item.document_span for item in located] == [None, None]
    assert all(item.tie_count >= 2 for item in located)


@pytest.mark.parametrize(
    ("shape", "token_range", "expected_evidence"),
    [
        ("prefix", range(0, 8), ("ordered_alignment", "matched_interval")),
        ("suffix", range(12, 20), ("matched_interval", "ordered_alignment")),
        ("internal", range(6, 14), ("ordered_alignment", "ordered_alignment")),
    ],
)
def test_exact_statement_fragments_are_tight_unique_and_noncanonical(
    shape: str,
    token_range: range,
    expected_evidence: tuple[str, str],
) -> None:
    statement = " ".join(f"token{index}" for index in range(20))
    fragment = " ".join(f"token{index}" for index in token_range)
    markdown = f"unrelated paragraph\n\n{fragment}\n\ntrailing paragraph"

    [result] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None)],
        document_markdown=markdown,
    )

    start = markdown.index(fragment)
    assert result.location.document_span == (start, start + len(fragment))
    assert result.location.location_method == "weak_interval"
    assert (
        result.location.start_evidence,
        result.location.end_evidence,
    ) == expected_evidence
    assert result.location.tie_count == 1
    assert result.canonical_location is None
    assert result.validation.kind == "partial"


def test_fuzzy_internal_fragment_recovers_tight_raw_boundaries() -> None:
    statement = " ".join(f"token{index}" for index in range(20))
    fragment = " ".join(
        [
            *(f"token{index}" for index in range(5, 10)),
            "ocrnoise",
            *(f"token{index}" for index in range(10, 16)),
        ]
    )
    markdown = f"unrelated\n\n{fragment}\n\ntrailing"

    [result] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None)],
        document_markdown=markdown,
    )

    start = markdown.index(fragment)
    assert result.location.document_span == (start, start + len(fragment))
    assert result.location.location_method == "weak_interval"
    assert result.location.start_evidence == "ordered_alignment"
    assert result.location.end_evidence == "ordered_alignment"
    assert result.location.token_evidence is not None
    assert result.location.token_evidence.candidate_precision >= 0.85
    assert result.canonical_location is None


def test_duplicate_fuzzy_fragments_and_contended_owners_abstain() -> None:
    shared = " ".join(
        [
            *(f"shared{index}" for index in range(5)),
            "ocrnoise",
            *(f"shared{index}" for index in range(5, 11)),
        ]
    )
    first = " ".join(
        [
            *(f"first{index}" for index in range(5)),
            *(f"shared{index}" for index in range(11)),
            *(f"tail{index}" for index in range(4)),
        ]
    )
    second = " ".join(
        [
            *(f"second{index}" for index in range(5)),
            *(f"shared{index}" for index in range(11)),
            *(f"end{index}" for index in range(4)),
        ]
    )

    [duplicate] = _locate(f"{shared}\n\n{shared}", first)
    contended = _locate(shared, first, second)

    assert duplicate.document_span is None
    assert duplicate.tie_count >= 2
    assert [item.document_span for item in contended] == [None, None]


def test_complete_high_ratio_alignment_with_small_insertion_stays_canonical() -> None:
    # Unique Unicode suffixes prevent SequenceMatcher's character-level autojunk
    # heuristic from mistaking the synthetic repeated ASCII prefix for evidence.
    query_tokens = [f"a{chr(0x400 + index)}" for index in range(90)]
    source_tokens = [*query_tokens[:45], "ocr", "heading", "noise", *query_tokens[45:]]
    statement = " ".join(query_tokens)
    markdown = " ".join(source_tokens)

    [result] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None)],
        document_markdown=markdown,
    )

    assert result.location.document_span == (0, len(markdown))
    assert result.location.location_method == "aligned_two_sided"
    assert result.validation.kind == "fuzzy"
    assert result.validation.accepted
    assert result.canonical_location is not None


def test_two_sided_alignment_recovers_source_clause_omitted_in_middle() -> None:
    markdown = (
        "Lemma. alpha beta gamma source-only middle clause one two three "
        "final omega.\n\nProof."
    )
    llm_text = "Lemma. alpha beta gamma final omega."

    location = _request_locations(
        [StatementLocationRequest(llm_text, None, "Proof.")],
        document_markdown=markdown,
    )[0]

    assert location.document_span == (0, markdown.index("\n\nProof"))
    assert location.location_method in {"aligned_two_sided", "bounded_one_sided"}
    assert location.token_evidence is not None
    assert location.matched_ordered_tokens >= 6
    assert location.edit_count == sum(
        (
            location.token_evidence.edits.insertions,
            location.token_evidence.edits.deletions,
            location.token_evidence.edits.substitutions,
        )
    )


def test_leading_and_trailing_omissions_keep_bounded_noncanonical_locations() -> None:
    markdown = (
        "Source leading clause. Lemma alpha beta gamma trailing source clause."
        "\n\nProof."
    )
    [leading] = _request_locations(
        [
            StatementLocationRequest(
                "Lemma alpha beta gamma trailing source clause.", None, "Proof."
            )
        ],
        document_markdown=markdown,
    )
    [trailing] = _request_locations(
        [
            StatementLocationRequest(
                "Source leading clause. Lemma alpha beta gamma", None, "Proof."
            )
        ],
        document_markdown=markdown,
    )

    expected = (0, markdown.index("\n\nProof"))
    assert leading.document_span == expected
    assert trailing.document_span == expected
    assert leading.location_method == "bounded_one_sided"
    assert trailing.location_method == "bounded_one_sided"


def test_unicode_and_latex_math_share_normalized_full_location() -> None:
    markdown = "Proposition. x ∈ A implies x² is bounded."
    statement = r"Proposition. x \in A implies x^2 is bounded."

    [location] = _locate(markdown, statement)
    validation = classify_statement_span_offsets(
        document_markdown=markdown,
        statement_text=statement,
        start=location.document_span[0] if location.document_span else None,
        end=location.document_span[1] if location.document_span else None,
    )

    assert location.location_method == "exact_normalized"
    assert location.document_span == (0, len(markdown))
    assert not validation.accepted
    assert not statement_location_is_canonical(location, validation)


def test_unlocated_immediate_statement_does_not_hide_later_reliable_anchor() -> None:
    first = "Lemma one alpha beta gamma final omega."
    later = "Theorem three has a reliable exact occurrence."
    markdown = f"{first}\n\nUnrelated source.\n\n{later}"

    locations = _locate(
        markdown,
        first,
        "Corollary two is absent from the source.",
        later,
    )

    assert locations[0].document_span == (0, len(first))
    assert locations[1].document_span is None
    assert locations[2].document_span == (markdown.index(later), len(markdown))
    assert locations[0].document_span[1] <= locations[2].document_span[0]


def test_two_sided_candidate_crossing_proof_is_clipped_with_fresh_evidence() -> None:
    prefix = "Lemma. alpha beta gamma delta epsilon zeta eta theta."
    proof = "Proof. The claimed result follows immediately."
    suffix = "Final omega clause closes the extracted statement."
    statement = f"{prefix}\n{suffix}"
    markdown = f"{prefix}\n{proof}\n{suffix}"

    [location] = _request_locations(
        [StatementLocationRequest(statement, None, proof)],
        document_markdown=markdown,
    )

    assert location.document_span == (0, len(prefix))
    assert location.location_method == "bounded_one_sided"
    assert location.end_evidence == "proof_boundary"
    assert location.token_evidence is not None
    context = PreparedStatementSearchContext()
    assert location.token_evidence.candidate_token_count == len(
        context.prepare_query(prefix).token_values
    )
    assert location.token_evidence.edits.insertions == 0
    assert location.token_evidence.edits.deletions == len(
        context.prepare_query(suffix).token_values
    )


def test_exact_candidate_bleeding_into_proof_is_clipped_before_selection() -> None:
    statement_prefix = (
        "Theorem. Alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau."
    )
    proof = "Proof. Therefore the desired conclusion follows immediately."
    markdown = f"{statement_prefix}\n{proof}"
    context = PreparedStatementSearchContext()

    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(markdown, None, proof)],
        document_markdown=markdown,
        search_context=context,
    )

    assert row.location.document_span == (0, len(statement_prefix))
    assert row.location.source_span == (0, len(statement_prefix))
    assert row.location.location_method == "bounded_one_sided"
    assert row.location.start_evidence == "raw_exact"
    assert row.location.end_evidence == "proof_boundary"
    assert row.location.token_evidence is not None
    assert row.location.token_evidence.candidate_token_count == len(
        context.prepare_query(statement_prefix).token_values
    )
    assert row.location.token_evidence.edits.deletions == len(
        context.prepare_query(proof).token_values
    )
    assert markdown[slice(*row.location.document_span)] == statement_prefix
    assert all(atom.span.end <= markdown.index(proof) for atom in row.statement_atoms)


def test_statement_candidate_abutting_proof_boundary_is_unchanged() -> None:
    statement = "Lemma. Alpha beta gamma delta epsilon is established."
    proof = "Proof. Immediate."
    markdown = f"{statement}\n{proof}"

    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None, proof)],
        document_markdown=markdown,
    )

    assert row.location.document_span == (0, len(statement))
    assert row.location.location_method == "exact_raw"
    assert row.location.end_evidence == "raw_exact"


def test_statement_supported_only_inside_its_proof_hazard_is_rejected() -> None:
    statement = "Alpha beta gamma delta epsilon zeta eta theta."
    proof = f"Proof. We restate that {statement} Then the argument finishes."

    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None, proof)],
        document_markdown=proof,
    )

    assert row.location.document_span is None
    assert row.statement_atoms == ()
    assert row.abstention_reason == "proof_hazard_only"


def test_statement_starting_inside_proof_and_ending_after_it_is_rejected() -> None:
    proof = "Proof. Alpha beta gamma delta epsilon establishes the claim."
    tail = "Outside tail tokens conclude the paragraph."
    markdown = f"{proof} {tail}"
    statement = f"Alpha beta gamma delta epsilon establishes the claim. {tail}"

    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None, proof)],
        document_markdown=markdown,
    )

    assert row.location.document_span is None
    assert row.statement_atoms == ()
    assert row.abstention_reason == "proof_hazard_only"


def test_candidate_surrounding_repeated_proof_hazards_keeps_earliest_prefix() -> None:
    prefix = (
        "Theorem. Alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega."
    )
    proof = "Proof. Immediate."
    markdown = f"{prefix}\n{proof}\nBridge clause.\n{proof}"

    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(markdown, None, proof)],
        document_markdown=markdown,
    )

    first_proof_start = markdown.index(proof)
    assert row.location.document_span == (0, first_proof_start - 1)
    assert row.location.end_evidence == "proof_boundary"
    assert all(
        not (atom.span.start < first_proof_start < atom.span.end)
        for atom in row.statement_atoms
    )


def test_proof_clipping_precedes_monotonic_neighbor_selection() -> None:
    first = (
        "Theorem A. Alpha beta gamma delta epsilon zeta eta theta iota kappa "
        "lambda mu nu xi omicron pi rho sigma tau."
    )
    second = "Lemma B. The neighboring result begins at the proof boundary."
    markdown = f"{first}{second}"

    rows = locate_statement_rows_joint(
        [
            StatementLocationRequest(markdown, None, second),
            StatementLocationRequest(second, None),
        ],
        document_markdown=markdown,
    )

    assert rows[0].location.document_span == (0, len(first))
    assert rows[0].location.end_evidence == "proof_boundary"
    assert rows[1].location.document_span == (len(first), len(markdown))


def test_boundary_completion_honors_hazard_start_past_neighbor_bound() -> None:
    first = "Theorem A. alpha beta gamma delta epsilon zeta eta."
    proof_opening = " Proof. Because "
    second = "Lemma B. neighboring result begins."
    proof_tail = " more proof."
    markdown = f"{first}{proof_opening}{second}{proof_tail}"
    proof = f"{proof_opening.strip()}{second}{proof_tail}"

    rows = locate_statement_rows_joint(
        [
            StatementLocationRequest(first, None, proof),
            StatementLocationRequest(second, None),
        ],
        document_markdown=markdown,
    )

    proof_start = markdown.index(proof_opening.strip())
    assert rows[0].location.document_span == (0, len(first))
    assert rows[0].location.document_span[1] <= proof_start


def test_boundary_completion_does_not_expand_left_across_preceding_proof() -> None:
    proof = "Proof. Immediate."
    statement = "Lemma. Alpha beta gamma delta epsilon."
    markdown = f"{proof} {statement}"

    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None, proof)],
        document_markdown=markdown,
    )

    statement_start = markdown.index(statement)
    assert row.location.document_span == (statement_start, len(markdown))
    assert row.location.document_span[0] >= len(proof)


def test_clipped_candidate_without_enough_prefix_support_is_rejected() -> None:
    prefix = "Lemma alpha."
    proof = "Proof. one two three four five six seven eight nine ten."
    markdown = f"{prefix} {proof}"

    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(markdown, None, proof)],
        document_markdown=markdown,
    )

    assert row.location.document_span is None
    assert row.statement_atoms == ()
    assert row.abstention_reason == "unlocated"


def test_current_location_payload_serializes_only_coarse_v5_facts() -> None:
    markdown = "Lemma alpha beta omitted source clause final omega."
    llm_text = "Lemma alpha beta final omega."
    [location] = _locate(markdown, llm_text)
    assert location.document_span is not None
    validation = classify_statement_span_offsets(
        document_markdown=markdown,
        statement_text=llm_text,
        start=location.document_span[0],
        end=location.document_span[1],
    )

    payload = statement_location_payload(location, validation)

    assert payload == {
        "schema_version": "statement-location-v1",
        "text_locations": [],
        "geometry_slices": [],
    }
    assert validation.kind == "mismatch"
    assert json.loads(json.dumps(payload, sort_keys=True)) == payload


def test_two_supported_statement_islands_are_retained_without_their_gap() -> None:
    statement = " ".join(f"token{index}" for index in range(20))
    markdown = " ".join(
        [
            *(f"token{index}" for index in range(8)),
            "noise0",
            "noise1",
            "noise2",
            "noise3",
            *(f"token{index}" for index in range(12, 20)),
        ]
    )

    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None)],
        document_markdown=markdown,
    )

    assert row.canonical_location is None
    assert [atom.fragment_shape for atom in row.statement_atoms] == [
        "prefix",
        "suffix",
    ]
    assert [atom.source_order for atom in row.statement_atoms] == [0, 1]
    assert [atom.span for atom in row.statement_atoms] == [
        TextSpan(0, markdown.index(" noise0")),
        TextSpan(markdown.index("token12"), len(markdown)),
    ]
    assert all(atom.atomic_chunk_protection for atom in row.statement_atoms)
    assert row.statement_atoms[0].span.end < row.statement_atoms[1].span.start
    payload = statement_location_payload(
        row.location,
        row.validation,
        atoms=row.statement_atoms,
    )
    assert [location["span"] for location in payload["text_locations"]] == [
        {"start_offset": 0, "end_offset": markdown.index(" noise0")},
        {"start_offset": markdown.index("token12"), "end_offset": len(markdown)},
    ]
    assert all(
        location["atomic_chunk_protection"] for location in payload["text_locations"]
    )


def test_two_supported_proof_islands_are_retained_without_their_gap() -> None:
    statement = "Theorem 1. Alpha holds."
    proof = " ".join(f"token{index}" for index in range(20))
    proof_fragment = " ".join(
        [
            *(f"token{index}" for index in range(8)),
            "noise0",
            "noise1",
            "noise2",
            "noise3",
            *(f"token{index}" for index in range(12, 20)),
        ]
    )
    markdown = f"{statement}\n\n{proof_fragment}"

    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None, proof)],
        document_markdown=markdown,
    )

    assert row.proof_location is not None
    assert [atom.source_kind for atom in row.proof_atoms] == ["proof", "proof"]
    assert [atom.fragment_shape for atom in row.proof_atoms] == ["prefix", "suffix"]
    assert [atom.source_order for atom in row.proof_atoms] == [0, 1]
    assert row.proof_atoms[0].span.end < row.proof_atoms[1].span.start
    assert all(atom.atomic_chunk_protection for atom in row.proof_atoms)


def test_three_supported_islands_remain_tight_and_source_ordered() -> None:
    statement = " ".join(f"token{index}" for index in range(30))
    markdown = " ".join(
        [
            *(f"token{index}" for index in range(8)),
            "noise0",
            "noise1",
            "noise2",
            *(f"token{index}" for index in range(11, 19)),
            "noise3",
            "noise4",
            "noise5",
            *(f"token{index}" for index in range(22, 30)),
        ]
    )

    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None)],
        document_markdown=markdown,
    )

    assert row.canonical_location is None
    assert [atom.fragment_shape for atom in row.statement_atoms] == [
        "prefix",
        "internal",
        "suffix",
    ]
    assert [atom.source_order for atom in row.statement_atoms] == [0, 1, 2]
    assert all(atom.atomic_chunk_protection for atom in row.statement_atoms)
    assert all(
        first.span.end < second.span.start
        for first, second in zip(row.statement_atoms, row.statement_atoms[1:])
    )


def test_ambiguous_internal_island_is_omitted_without_erasing_safe_siblings() -> None:
    statement = " ".join(f"token{index}" for index in range(30))
    repeated_internal = [f"token{index}" for index in range(11, 19)]
    markdown = " ".join(
        [
            *(f"token{index}" for index in range(8)),
            "noise0",
            "noise1",
            "noise2",
            *repeated_internal,
            "noise3",
            "noise4",
            "noise5",
            *(f"token{index}" for index in range(22, 30)),
            "tailnoise",
            *repeated_internal,
        ]
    )

    [row] = locate_statement_rows_joint(
        [StatementLocationRequest(statement, None)],
        document_markdown=markdown,
    )

    assert [atom.fragment_shape for atom in row.statement_atoms] == [
        "prefix",
        "suffix",
    ]
    assert [atom.source_order for atom in row.statement_atoms] == [0, 2]
    assert all(atom.atomic_chunk_protection for atom in row.statement_atoms)


def _atom_conflict_row(
    *,
    scope,
    statement_text: str,
    statement_atom: StatementLocationAtom | None = None,
    proof_text: str | None = None,
    proof_atom: StatementLocationAtom | None = None,
) -> StatementRowLocationResult:
    location = SpanLocationEvidence(
        source_span=(
            (
                statement_atom.span.start - scope.document_start,
                statement_atom.span.end - scope.document_start,
            )
            if statement_atom is not None
            else None
        ),
        document_span=(
            (statement_atom.span.start, statement_atom.span.end)
            if statement_atom is not None
            else None
        ),
        location_method=statement_atom.method
        if statement_atom is not None
        else "unlocated",
        start_evidence=(
            statement_atom.start_evidence if statement_atom is not None else "none"
        ),
        end_evidence=(
            statement_atom.end_evidence if statement_atom is not None else "none"
        ),
    )
    validation = classify_statement_span_offsets(
        document_markdown=scope.raw_text,
        statement_text=statement_text,
        start=location.document_span[0] if location.document_span else None,
        end=location.document_span[1] if location.document_span else None,
    )
    canonical = CanonicalStatementLocation.admit(location, validation)
    return StatementRowLocationResult(
        statement_text=statement_text,
        location=location,
        validation=validation,
        canonical_location=canonical,
        prepared_scope=scope,
        proof_text=proof_text,
        statement_atoms=(statement_atom,) if statement_atom is not None else (),
        proof_atoms=(proof_atom,) if proof_atom is not None else (),
    )


def _canonical_statement_atom(start: int, end: int) -> StatementLocationAtom:
    return StatementLocationAtom(
        source_kind="statement",
        span=TextSpan(start, end),
        method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
        canonical=True,
        fragment_shape=None,
        source_order=0,
        tie_count=0,
    )


def _weak_proof_atom(start: int, end: int) -> StatementLocationAtom:
    return StatementLocationAtom(
        source_kind="proof",
        span=TextSpan(start, end),
        method="weak_interval",
        start_evidence="ordered_alignment",
        end_evidence="ordered_alignment",
        canonical=False,
        fragment_shape=None,
        source_order=0,
    )


def test_same_part_canonical_statement_subtracts_only_supported_proof_overlap() -> None:
    left = "p0 p1 p2 p3 p4 p5"
    statement = "Theorem two canonical statement"
    right = "p6 p7 p8 p9 p10 p11"
    markdown = f"{left} {statement} {right}"
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="part:shared:0",
        raw_text=markdown,
        document_start=0,
    )
    statement_start = markdown.index(statement)
    statement_end = statement_start + len(statement)
    proof_row = _atom_conflict_row(
        scope=scope,
        statement_text="Unlocated proof owner.",
        proof_text=f"{left} {right}",
        proof_atom=_weak_proof_atom(0, len(markdown)),
    )
    statement_row = _atom_conflict_row(
        scope=scope,
        statement_text=statement,
        statement_atom=_canonical_statement_atom(statement_start, statement_end),
    )

    resolved = resolve_part_local_atom_conflicts(
        [proof_row, statement_row],
        context=context,
    )

    assert [atom.span for atom in resolved[0].proof_atoms] == [
        TextSpan(0, statement_start),
        TextSpan(statement_end, len(markdown)),
    ]
    assert [atom.fragment_shape for atom in resolved[0].proof_atoms] == [
        "prefix",
        "suffix",
    ]
    assert resolved[1].statement_atoms == (statement_row.statement_atoms[0],)


def test_cross_part_overlapping_atoms_do_not_contend() -> None:
    left = "p0 p1 p2 p3 p4 p5"
    statement = "Theorem two canonical statement"
    right = "p6 p7 p8 p9 p10 p11"
    markdown = f"{left} {statement} {right}"
    context = PreparedStatementSearchContext()
    proof_scope = context.prepare_scope(
        scope_id="part:proof:0",
        raw_text=markdown,
        document_start=0,
    )
    statement_scope = context.prepare_scope(
        scope_id="part:statement:1",
        raw_text=markdown,
        document_start=0,
    )
    statement_start = markdown.index(statement)
    statement_end = statement_start + len(statement)
    proof_atom = _weak_proof_atom(0, len(markdown))
    proof_row = _atom_conflict_row(
        scope=proof_scope,
        statement_text="Unlocated proof owner.",
        proof_text=f"{left} {right}",
        proof_atom=proof_atom,
    )
    statement_row = _atom_conflict_row(
        scope=statement_scope,
        statement_text=statement,
        statement_atom=_canonical_statement_atom(statement_start, statement_end),
    )

    resolved = resolve_part_local_atom_conflicts(
        [proof_row, statement_row],
        context=context,
    )

    assert resolved[0].proof_atoms == (proof_atom,)
    assert resolved[1].statement_atoms == statement_row.statement_atoms


def test_unsupported_proof_residual_is_omitted_without_erasing_safe_sibling() -> None:
    left = "p0 p1 p2 p3 p4"
    statement = "Theorem two canonical statement"
    right = "p5 p6 p7 p8 p9 p10"
    markdown = f"{left} {statement} {right}"
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="part:shared:0",
        raw_text=markdown,
        document_start=0,
    )
    statement_start = markdown.index(statement)
    statement_end = statement_start + len(statement)
    proof_row = _atom_conflict_row(
        scope=scope,
        statement_text="Unlocated proof owner.",
        proof_text=f"{left} {right}",
        proof_atom=_weak_proof_atom(0, len(markdown)),
    )
    statement_row = _atom_conflict_row(
        scope=scope,
        statement_text=statement,
        statement_atom=_canonical_statement_atom(statement_start, statement_end),
    )

    resolved = resolve_part_local_atom_conflicts(
        [proof_row, statement_row],
        context=context,
    )

    assert [atom.span for atom in resolved[0].proof_atoms] == [
        TextSpan(statement_end, len(markdown))
    ]


def test_full_coverage_omits_weak_proof_but_same_owner_overlap_is_unchanged() -> None:
    markdown = "p0 p1 p2 p3 p4 p5"
    context = PreparedStatementSearchContext()
    scope = context.prepare_scope(
        scope_id="part:shared:0",
        raw_text=markdown,
        document_start=0,
    )
    proof_atom = _weak_proof_atom(0, len(markdown))
    statement_atom = _canonical_statement_atom(0, len(markdown))
    proof_row = _atom_conflict_row(
        scope=scope,
        statement_text="Unlocated proof owner.",
        proof_text=markdown,
        proof_atom=proof_atom,
    )
    statement_row = _atom_conflict_row(
        scope=scope,
        statement_text=markdown,
        statement_atom=statement_atom,
    )
    same_owner = _atom_conflict_row(
        scope=scope,
        statement_text=markdown,
        statement_atom=statement_atom,
        proof_text=markdown,
        proof_atom=proof_atom,
    )

    different_owners = resolve_part_local_atom_conflicts(
        [proof_row, statement_row],
        context=context,
    )
    own_overlap = resolve_part_local_atom_conflicts([same_owner], context=context)

    assert different_owners[0].proof_atoms == ()
    assert different_owners[1].statement_atoms == (statement_atom,)
    assert own_overlap[0].proof_atoms == (proof_atom,)


def test_atom_overflow_retains_canonical_then_source_order_without_raising(
    caplog: pytest.LogCaptureFixture,
) -> None:
    atoms = [
        StatementLocationAtom(
            source_kind="statement",
            span=TextSpan(index * 2, index * 2 + 1),
            method="weak_interval",
            start_evidence="matched_interval",
            end_evidence="matched_interval",
            canonical=False,
            fragment_shape="internal",
            source_order=index,
        )
        for index in range(MAX_LOCATION_EVIDENCE_ATOMS + 1)
    ]
    canonical = _canonical_statement_atom(100, 110)

    with caplog.at_level("WARNING"):
        retained = normalize_statement_location_atoms([*atoms, canonical])

    assert len(retained) == MAX_LOCATION_EVIDENCE_ATOMS
    assert canonical in retained
    assert {atom.source_order for atom in retained if not atom.canonical} == set(
        range(MAX_LOCATION_EVIDENCE_ATOMS - 1)
    )
    assert "overflow_count=2" in caplog.text


def test_candidate_work_limit_is_observable() -> None:
    statement = "common anchor alpha beta gamma delta"
    markdown = " | ".join([statement] * 300)

    [location] = _locate(markdown, "common anchor alpha beta changed delta")

    assert location.document_span is None
    assert location.alternatives
    assert location.tie_count > 1
    assert location.candidate_truncated


def _guard_location(
    *,
    source_token_count: int = 20,
    start_evidence: str = "ordered_alignment",
    end_evidence: str = "matched_interval",
    tie_count: int = 1,
) -> SpanLocationEvidence:
    return SpanLocationEvidence(
        source_span=(0, 10),
        document_span=(0, 10),
        location_method="weak_interval",
        start_evidence=start_evidence,
        end_evidence=end_evidence,
        token_evidence=collect_token_evidence(
            [f"source-{index}" for index in range(source_token_count)],
            [f"candidate-{index}" for index in range(source_token_count)],
        ),
        tie_count=tie_count,
    )


def test_short_mismatch_without_structural_bounds_retains_ineligible_span() -> None:
    validation = classify_statement_span_text(
        ocr_slice="omega delta",
        statement_text="alpha beta",
    )

    guarded = apply_statement_highlight_safety_guard(_guard_location(), validation)

    assert validation.kind == "mismatch"
    assert guarded.document_span == (0, 10)
    assert guarded.best_effort_eligible is False
    assert guarded.anomalies == (SHORT_MISMATCH_UNBOUNDED_ANOMALY,)
    payload = statement_location_payload(guarded, validation)
    assert payload["text_locations"] == []
    assert payload["geometry_slices"] == []


@pytest.mark.parametrize(
    ("location", "ocr_slice", "statement_text"),
    [
        (_guard_location(source_token_count=21), "omega delta", "alpha beta"),
        (_guard_location(), "alpha", "alpha beta gamma"),
        (
            _guard_location(start_evidence="paragraph_boundary"),
            "omega delta",
            "alpha beta",
        ),
        (
            _guard_location(end_evidence="next_statement"),
            "omega delta",
            "alpha beta",
        ),
    ],
)
def test_statement_highlight_guard_requires_all_three_conditions(
    location: SpanLocationEvidence,
    ocr_slice: str,
    statement_text: str,
) -> None:
    validation = classify_statement_span_text(
        ocr_slice=ocr_slice,
        statement_text=statement_text,
    )

    guarded = apply_statement_highlight_safety_guard(location, validation)

    assert guarded.best_effort_eligible is True
    assert SHORT_MISMATCH_UNBOUNDED_ANOMALY not in guarded.anomalies


@pytest.mark.parametrize("tie_count", [1, 4])
def test_statement_highlight_guard_does_not_depend_on_candidate_ties(
    tie_count: int,
) -> None:
    validation = classify_statement_span_text(
        ocr_slice="omega delta",
        statement_text="alpha beta",
    )

    guarded = apply_statement_highlight_safety_guard(
        _guard_location(tie_count=tie_count),
        validation,
    )

    assert guarded.best_effort_eligible is False


def test_statement_highlight_guard_leaves_canonical_and_proof_policies_unchanged() -> (
    None
):
    canonical = SpanLocationEvidence(
        source_span=(0, 10),
        document_span=(0, 10),
        location_method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
        token_evidence=collect_token_evidence(["alpha", "beta"], ["alpha", "beta"]),
    )
    exact = classify_statement_span_text(
        ocr_slice="alpha beta",
        statement_text="alpha beta",
    )
    mismatch = classify_statement_span_text(
        ocr_slice="omega delta",
        statement_text="alpha beta",
    )

    assert apply_statement_highlight_safety_guard(canonical, exact).best_effort_eligible
    assert statement_location_is_canonical(canonical, exact)
    proof_location = _guard_location()
    proof_atom = StatementLocationAtom(
        source_kind="proof",
        span=TextSpan(*proof_location.document_span),
        method=proof_location.location_method,
        start_evidence=proof_location.start_evidence,
        end_evidence=proof_location.end_evidence,
        canonical=False,
        fragment_shape=None,
        source_order=0,
        tie_count=proof_location.tie_count,
    )
    proof_payload = statement_location_payload(
        proof_location,
        mismatch,
        highlight_scope="proof",
        atoms=(proof_atom,),
    )
    assert proof_payload["text_locations"][0]["atomic_chunk_protection"] is True
    assert proof_payload["text_locations"][0]["role"] == "best_effort"


def test_atomic_chunk_protection_requires_unique_untruncated_evidence() -> None:
    tied = StatementLocationAtom(
        source_kind="statement",
        span=TextSpan(0, 10),
        method="weak_interval",
        start_evidence="ordered_alignment",
        end_evidence="matched_interval",
        canonical=False,
        fragment_shape=None,
        source_order=0,
        tie_count=2,
    )
    truncated = replace(tied, tie_count=1, candidate_truncated=True)

    assert tied.atomic_chunk_protection is False
    assert truncated.atomic_chunk_protection is False


@pytest.mark.parametrize("separate_scopes", [False, True])
def test_iterative_search_reuses_unchanged_intervals_and_recomputes_changed_ones(
    monkeypatch: pytest.MonkeyPatch, separate_scopes: bool
) -> None:
    from collections import Counter

    statement = " ".join(f"token{index}" for index in range(20))
    fragment = " ".join(
        [
            *(f"token{index}" for index in range(5, 10)),
            "ocrnoise",
            *(f"token{index}" for index in range(10, 16)),
        ]
    )
    missing = "absent unknown nonexistent nowhere missing words entirely"
    preamble = "unrelated introductory paragraph"
    markdown = f"{preamble}\n\n{fragment}"
    if separate_scopes:
        first_scope = _part_scope(
            preamble, document_markdown=markdown, part_name="first"
        )
        second_scope = _part_scope(
            fragment,
            document_markdown=markdown,
            part_name="second",
            document_start=markdown.index(fragment),
        )
    else:
        first_scope = second_scope = None
    requests = [
        StatementLocationRequest(missing, first_scope),
        StatementLocationRequest(statement, second_scope),
    ]
    # Independently located rows provide the complete evidence/atom expectation.
    expected = [
        locate_statement_rows_joint([request], document_markdown=markdown)[0]
        for request in requests
    ]
    searches = Counter()
    intervals = []
    original_search = statement_location_module.enumerate_statement_recovery_candidates
    original_interval = statement_location_module._permitted_local_interval

    def track_search(scope, query, **kwargs):
        if query.raw_text == missing:
            searches[
                (kwargs.get("tiers"), kwargs.get("start_at", 0), kwargs.get("end_at"))
            ] += 1
        return original_search(scope, query, **kwargs)

    def track_interval(index, scope, selected, **kwargs):
        interval = original_interval(index, scope, selected, **kwargs)
        if index == 0:
            intervals.append(interval)
        return interval

    monkeypatch.setattr(
        statement_location_module,
        "enumerate_statement_recovery_candidates",
        track_search,
    )
    monkeypatch.setattr(
        statement_location_module, "_permitted_local_interval", track_interval
    )
    actual = locate_statement_rows_joint(requests, document_markdown=markdown)

    assert [row.location for row in actual] == [row.location for row in expected]
    assert [row.statement_atoms for row in actual] == [
        row.statement_atoms for row in expected
    ]
    assert actual[0].location.document_span is None
    assert actual[1].location.document_span == (markdown.index(fragment), len(markdown))
    fuzzy = frozenset({"semi_global", "fuzzy_fragment"})
    fuzzy_searches = {key: count for key, count in searches.items() if key[0] == fuzzy}
    assert len(fuzzy_searches) == (1 if separate_scopes else 2)
    assert set(fuzzy_searches.values()) == {1}
    if separate_scopes:
        assert len(intervals) >= 3
        assert len(set(intervals)) == 1
    else:
        assert {key[1:] for key in fuzzy_searches} == {
            (0, len(markdown)),
            (0, markdown.index(fragment)),
        }
