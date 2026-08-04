from uuid import uuid4
from types import SimpleNamespace

import pytest

from app.documents.regions import AppLineRegion, AppPdfRegion
from app.statement_index.builder import (
    StatementIndexInput,
    build_statement_label_drafts,
    build_statement_row_drafts,
    link_statement_graph,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.location_evidence import (
    STATEMENT_LOCATION_SCHEMA_VERSION,
    StatementLocationEvidence,
)
from app.statement_index.sanitization import AppResolvedStatements
from app.statement_index.repository import serialize_statement_index_record
from app.statement_index.sanitization import validate_statement_location_payload
from doc_processing.extraction.statement_location import (
    LocatedSpan,
    statement_location_audit_payload,
)
from doc_processing.statement_location_contracts import (
    BOUNDARY_EVIDENCE_VALUES,
    SHORT_MISMATCH_UNBOUNDED_ANOMALY,
    STATEMENT_LOCATION_METHODS,
    STRUCTURAL_PAGE_GAP_ANOMALY,
)
from doc_processing.statement_span_validation import classify_statement_span_text
from doc_processing.text_spans import TextSpan


def _statement_input(
    resolved_statements_json: dict,
    *,
    ocr_markdown: str = "Lemma 1.",
) -> StatementIndexInput:
    return StatementIndexInput(
        app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
            resolved_statements_json
        ),
        ocr_markdown=ocr_markdown,
    )


def _valid_statement(**overrides: object) -> dict[str, object]:
    statement: dict[str, object] = {
        "index": 0,
        "type": "Lemma",
        "author_label": "1",
        "system_number": "1",
        "statement": "Lemma 1.",
    }
    statement.update(overrides)
    return statement


def _location_evidence(*, canonical: bool) -> dict[str, object]:
    return {
        "schema_version": "statement-location-audit-v1",
        "policy_id": "statement-location-ordered-v1",
        "normalization_profile_id": "statement-offset-tokens-v1",
        "located_span": {
            "alternatives": [],
            "anomalies": [],
            "candidate_truncated": False,
            "diagnostics": {
                "edit_count": 0 if canonical else 1,
                "matched_ordered_tokens": 2,
                "missing_source_tokens": 0 if canonical else 1,
                "source_token_count": 2 if canonical else 3,
                "unexplained_markdown_tokens": 0,
            },
            "end_evidence": "raw_exact" if canonical else "part_boundary",
            "start": 0,
            "end": 8,
            "location_method": "exact_raw" if canonical else "bounded_one_sided",
            "start_evidence": "raw_exact" if canonical else "prefix_anchor",
            "structural_bounds": None if canonical else {"start": 0, "end": 8},
            "tie_count": 1,
        },
        "content_validation": {
            "accepted": canonical,
            "candidate_precision": 1.0 if canonical else None,
            "character_similarity": 1.0 if canonical else None,
            "classification": "exact" if canonical else "partial",
            "length_ratio": 1.0 if canonical else 0.5,
            "reason": None if canonical else "length ratio below accepted range",
            "source_recall": 1.0 if canonical else None,
            "strict_validation_kind": "exact" if canonical else "partial",
        },
        "consumer_eligibility": {
            "best_effort_highlight": True,
            "canonical_offsets": canonical,
        },
    }


def test_build_statement_row_drafts_keeps_estimates_separate_from_canonical() -> None:
    canonical = _location_evidence(canonical=True)
    approximate = _location_evidence(canonical=False)
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    _valid_statement(
                        markdown_start_offset=0,
                        markdown_end_offset=8,
                        statement_location=canonical,
                    ),
                    _valid_statement(
                        index=1,
                        author_label="2",
                        system_number="2",
                        statement_location=approximate,
                    ),
                ]
            }
        )
    )

    assert drafts[0].markdown_start_offset == 0
    assert drafts[0].statement_location == StatementLocationEvidence(
        estimated_span=TextSpan(0, 8),
        method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
    )
    assert drafts[1].markdown_start_offset is None
    assert drafts[1].statement_location == StatementLocationEvidence(
        estimated_span=TextSpan(0, 8),
        method="bounded_one_sided",
        start_evidence="prefix_anchor",
        end_evidence="part_boundary",
    )
    assert drafts[1].statement_location.to_payload() == {
        "schema_version": STATEMENT_LOCATION_SCHEMA_VERSION,
        "policy_id": "statement-location-ordered-v1",
        "estimated_span": {"start_offset": 0, "end_offset": 8},
        "method": "bounded_one_sided",
        "boundary_evidence": {"start": "prefix_anchor", "end": "part_boundary"},
        "anomalies": [],
    }


def test_statement_location_evidence_rejects_malformed_or_inconsistent_payload() -> (
    None
):
    malformed = _location_evidence(canonical=False)
    malformed.pop("policy_id")
    with pytest.raises(StatementIndexContractError, match="field vocabulary"):
        build_statement_row_drafts(
            _statement_input(
                {"statements": [_valid_statement(statement_location=malformed)]}
            )
        )

    with pytest.raises(StatementIndexContractError, match="agree with canonical"):
        build_statement_row_drafts(
            _statement_input(
                {
                    "statements": [
                        _valid_statement(
                            markdown_start_offset=0,
                            markdown_end_offset=8,
                            statement_location=_location_evidence(canonical=False),
                        )
                    ]
                }
            )
        )

    malformed_method = _location_evidence(canonical=False)
    malformed_method["located_span"]["location_method"] = "magic"
    with pytest.raises(StatementIndexContractError, match="location method"):
        build_statement_row_drafts(
            _statement_input(
                {"statements": [_valid_statement(statement_location=malformed_method)]}
            )
        )

    malformed_boundary = _location_evidence(canonical=False)
    malformed_boundary["located_span"]["start_evidence"] = "magic"
    with pytest.raises(StatementIndexContractError, match="boundary evidence"):
        build_statement_row_drafts(
            _statement_input(
                {
                    "statements": [
                        _valid_statement(statement_location=malformed_boundary)
                    ]
                }
            )
        )


@pytest.mark.parametrize("method", sorted(STATEMENT_LOCATION_METHODS))
def test_every_location_method_survives_raw_admission_and_compact_hydration(
    method: str,
) -> None:
    audit = _location_evidence(canonical=False)
    located_span = audit["located_span"]
    located_span["location_method"] = method
    if method == "unlocated":
        located_span.update(
            {
                "start": None,
                "end": None,
                "start_evidence": "none",
                "end_evidence": "none",
                "structural_bounds": None,
            }
        )
        audit["consumer_eligibility"]["best_effort_highlight"] = False

    admitted = validate_statement_location_payload(
        audit,
        statement_index=3,
        field_name="statement_location",
    )

    assert admitted is not None
    assert admitted.method == method
    assert (
        validate_statement_location_payload(
            admitted.to_payload(),
            statement_index=3,
            field_name="statement_location",
        )
        == admitted
    )


@pytest.mark.parametrize("evidence", sorted(BOUNDARY_EVIDENCE_VALUES))
def test_every_boundary_evidence_survives_raw_admission_and_compact_hydration(
    evidence: str,
) -> None:
    audit = _location_evidence(canonical=False)
    audit["located_span"]["start_evidence"] = evidence
    audit["located_span"]["end_evidence"] = evidence

    admitted = validate_statement_location_payload(
        audit,
        statement_index=3,
        field_name="statement_location",
    )

    assert admitted is not None
    assert admitted.start_evidence == evidence
    assert admitted.end_evidence == evidence
    assert (
        validate_statement_location_payload(
            admitted.to_payload(),
            statement_index=3,
            field_name="statement_location",
        )
        == admitted
    )


def test_producer_audit_round_trips_through_admission_and_compact_payload() -> None:
    text = "Lemma 1."
    location = LocatedSpan(
        source_span=(0, len(text)),
        document_span=(0, len(text)),
        location_method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
    )
    audit = statement_location_audit_payload(
        location,
        classify_statement_span_text(ocr_slice=text, statement_text=text),
    )

    admitted = validate_statement_location_payload(
        audit,
        statement_index=0,
        field_name="statement_location",
        canonical_offsets_present=True,
    )

    assert admitted is not None
    assert (
        validate_statement_location_payload(
            admitted.to_payload(),
            statement_index=0,
            field_name="statement_location",
        )
        == admitted
    )


@pytest.mark.parametrize(
    ("span", "method", "anomalies", "expected"),
    [
        (None, "unlocated", (), False),
        (TextSpan(1, 4), "weak_interval", (), True),
        (TextSpan(1, 4), "weak_interval", (STRUCTURAL_PAGE_GAP_ANOMALY,), False),
        (
            TextSpan(1, 4),
            "weak_interval",
            (SHORT_MISMATCH_UNBOUNDED_ANOMALY,),
            False,
        ),
        (TextSpan(1, 4), "weak_interval", ("large_page_extent",), True),
    ],
)
def test_rich_and_compact_locations_share_best_effort_eligibility(
    span: TextSpan | None,
    method: str,
    anomalies: tuple[str, ...],
    expected: bool,
) -> None:
    start_evidence = "none" if method == "unlocated" else "prefix_anchor"
    end_evidence = "none" if method == "unlocated" else "matched_interval"
    rich = LocatedSpan(
        source_span=None,
        document_span=(span.start, span.end) if span is not None else None,
        location_method=method,
        start_evidence=start_evidence,
        end_evidence=end_evidence,
        anomalies=anomalies,
    )
    compact = StatementLocationEvidence(
        estimated_span=span,
        method=method,
        start_evidence=start_evidence,
        end_evidence=end_evidence,
        anomalies=anomalies,
    )

    assert rich.best_effort_eligible is expected
    assert compact.best_effort_eligible is expected


def test_compact_location_evidence_decodes_deterministically() -> None:
    evidence = StatementLocationEvidence(
        estimated_span=TextSpan(2, 9),
        method="weak_interval",
        start_evidence="prefix_anchor",
        end_evidence="matched_interval",
        anomalies=("large_page_extent",),
    )

    assert (
        validate_statement_location_payload(
            None,
            statement_index=3,
            field_name="statement_location",
        )
        is None
    )
    assert (
        validate_statement_location_payload(
            evidence.to_payload(),
            statement_index=3,
            field_name="statement_location",
        )
        == evidence
    )

    pipeline_v2 = _location_evidence(canonical=True)
    pipeline_v2["schema_version"] = "statement-location-audit-v2"
    assert validate_statement_location_payload(
        pipeline_v2,
        statement_index=3,
        field_name="statement_location",
        canonical_offsets_present=True,
    ) == StatementLocationEvidence(
        estimated_span=TextSpan(0, 8),
        method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
    )

    unknown = evidence.to_payload()
    unknown["schema_version"] = "statement-location-v999"
    with pytest.raises(StatementIndexContractError, match="unsupported schema"):
        validate_statement_location_payload(
            unknown,
            statement_index=3,
            field_name="statement_location",
        )

    partial = evidence.to_payload()
    partial.pop("boundary_evidence")
    with pytest.raises(StatementIndexContractError, match="field vocabulary"):
        validate_statement_location_payload(
            partial,
            statement_index=3,
            field_name="statement_location",
        )


def test_unsafe_statement_highlight_anomaly_survives_audit_and_compact_payloads() -> (
    None
):
    audit = _location_evidence(canonical=False)
    audit["located_span"]["start_evidence"] = "ordered_alignment"
    audit["located_span"]["end_evidence"] = "matched_interval"
    audit["located_span"]["anomalies"] = ["short_mismatch_without_structural_bounds"]
    audit["content_validation"].update(
        {
            "classification": "mismatch",
            "strict_validation_kind": "mismatch",
        }
    )
    audit["consumer_eligibility"]["best_effort_highlight"] = False

    decoded = validate_statement_location_payload(
        audit,
        statement_index=3,
        field_name="statement_location",
    )

    assert decoded is not None
    assert decoded.estimated_span == TextSpan(0, 8)
    assert decoded.best_effort_eligible is False
    assert decoded.anomalies == ("short_mismatch_without_structural_bounds",)
    assert (
        validate_statement_location_payload(
            decoded.to_payload(),
            statement_index=3,
            field_name="statement_location",
        )
        == decoded
    )


def test_repository_hydrates_legacy_location_without_fabricating_missing_evidence() -> (
    None
):
    row = SimpleNamespace(
        id=uuid4(),
        document_id=uuid4(),
        statement_index=0,
        statement_type="Lemma",
        system_number="1",
        statement_text="Lemma 1.",
        statement_text_origin="llm",
        markdown_start_offset=0,
        markdown_end_offset=8,
        markdown_start_line=1,
        markdown_end_line=1,
        page_start_index=None,
        page_end_index=None,
        page_indices_json=[],
        pdf_regions_json=[],
        line_regions_json=[],
        proof_text=None,
        proof_markdown_start_offset=None,
        proof_markdown_end_offset=None,
        proof_markdown_start_line=None,
        proof_markdown_end_line=None,
        proof_page_start_index=None,
        proof_page_end_index=None,
        proof_page_indices_json=[],
        proof_pdf_regions_json=[],
        proof_line_regions_json=[],
        statement_location_json=_location_evidence(canonical=True),
        proof_location_json=None,
        body_repair_json=None,
        author_label=None,
        labels=[],
        equations=[],
        references=[],
        used_by=[],
    )

    record = serialize_statement_index_record(row)

    assert record.statement_location == StatementLocationEvidence(
        estimated_span=TextSpan(0, 8),
        method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
    )
    assert record.proof_location is None


def test_build_statement_row_draft_accepts_proof_before_statement() -> None:
    # Synthetic prose and numbering preserve the proof-before-statement and
    # dotted-author-label shapes without depending on a published text.
    proof = "An earlier synthetic calculation establishes the sample claim."
    statement = "Corollary 8.4.3. Every sample widget has exactly one marker."
    markdown = f"{proof}\n{statement}"
    statement_start = markdown.index(statement)

    [draft] = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    _valid_statement(
                        index=0,
                        type="Corollary",
                        author_label="8.4.3",
                        statement=statement,
                        proof=proof,
                        markdown_start_offset=statement_start,
                        markdown_end_offset=statement_start + len(statement),
                        proof_markdown_start_offset=0,
                        proof_markdown_end_offset=len(proof),
                    )
                ]
            },
            ocr_markdown=markdown,
        )
    )

    assert draft.proof_markdown_start_offset == 0
    assert draft.proof_markdown_end_offset == len(proof)
    assert draft.markdown_start_offset == statement_start
    assert draft.proof_markdown_end_offset < draft.markdown_start_offset


def test_build_statement_row_drafts_normalizes_offsets_regions_and_lines() -> None:
    lemma_statement = "Lemma 1. First line.\nSecond statement line."
    lemma_proof = "Proof of Lemma 1. First step.\nSecond proof step."
    theorem_statement = "Theorem 2. B."
    markdown = f"{lemma_statement}\n{lemma_proof}\n\n{theorem_statement}"
    proof_start = markdown.index(lemma_proof)
    theorem_start = markdown.index(theorem_statement)
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    _valid_statement(
                        index=0,
                        statement=lemma_statement,
                        proof=lemma_proof,
                        markdown_start_offset=0,
                        markdown_end_offset=len(lemma_statement) + 1,
                        pdf_regions=[
                            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
                        ],
                        line_regions=[{"page_index": 0, "global_line_index": 3}],
                        proof_markdown_start_offset=proof_start,
                        proof_markdown_end_offset=proof_start + len(lemma_proof),
                        proof_pdf_regions=[{"page_index": 1, "bbox_2d": [5, 6, 7, 8]}],
                        proof_line_regions=[
                            {"page_index": 1, "block_index": 0, "line_index": 2}
                        ],
                    ),
                    _valid_statement(
                        index=1,
                        type="Theorem",
                        author_label="2",
                        statement=theorem_statement,
                        markdown_start_offset=theorem_start,
                        markdown_end_offset=theorem_start + len(theorem_statement),
                        pdf_regions=[{"page_index": 2, "bbox_2d": [2, 3, 4, 5]}],
                    ),
                ]
            },
            ocr_markdown=markdown,
        )
    )

    assert len(drafts) == 2
    lemma = drafts[0]
    assert lemma.statement_index == 0
    assert lemma.markdown_start_offset == 0
    assert lemma.markdown_end_offset == len(lemma_statement) + 1
    assert markdown[lemma.markdown_end_offset - 1] == "\n"
    assert lemma.markdown_start_line == 1
    assert lemma.markdown_end_line == 2
    assert lemma.page_indices == [0]
    assert lemma.pdf_regions == [
        AppPdfRegion(page_index=0, bbox_2d=(1.0, 2.0, 3.0, 4.0))
    ]
    assert lemma.line_regions == [
        AppLineRegion(page_index=0, bbox_2d=None, global_line_index=3)
    ]
    assert lemma.proof_markdown_start_offset == proof_start
    assert lemma.proof_markdown_end_offset == proof_start + len(lemma_proof)
    assert lemma.proof_markdown_start_line == 3
    assert lemma.proof_markdown_end_line == 4
    assert lemma.proof_page_indices == [1]
    assert lemma.proof_pdf_regions == [
        AppPdfRegion(page_index=1, bbox_2d=(5.0, 6.0, 7.0, 8.0))
    ]
    assert lemma.proof_line_regions == [
        AppLineRegion(page_index=1, bbox_2d=None, block_index=0, line_index=2)
    ]

    theorem = drafts[1]
    assert theorem.statement_index == 1
    assert theorem.markdown_start_offset == theorem_start
    assert theorem.markdown_start_line == 6
    assert theorem.markdown_end_line == 6
    assert theorem.page_indices == [2]


def test_build_statement_row_drafts_derives_page_fields_from_regions() -> None:
    statement_input = _statement_input(
        {
            "statements": [
                _valid_statement(
                    page_start_index=99,
                    page_end_index=100,
                    page_indices=[99, 100],
                    pdf_regions=[{"page_index": 2, "bbox_2d": [1, 2, 3, 4]}],
                    proof_page_start_index=77,
                    proof_page_end_index=78,
                    proof_page_indices=[77, 78],
                    proof_line_regions=[
                        {"page_index": 3, "block_index": 0, "line_index": 1}
                    ],
                )
            ]
        }
    )
    draft = build_statement_row_drafts(statement_input)[0]

    assert draft.page_start_index == 2
    assert draft.page_end_index == 2
    assert draft.page_indices == [2]
    assert draft.proof_page_start_index == 3
    assert draft.proof_page_end_index == 3
    assert draft.proof_page_indices == [3]


def test_build_statement_row_drafts_accepts_line_only_locations_when_offsets_absent() -> (
    None
):
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    _valid_statement(
                        markdown_start_line=7,
                        markdown_end_line=8,
                        proof_markdown_start_line=9,
                        proof_markdown_end_line=10,
                    )
                ]
            },
            ocr_markdown="Lemma 1.",
        )
    )

    assert drafts[0].markdown_start_offset is None
    assert drafts[0].markdown_end_offset is None
    assert drafts[0].markdown_start_line == 7
    assert drafts[0].markdown_end_line == 8
    assert drafts[0].proof_markdown_start_line == 9
    assert drafts[0].proof_markdown_end_line == 10


@pytest.mark.parametrize(
    "fields,match",
    [
        ({"markdown_start_offset": 0, "markdown_end_offset": 99}, "bounds"),
        (
            {"proof_markdown_start_offset": 0, "proof_markdown_end_offset": 99},
            "bounds",
        ),
    ],
)
def test_build_statement_row_drafts_rejects_offsets_outside_ocr_markdown(
    fields: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(StatementIndexContractError, match=match):
        build_statement_row_drafts(
            _statement_input(
                {"statements": [_valid_statement(**fields)]},
                ocr_markdown="Lemma 1.",
            )
        )


def test_link_statement_graph_derives_used_by() -> None:
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    _valid_statement(index=0, references=[]),
                    _valid_statement(
                        index=1,
                        type="Theorem",
                        author_label="2",
                        statement="Theorem 2.",
                        references=[0, 0],
                    ),
                ]
            }
        )
    )

    linked = link_statement_graph(drafts)
    by_index = {draft.statement_index: draft for draft in linked}

    assert by_index[0].references == []
    assert by_index[0].used_by == [1]
    assert by_index[1].references == [0]
    assert by_index[1].used_by == []


def test_link_statement_graph_rejects_dangling_references() -> None:
    drafts = build_statement_row_drafts(
        _statement_input({"statements": [_valid_statement(index=0, references=[999])]})
    )

    with pytest.raises(StatementIndexContractError, match="unknown statement index"):
        link_statement_graph(drafts)


def test_build_statement_label_drafts_normalizes_and_dedupes_by_label_kind() -> None:
    draft = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    _valid_statement(
                        index=0,
                        type="Theorem",
                        author_label="  1. ",
                        system_number="1.",
                        statement="Theorem 1.",
                    )
                ]
            }
        )
    )[0]

    labels = build_statement_label_drafts(draft)

    assert [
        (label.label_kind, label.normalized_type, label.normalized_label)
        for label in labels
    ] == [
        ("author_label", "theorem", "1."),
        ("system_number", "theorem", "1."),
    ]
