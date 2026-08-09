import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.documents.regions import AppLineRegion, AppPdfRegion
from app.statement_index.builder import (
    StatementIndexInput,
    build_statement_label_drafts,
    build_statement_row_drafts,
    link_statement_graph,
)
from app.statement_index.contracts import (
    StatementIndexContractError,
    StatementIndexStorageInvariantError,
)
from app.statement_index.location_evidence import (
    STATEMENT_LOCATION_SCHEMA_VERSION,
    LocationEvidenceAtom,
    StatementLocationEvidence,
)
from app.statement_index.sanitization import AppResolvedStatements
from app.statement_index.repository import serialize_statement_index_record
from app.statement_index.sanitization import validate_statement_location_payload
from doc_processing.extraction.location_evidence import (
    StatementLocationAtom,
    statement_location_payload,
)
from doc_processing.extraction.statement_location import LocatedSpan
from doc_processing.statement_location_contracts import (
    MAX_LOCATION_EVIDENCE_ATOMS,
    SHORT_MISMATCH_UNBOUNDED_ANOMALY,
    STRUCTURAL_PAGE_GAP_ANOMALY,
)
from doc_processing.statement_span_validation import classify_statement_span_text
from doc_processing.text_spans import TextSpan


VOCABULARY_FIXTURE = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "statement_index_vocabularies.json"
    ).read_text(encoding="utf-8")
)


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
    atom = LocationEvidenceAtom(
        source_kind="statement",
        span=TextSpan(0, 8),
        method="exact_raw" if canonical else "bounded_one_sided",
        start_evidence="raw_exact" if canonical else "prefix_anchor",
        end_evidence="raw_exact" if canonical else "part_boundary",
        canonical=canonical,
        atomic_chunk_protection=canonical,
    )
    return StatementLocationEvidence((atom,)).to_payload()


def test_build_statement_row_drafts_keeps_atoms_separate_from_canonical() -> None:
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
        (
            LocationEvidenceAtom(
                source_kind="statement",
                span=TextSpan(0, 8),
                method="exact_raw",
                start_evidence="raw_exact",
                end_evidence="raw_exact",
                canonical=True,
                atomic_chunk_protection=True,
            ),
        )
    )
    assert drafts[1].markdown_start_offset is None
    assert drafts[1].statement_location == StatementLocationEvidence(
        (
            LocationEvidenceAtom(
                source_kind="statement",
                span=TextSpan(0, 8),
                method="bounded_one_sided",
                start_evidence="prefix_anchor",
                end_evidence="part_boundary",
            ),
        )
    )
    assert drafts[1].statement_location.to_payload() == approximate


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

    with pytest.raises(StatementIndexContractError, match="must equal canonical"):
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
    malformed_method["atoms"][0]["method"] = "magic"
    with pytest.raises(StatementIndexContractError, match="location method"):
        build_statement_row_drafts(
            _statement_input(
                {"statements": [_valid_statement(statement_location=malformed_method)]}
            )
        )

    malformed_boundary = _location_evidence(canonical=False)
    malformed_boundary["atoms"][0]["boundary_evidence"]["start"] = "magic"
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


@pytest.mark.parametrize(
    "method",
    VOCABULARY_FIXTURE["location_methods"],
)
def test_every_located_method_survives_v4_admission_and_hydration(
    method: str,
) -> None:
    evidence = StatementLocationEvidence(
        (
            LocationEvidenceAtom(
                source_kind="statement",
                span=TextSpan(1, 4),
                method=method,
                start_evidence="prefix_anchor",
                end_evidence="matched_interval",
            ),
        )
    )

    admitted = validate_statement_location_payload(
        evidence.to_payload(),
        statement_index=3,
        field_name="statement_location",
    )

    assert admitted is not None
    assert admitted.atoms[0].method == method
    assert (
        validate_statement_location_payload(
            admitted.to_payload(),
            statement_index=3,
            field_name="statement_location",
        )
        == admitted
    )


@pytest.mark.parametrize("boundary", VOCABULARY_FIXTURE["boundary_evidence"])
def test_every_boundary_evidence_survives_v4_admission_and_hydration(
    boundary: str,
) -> None:
    evidence = StatementLocationEvidence(
        (
            LocationEvidenceAtom(
                source_kind="statement",
                span=TextSpan(1, 4),
                method="weak_interval",
                start_evidence=boundary,
                end_evidence=boundary,
            ),
        )
    )

    admitted = validate_statement_location_payload(
        evidence.to_payload(),
        statement_index=3,
        field_name="statement_location",
    )

    assert admitted is not None
    assert admitted.atoms[0].start_evidence == boundary
    assert admitted.atoms[0].end_evidence == boundary


def test_current_producer_round_trips_through_admission_and_compact_hydration() -> None:
    text = "Lemma 1."
    location = LocatedSpan(
        source_span=(0, len(text)),
        document_span=(0, len(text)),
        location_method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
    )
    payload = statement_location_payload(
        location,
        classify_statement_span_text(ocr_slice=text, statement_text=text),
        atoms=(
            StatementLocationAtom(
                source_kind="statement",
                span=TextSpan(0, len(text)),
                method="exact_raw",
                start_evidence="raw_exact",
                end_evidence="raw_exact",
                canonical=True,
                fragment_shape=None,
                source_order=0,
                tie_count=0,
            ),
        ),
    )

    admitted = validate_statement_location_payload(
        payload,
        statement_index=0,
        field_name="statement_location",
        canonical_offsets=(0, len(text)),
    )

    assert admitted is not None
    assert payload["schema_version"] == STATEMENT_LOCATION_SCHEMA_VERSION
    assert (
        StatementLocationEvidence.from_canonical_payload(admitted.to_payload())
        == admitted
    )


def test_v4_rejects_canonical_atom_with_false_atomic_eligibility() -> None:
    payload = _location_evidence(canonical=True)
    payload["atoms"][0]["atomic_chunk_protection"] = False

    with pytest.raises(StatementIndexContractError, match="eligibility disagrees"):
        validate_statement_location_payload(
            payload,
            statement_index=0,
            field_name="statement_location",
            canonical_offsets=(0, 8),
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
def test_rich_locations_and_current_atoms_share_best_effort_eligibility(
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
    atom_eligible = (
        LocationEvidenceAtom(
            source_kind="statement",
            span=span,
            method=method,
            start_evidence=start_evidence,
            end_evidence=end_evidence,
            anomalies=anomalies,
        ).best_effort_eligible
        if span is not None
        else False
    )

    assert rich.best_effort_eligible is expected
    assert atom_eligible is expected


def test_v4_location_evidence_decodes_deterministically() -> None:
    evidence = StatementLocationEvidence(
        (
            LocationEvidenceAtom(
                source_kind="statement",
                span=TextSpan(2, 9),
                method="weak_interval",
                start_evidence="prefix_anchor",
                end_evidence="matched_interval",
                anomalies=("large_page_extent",),
            ),
        )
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

    unknown = evidence.to_payload()
    unknown["schema_version"] = "statement-location-v999"
    with pytest.raises(StatementIndexContractError, match="unsupported schema"):
        validate_statement_location_payload(
            unknown,
            statement_index=3,
            field_name="statement_location",
        )

    partial = evidence.to_payload()
    partial["atoms"][0].pop("boundary_evidence")
    with pytest.raises(StatementIndexContractError, match="field vocabulary"):
        validate_statement_location_payload(
            partial,
            statement_index=3,
            field_name="statement_location",
        )


@pytest.mark.parametrize(
    "payload",
    [
        {
            "schema_version": "statement-location-v2",
            "policy_id": "statement-location-ordered-v1",
            "estimated_span": {"start_offset": 2, "end_offset": 9},
            "method": "weak_interval",
            "boundary_evidence": {
                "start": "prefix_anchor",
                "end": "matched_interval",
            },
            "anomalies": [],
        },
        {
            "schema_version": "statement-location-v3",
            "policy_id": "statement-location-ordered-v1",
            "estimated_span": {"start_offset": 2, "end_offset": 9},
            "method": "weak_interval",
            "boundary_evidence": {
                "start": "prefix_anchor",
                "end": "matched_interval",
            },
            "anomalies": [],
            "atomic_chunk_protection": True,
        },
        {
            "schema_version": "statement-location-audit-v4",
            "policy_id": "statement-location-ordered-v1",
            "atoms": [],
        },
    ],
)
def test_old_location_schemas_fail_explicitly(payload: dict[str, object]) -> None:
    with pytest.raises(StatementIndexContractError, match="unsupported schema"):
        validate_statement_location_payload(
            payload,
            statement_index=3,
            field_name="statement_location",
        )


def test_v4_location_atoms_are_ordered_deduplicated_and_keep_local_geometry() -> None:
    weaker_duplicate = LocationEvidenceAtom(
        source_kind="statement",
        span=TextSpan(30, 40),
        method="weak_interval",
        start_evidence="matched_interval",
        end_evidence="matched_interval",
        fragment_shape="suffix",
        source_order=2,
    )
    stronger_duplicate = LocationEvidenceAtom(
        source_kind="statement",
        span=TextSpan(30, 40),
        method="bounded_one_sided",
        start_evidence="prefix_anchor",
        end_evidence="matched_interval",
        fragment_shape="suffix",
        source_order=1,
        atomic_chunk_protection=True,
        pdf_regions=(AppPdfRegion(page_index=2, bbox_2d=(1.0, 2.0, 3.0, 4.0)),),
        line_regions=(
            AppLineRegion(
                page_index=2,
                bbox_2d=(1.0, 2.0, 3.0, 4.0),
                global_line_index=7,
            ),
        ),
    )
    first = LocationEvidenceAtom(
        source_kind="statement",
        span=TextSpan(5, 12),
        method="weak_interval",
        start_evidence="matched_interval",
        end_evidence="matched_interval",
        fragment_shape="prefix",
        atomic_chunk_protection=True,
    )
    internal = LocationEvidenceAtom(
        source_kind="statement",
        span=TextSpan(20, 25),
        method="weak_interval",
        start_evidence="ordered_alignment",
        end_evidence="ordered_alignment",
        fragment_shape="internal",
        source_order=4,
        atomic_chunk_protection=True,
    )

    evidence = StatementLocationEvidence(
        atoms=(weaker_duplicate, internal, stronger_duplicate, first)
    )

    assert evidence.atoms == (first, internal, stronger_duplicate)
    assert (
        validate_statement_location_payload(
            evidence.to_payload(),
            statement_index=4,
            field_name="statement_location",
        )
        == evidence
    )
    assert evidence.atoms[2].pdf_regions[0].page_index == 2
    assert evidence.atoms[2].line_regions[0].global_line_index == 7
    producer_order_payload = evidence.to_payload()
    producer_order_payload["atoms"] = [
        weaker_duplicate.to_payload(),
        internal.to_payload(),
        stronger_duplicate.to_payload(),
        first.to_payload(),
    ]
    assert (
        validate_statement_location_payload(
            producer_order_payload,
            statement_index=4,
            field_name="statement_location",
        )
        == evidence
    )


def test_v4_canonical_atom_must_exactly_match_authoritative_offsets() -> None:
    canonical = LocationEvidenceAtom(
        source_kind="statement",
        span=TextSpan(4, 14),
        method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
        canonical=True,
        atomic_chunk_protection=True,
    )
    payload = StatementLocationEvidence(atoms=(canonical,)).to_payload()

    assert validate_statement_location_payload(
        payload,
        statement_index=5,
        field_name="statement_location",
        canonical_offsets=(4, 14),
    ) == StatementLocationEvidence(atoms=(canonical,))
    with pytest.raises(StatementIndexContractError, match="must equal canonical"):
        validate_statement_location_payload(
            payload,
            statement_index=5,
            field_name="statement_location",
            canonical_offsets=(4, 15),
        )
    with pytest.raises(StatementIndexContractError, match="requires canonical"):
        validate_statement_location_payload(
            payload,
            statement_index=5,
            field_name="statement_location",
        )

    fragment_only = StatementLocationEvidence(
        atoms=(
            LocationEvidenceAtom(
                source_kind="statement",
                span=TextSpan(4, 9),
                method="weak_interval",
                start_evidence="matched_interval",
                end_evidence="matched_interval",
                fragment_shape="prefix",
            ),
        )
    )
    with pytest.raises(StatementIndexContractError, match="must equal canonical"):
        validate_statement_location_payload(
            fragment_only.to_payload(),
            statement_index=5,
            field_name="statement_location",
            canonical_offsets=(4, 14),
        )


def test_v4_rejects_unsafe_atomic_and_over_limit_atom_collections() -> None:
    with pytest.raises(ValueError, match="atomic chunk protection disagrees"):
        LocationEvidenceAtom(
            source_kind="statement",
            span=TextSpan(0, 4),
            method="weak_interval",
            start_evidence="matched_interval",
            end_evidence="matched_interval",
            tie_count=2,
            atomic_chunk_protection=True,
        )
    eligible_but_disabled = LocationEvidenceAtom(
        source_kind="statement",
        span=TextSpan(0, 4),
        method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
        canonical=True,
        atomic_chunk_protection=False,
    ).to_payload()
    with pytest.raises(StatementIndexContractError, match="eligibility disagrees"):
        validate_statement_location_payload(
            {
                "schema_version": STATEMENT_LOCATION_SCHEMA_VERSION,
                "policy_id": "statement-location-ordered-v1",
                "atoms": [eligible_but_disabled],
            },
            statement_index=6,
            field_name="statement_location",
            canonical_offsets=(0, 4),
        )
    with pytest.raises(ValueError, match="at most"):
        StatementLocationEvidence(
            atoms=tuple(
                LocationEvidenceAtom(
                    source_kind="statement",
                    span=TextSpan(index * 2, index * 2 + 1),
                    method="weak_interval",
                    start_evidence="matched_interval",
                    end_evidence="matched_interval",
                    source_order=index,
                )
                for index in range(MAX_LOCATION_EVIDENCE_ATOMS + 1)
            )
        )


def test_unsafe_statement_highlight_anomaly_survives_v4_payload() -> None:
    atom = LocationEvidenceAtom(
        source_kind="statement",
        span=TextSpan(0, 8),
        method="weak_interval",
        start_evidence="ordered_alignment",
        end_evidence="matched_interval",
        anomalies=(SHORT_MISMATCH_UNBOUNDED_ANOMALY,),
    )
    evidence = StatementLocationEvidence((atom,))

    decoded = validate_statement_location_payload(
        evidence.to_payload(),
        statement_index=3,
        field_name="statement_location",
    )

    assert decoded == evidence
    assert decoded.atoms[0].span == TextSpan(0, 8)
    assert decoded.atoms[0].best_effort_eligible is False
    assert decoded.atoms[0].anomalies == (SHORT_MISMATCH_UNBOUNDED_ANOMALY,)


def test_repository_rejects_old_compact_schema() -> None:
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
        statement_location_json={
            "schema_version": "statement-location-v2",
            "policy_id": "statement-location-ordered-v1",
            "estimated_span": {"start_offset": 0, "end_offset": 8},
            "method": "exact_raw",
            "boundary_evidence": {"start": "raw_exact", "end": "raw_exact"},
            "anomalies": [],
        },
        proof_location_json=None,
        body_repair_json=None,
        author_label=None,
        labels=[],
        equations=[],
        references=[],
        used_by=[],
    )

    with pytest.raises(StatementIndexStorageInvariantError) as exc_info:
        serialize_statement_index_record(row)

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert "Unsupported canonical statement_location schema" in str(
        exc_info.value.__cause__
    )


def test_repository_hydrates_canonical_compact_v4_idempotently() -> None:
    canonical = LocationEvidenceAtom(
        source_kind="statement",
        span=TextSpan(0, 8),
        method="exact_raw",
        start_evidence="raw_exact",
        end_evidence="raw_exact",
        canonical=True,
        atomic_chunk_protection=True,
    )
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
        statement_location_json=StatementLocationEvidence(
            atoms=(canonical,)
        ).to_payload(),
        proof_location_json=None,
        body_repair_json=None,
        author_label=None,
        labels=[],
        equations=[],
        references=[],
        used_by=[],
    )

    record = serialize_statement_index_record(row)

    assert record.statement_location is not None
    assert record.statement_location.atoms == (canonical,)
    assert (
        validate_statement_location_payload(
            record.statement_location.to_payload(),
            statement_index=record.statement_index,
            field_name="statement_location",
            canonical_offsets=(0, 8),
        )
        == record.statement_location
    )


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
