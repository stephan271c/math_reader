from copy import deepcopy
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
    MAX_GEOMETRY_SLICES,
    MAX_TEXT_LOCATIONS,
    STATEMENT_LOCATION_SCHEMA_VERSION,
    GeometrySlice,
    StatementLocationEvidence,
    TextLocation,
)
from app.statement_index.queries import _hydrate_statement_index_record
from app.statement_index.sanitization import (
    AppResolvedStatements,
    validate_statement_location_payload,
)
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


def _text_location(
    *,
    span: tuple[int, int] = (0, 8),
    source_kind: str = "statement",
    role: str = "canonical",
    source_order: int = 0,
    navigation: bool = True,
    atomic_chunk_protection: bool = True,
) -> TextLocation:
    return TextLocation(
        source_kind=source_kind,
        span=TextSpan(*span),
        role=role,
        source_order=source_order,
        navigation=navigation,
        atomic_chunk_protection=atomic_chunk_protection,
    )


def _location_evidence(*, canonical: bool) -> dict[str, object]:
    return StatementLocationEvidence(
        text_locations=(
            _text_location(
                role="canonical" if canonical else "best_effort",
                atomic_chunk_protection=canonical,
            ),
        )
    ).to_payload()


def test_build_statement_row_drafts_keeps_coarse_evidence_separate_from_offsets() -> (
    None
):
    canonical = _location_evidence(canonical=True)
    best_effort = _location_evidence(canonical=False)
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
                        statement_location=best_effort,
                    ),
                ]
            }
        )
    )

    assert drafts[0].markdown_start_offset == 0
    assert drafts[0].statement_location == StatementLocationEvidence(
        text_locations=(_text_location(),)
    )
    assert drafts[1].markdown_start_offset is None
    assert drafts[1].statement_location == StatementLocationEvidence(
        text_locations=(
            _text_location(role="best_effort", atomic_chunk_protection=False),
        )
    )
    assert drafts[1].statement_location.to_payload() == best_effort


def test_v5_payload_has_exact_coarse_vocabulary_and_round_trips() -> None:
    location = _text_location(span=(4, 14))
    geometry = GeometrySlice(
        text_location_index=0,
        span=TextSpan(6, 10),
        pdf_regions=(AppPdfRegion(page_index=2, bbox_2d=(1.0, 2.0, 3.0, 4.0)),),
        line_regions=(
            AppLineRegion(
                page_index=2,
                bbox_2d=(1.0, 2.0, 3.0, 4.0),
                global_line_index=7,
            ),
        ),
    )
    evidence = StatementLocationEvidence((location,), (geometry,))

    admitted = validate_statement_location_payload(
        evidence.to_payload(),
        statement_index=3,
        field_name="statement_location",
        canonical_offsets=(4, 14),
    )

    assert admitted == evidence
    assert evidence.to_payload() == {
        "schema_version": "statement-location-v5",
        "text_locations": [
            {
                "source_kind": "statement",
                "span": {"start_offset": 4, "end_offset": 14},
                "role": "canonical",
                "source_order": 0,
                "navigation": True,
                "atomic_chunk_protection": True,
            }
        ],
        "geometry_slices": [
            {
                "text_location_index": 0,
                "span": {"start_offset": 6, "end_offset": 10},
                "pdf_regions": [{"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}],
                "line_regions": [
                    {
                        "page_index": 2,
                        "bbox_2d": [1.0, 2.0, 3.0, 4.0],
                        "global_line_index": 7,
                    }
                ],
            }
        ],
    }
    assert (
        StatementLocationEvidence.from_canonical_payload(evidence.to_payload())
        == evidence
    )


def test_v5_admission_rejects_rich_unknown_and_partial_payloads() -> None:
    evidence = _location_evidence(canonical=False)
    assert (
        validate_statement_location_payload(
            None,
            statement_index=3,
            field_name="statement_location",
        )
        is None
    )

    unknown = deepcopy(evidence)
    unknown["schema_version"] = "statement-location-v999"
    with pytest.raises(StatementIndexContractError, match="unsupported schema"):
        validate_statement_location_payload(
            unknown, statement_index=3, field_name="statement_location"
        )

    rich = deepcopy(evidence)
    rich["policy_id"] = "statement-location-ordered-v1"
    with pytest.raises(StatementIndexContractError, match="field vocabulary"):
        validate_statement_location_payload(
            rich, statement_index=3, field_name="statement_location"
        )

    partial = deepcopy(evidence)
    partial["text_locations"][0]["method"] = "exact_raw"
    with pytest.raises(StatementIndexContractError, match="field vocabulary"):
        validate_statement_location_payload(
            partial, statement_index=3, field_name="statement_location"
        )

    old = {
        "schema_version": "statement-location-v4",
        "policy_id": "statement-location-ordered-v1",
        "atoms": [],
    }
    with pytest.raises(StatementIndexContractError, match="unsupported schema"):
        validate_statement_location_payload(
            old, statement_index=3, field_name="statement_location"
        )


def test_v5_admission_validates_roles_sources_and_capabilities() -> None:
    payload = _location_evidence(canonical=False)
    payload["text_locations"][0]["source_kind"] = "proof"
    with pytest.raises(StatementIndexContractError, match="source kind disagrees"):
        validate_statement_location_payload(
            payload, statement_index=1, field_name="statement_location"
        )

    for field, value, match in (
        ("role", "diagnostic", "role is invalid"),
        ("source_order", True, "source order is invalid"),
        ("navigation", 1, "capabilities must be boolean"),
    ):
        malformed = _location_evidence(canonical=False)
        malformed["text_locations"][0][field] = value
        with pytest.raises(StatementIndexContractError, match=match):
            validate_statement_location_payload(
                malformed, statement_index=1, field_name="statement_location"
            )

    disabled = _location_evidence(canonical=False)
    disabled["text_locations"][0]["navigation"] = False
    with pytest.raises(StatementIndexContractError, match="contradictory capabilities"):
        validate_statement_location_payload(
            disabled, statement_index=1, field_name="statement_location"
        )

    unsafe_atomic = _location_evidence(canonical=True)
    unsafe_atomic["text_locations"][0]["navigation"] = False
    with pytest.raises(StatementIndexContractError, match="contradictory capabilities"):
        validate_statement_location_payload(
            unsafe_atomic,
            statement_index=1,
            field_name="statement_location",
            canonical_offsets=(0, 8),
        )


def test_v5_locations_are_ordered_deduplicated_and_geometry_indexes_remapped() -> None:
    later = _text_location(
        span=(30, 40),
        role="best_effort",
        source_order=2,
        atomic_chunk_protection=False,
    )
    earlier = _text_location(span=(5, 12), role="best_effort", source_order=0)
    later_geometry = GeometrySlice(
        text_location_index=0,
        span=TextSpan(32, 36),
        pdf_regions=(AppPdfRegion(page_index=2, bbox_2d=(1.0, 2.0, 3.0, 4.0)),),
    )
    earlier_geometry = GeometrySlice(
        text_location_index=1,
        span=TextSpan(6, 10),
        line_regions=(AppLineRegion(page_index=0, bbox_2d=None, global_line_index=4),),
    )

    evidence = StatementLocationEvidence(
        (later, earlier, earlier),
        (later_geometry, earlier_geometry, earlier_geometry),
    )

    assert evidence.text_locations == (earlier, later)
    assert evidence.geometry_slices == (
        GeometrySlice(
            text_location_index=0,
            span=TextSpan(6, 10),
            line_regions=(
                AppLineRegion(page_index=0, bbox_2d=None, global_line_index=4),
            ),
        ),
        GeometrySlice(
            text_location_index=1,
            span=TextSpan(32, 36),
            pdf_regions=(AppPdfRegion(page_index=2, bbox_2d=(1.0, 2.0, 3.0, 4.0)),),
        ),
    )
    assert (
        validate_statement_location_payload(
            StatementLocationEvidence(
                (later, earlier), (later_geometry, earlier_geometry)
            ).to_payload(),
            statement_index=4,
            field_name="statement_location",
        )
        == evidence
    )


def test_v5_rejects_contradictory_duplicates_dominance_and_uncontained_geometry() -> (
    None
):
    first = _text_location(role="best_effort")
    contradictory = _text_location(role="best_effort", atomic_chunk_protection=False)
    with pytest.raises(ValueError, match="contradictory facts"):
        StatementLocationEvidence((first, contradictory))

    canonical = _text_location(span=(0, 20))
    fragment = _text_location(
        span=(4, 8), role="best_effort", atomic_chunk_protection=False
    )
    with pytest.raises(ValueError, match="dominate"):
        StatementLocationEvidence((canonical, fragment))

    with pytest.raises(ValueError, match="contained"):
        StatementLocationEvidence(
            (canonical,),
            (
                GeometrySlice(
                    text_location_index=0,
                    span=TextSpan(19, 21),
                    pdf_regions=(
                        AppPdfRegion(page_index=0, bbox_2d=(1.0, 2.0, 3.0, 4.0)),
                    ),
                ),
            ),
        )


def test_v5_canonical_location_must_equal_authoritative_offsets() -> None:
    payload = StatementLocationEvidence((_text_location(span=(4, 14)),)).to_payload()

    assert validate_statement_location_payload(
        payload,
        statement_index=5,
        field_name="statement_location",
        canonical_offsets=(4, 14),
    ) == StatementLocationEvidence((_text_location(span=(4, 14)),))
    with pytest.raises(StatementIndexContractError, match="must equal canonical"):
        validate_statement_location_payload(
            payload,
            statement_index=5,
            field_name="statement_location",
            canonical_offsets=(4, 15),
        )
    with pytest.raises(StatementIndexContractError, match="requires canonical"):
        validate_statement_location_payload(
            payload, statement_index=5, field_name="statement_location"
        )

    fragment_only = StatementLocationEvidence(
        (_text_location(span=(4, 9), role="best_effort"),)
    ).to_payload()
    with pytest.raises(StatementIndexContractError, match="must equal canonical"):
        validate_statement_location_payload(
            fragment_only,
            statement_index=5,
            field_name="statement_location",
            canonical_offsets=(4, 14),
        )


def test_v5_collections_and_regions_are_strictly_bounded() -> None:
    with pytest.raises(ValueError, match="at most"):
        StatementLocationEvidence(
            tuple(
                _text_location(
                    span=(index * 2, index * 2 + 1),
                    role="best_effort",
                    source_order=index,
                )
                for index in range(MAX_TEXT_LOCATIONS + 1)
            )
        )

    payload = _location_evidence(canonical=False)
    payload["geometry_slices"] = [
        {
            "text_location_index": 0,
            "span": {"start_offset": 0, "end_offset": 8},
            "pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
            "line_regions": [],
        }
        for _ in range(MAX_GEOMETRY_SLICES + 1)
    ]
    with pytest.raises(StatementIndexContractError, match="bounded list"):
        validate_statement_location_payload(
            payload, statement_index=6, field_name="statement_location"
        )

    producer_region_fields = _location_evidence(canonical=False)
    producer_region_fields["geometry_slices"] = [
        {
            "text_location_index": 0,
            "span": {"start_offset": 0, "end_offset": 8},
            "pdf_regions": [
                {"page_index": 0, "bbox_2d": [1, 2, 3, 4], "method": "raw"}
            ],
            "line_regions": [],
        }
    ]
    admitted = validate_statement_location_payload(
        producer_region_fields,
        statement_index=6,
        field_name="statement_location",
    )
    assert admitted is not None
    assert "method" not in admitted.to_payload()["geometry_slices"][0]["pdf_regions"][0]


def test_v5_outcome_is_derived_and_not_serialized() -> None:
    canonical = StatementLocationEvidence((_text_location(),))
    best_effort = StatementLocationEvidence((_text_location(role="best_effort"),))
    unlocated = StatementLocationEvidence()

    assert canonical.outcome == "canonical"
    assert best_effort.outcome == "best_effort"
    assert unlocated.outcome == "unlocated"
    assert "outcome" not in canonical.to_payload()


def _stored_statement_row(*, location_json: object) -> SimpleNamespace:
    return SimpleNamespace(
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
        statement_location_json=location_json,
        proof_location_json=None,
        body_repair_json=None,
        author_label=None,
        labels=[],
        equations=[],
        references=[],
        used_by=[],
    )


def test_repository_rejects_old_compact_schema() -> None:
    row = _stored_statement_row(
        location_json={
            "schema_version": "statement-location-v4",
            "policy_id": "statement-location-ordered-v1",
            "atoms": [],
        }
    )

    with pytest.raises(StatementIndexStorageInvariantError) as exc_info:
        _hydrate_statement_index_record(row)

    assert isinstance(exc_info.value.__cause__, ValueError)
    assert "Unsupported canonical statement_location schema" in str(
        exc_info.value.__cause__
    )


def test_repository_mechanically_hydrates_canonical_v5_idempotently() -> None:
    evidence = StatementLocationEvidence((_text_location(),))
    record = _hydrate_statement_index_record(
        _stored_statement_row(location_json=evidence.to_payload())
    )

    assert record.statement_location == evidence
    assert record.statement_location is not None
    assert record.statement_location.to_payload() == evidence.to_payload()
    assert STATEMENT_LOCATION_SCHEMA_VERSION == "statement-location-v5"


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
