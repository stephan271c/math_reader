from __future__ import annotations

import pytest

import app.statement_index.builder as builder_module
from app.region_geometry import (
    AppLineRegion,
    AppPdfRegion,
    RegionGeometryContractError,
)
from app.statement_index.builder import (
    StatementIndexInput,
    build_statement_label_drafts,
    build_statement_row_drafts,
    link_statement_graph,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.sanitization import AppResolvedStatements


def _statement_input(
    resolved_statements_json: dict,
    *,
    ocr_markdown: str | None = None,
    source_payload_hash: str | None = "payload-hash",
) -> StatementIndexInput:
    return StatementIndexInput(
        app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
            resolved_statements_json
        ),
        ocr_markdown=ocr_markdown,
        source_payload_hash=source_payload_hash,
    )


def _valid_statement(**overrides: object) -> dict[str, object]:
    statement: dict[str, object] = {
        "index": 0,
        "type": "Lemma",
        "author_label": "1",
        "statement": "Lemma 1.",
    }
    statement.update(overrides)
    return statement


@pytest.mark.parametrize(
    "payload,match",
    [
        ({}, "statements list"),
        ({"statements": "bad"}, "statements must be a list"),
        ({"statements": ["bad"]}, "must be a dictionary"),
        ({"statements": [_valid_statement(index="bad")]}, "index"),
        ({"statements": [_valid_statement(index=True)]}, "index"),
        ({"statements": [_valid_statement(type=None)]}, "display metadata"),
        ({"statements": [_valid_statement(statement="   ")]}, "non-empty string"),
    ],
)
def test_build_statement_row_drafts_rejects_contract_violations(
    payload: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(StatementIndexContractError, match=match):
        build_statement_row_drafts(_statement_input(payload))


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("type", 123),
        ("author_label", 123),
        ("system_number", 123),
    ],
)
def test_build_statement_row_drafts_rejects_malformed_display_fields(
    field_name: str,
    value: object,
) -> None:
    overrides = {"system_number": "1", field_name: value}
    with pytest.raises(
        StatementIndexContractError,
        match=f"display field {field_name}",
    ):
        build_statement_row_drafts(
            _statement_input({"statements": [_valid_statement(**overrides)]})
        )


def test_build_statement_row_drafts_ignores_supplied_used_by() -> None:
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    _valid_statement(index=0, used_by=[1, 1]),
                    _valid_statement(index=1, type="Theorem", author_label="2"),
                ]
            }
        )
    )

    assert drafts[0].used_by == []
    assert drafts[1].used_by == []


def test_build_statement_row_drafts_rejects_duplicate_indexes() -> None:
    with pytest.raises(StatementIndexContractError, match="Duplicate statement index"):
        build_statement_row_drafts(
            _statement_input(
                {
                    "statements": [
                        _valid_statement(index=2),
                        _valid_statement(index=2, statement="Lemma 2."),
                    ]
                }
            )
        )


def test_build_statement_row_drafts_normalizes_offsets_regions_and_lines() -> None:
    markdown = "Lemma 1. A.\nProof of Lemma 1.\n\nTheorem 2. B."
    theorem_start = markdown.index("Theorem")
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    _valid_statement(
                        index=0,
                        statement="Lemma 1. A.",
                        proof="Proof of Lemma 1.",
                        markdown_start_offset=0,
                        markdown_end_offset=11,
                        pdf_regions=[
                            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
                        ],
                        line_regions=[{"page_index": 0, "global_line_index": 3}],
                        proof_markdown_start_offset=12,
                        proof_markdown_end_offset=29,
                        proof_pdf_regions=[{"page_index": 1, "bbox_2d": [5, 6, 7, 8]}],
                        proof_line_regions=[
                            {"page_index": 1, "block_index": 0, "line_index": 2}
                        ],
                    ),
                    _valid_statement(
                        index=1,
                        type="Theorem",
                        author_label="2",
                        statement="Theorem 2. B.",
                        markdown_start_offset=theorem_start,
                        markdown_end_offset=theorem_start + len("Theorem 2. B."),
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
    assert lemma.markdown_start_line == 1
    assert lemma.markdown_end_line == 1
    assert lemma.page_indices == [0]
    assert lemma.pdf_regions == [
        AppPdfRegion(page_index=0, bbox_2d=(1.0, 2.0, 3.0, 4.0))
    ]
    assert lemma.line_regions == [
        AppLineRegion(page_index=0, bbox_2d=None, global_line_index=3)
    ]
    assert lemma.proof_markdown_start_line == 2
    assert lemma.proof_markdown_end_line == 2
    assert lemma.proof_page_indices == [1]

    theorem = drafts[1]
    assert theorem.statement_index == 1
    assert theorem.markdown_start_offset == theorem_start
    assert theorem.markdown_start_line == 4
    assert theorem.page_indices == [2]


def test_builder_consumes_typed_regions_without_region_re_normalizers() -> None:
    statement_input = _statement_input(
        {
            "statements": [
                _valid_statement(
                    pdf_regions=[{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                    line_regions=[{"page_index": 0, "global_line_index": 3}],
                )
            ]
        }
    )
    row = statement_input.app_resolved_statements.statement_rows()[0]

    assert not hasattr(builder_module, "normalize_pdf_regions_for_app")
    assert not hasattr(builder_module, "normalize_line_regions_for_app")
    assert not hasattr(builder_module, "_stored_pointer_indices")
    assert row.pdf_regions == (
        AppPdfRegion(page_index=0, bbox_2d=(1.0, 2.0, 3.0, 4.0)),
    )
    assert row.line_regions == (
        AppLineRegion(page_index=0, bbox_2d=None, global_line_index=3),
    )

    draft = build_statement_row_drafts(statement_input)[0]

    assert draft.pdf_regions == list(row.pdf_regions)
    assert draft.line_regions == list(row.line_regions)


def test_app_statement_row_omits_payload_page_fields_builder_derives_from_regions() -> (
    None
):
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
    row = statement_input.app_resolved_statements.statement_rows()[0]

    assert not hasattr(row, "page_start_index")
    assert not hasattr(row, "page_end_index")
    assert not hasattr(row, "page_indices")
    assert not hasattr(row, "proof_page_start_index")
    assert not hasattr(row, "proof_page_end_index")
    assert not hasattr(row, "proof_page_indices")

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
    "field_name,value,offset_fields",
    [
        (
            "markdown_start_line",
            "bad",
            {"markdown_start_offset": 0, "markdown_end_offset": 8},
        ),
        (
            "markdown_end_line",
            True,
            {"markdown_start_offset": 0, "markdown_end_offset": 8},
        ),
        (
            "proof_markdown_start_line",
            "bad",
            {"proof_markdown_start_offset": 0, "proof_markdown_end_offset": 8},
        ),
        (
            "proof_markdown_end_line",
            True,
            {"proof_markdown_start_offset": 0, "proof_markdown_end_offset": 8},
        ),
    ],
)
def test_build_statement_row_drafts_rejects_malformed_line_fields_with_valid_offsets(
    field_name: str,
    value: object,
    offset_fields: dict[str, object],
) -> None:
    with pytest.raises(StatementIndexContractError, match=field_name):
        build_statement_row_drafts(
            _statement_input(
                {
                    "statements": [
                        _valid_statement(**offset_fields, **{field_name: value})
                    ]
                },
                ocr_markdown="Lemma 1.",
            )
        )


@pytest.mark.parametrize(
    "fields,match",
    [
        ({"markdown_start_offset": "bad", "markdown_end_offset": 1}, "strict integer"),
        ({"markdown_start_offset": True, "markdown_end_offset": 1}, "strict integer"),
        ({"markdown_start_offset": -1, "markdown_end_offset": 1}, "non-negative"),
        ({"markdown_start_offset": 5}, "missing markdown_end_offset"),
        (
            {
                "markdown_start_offset": None,
                "markdown_end_offset": None,
                "markdown_start_line": 7,
                "markdown_end_line": 8,
            },
            "non-null markdown_start_offset",
        ),
        ({"markdown_start_offset": 5, "markdown_end_offset": 4}, "ordered"),
        ({"markdown_start_offset": 0, "markdown_end_offset": 99}, "bounds"),
        (
            {"proof_markdown_start_offset": 1, "proof_markdown_end_offset": "bad"},
            "strict integer",
        ),
        (
            {
                "proof_markdown_start_offset": None,
                "proof_markdown_end_offset": None,
                "proof_markdown_start_line": 9,
                "proof_markdown_end_line": 10,
            },
            "non-null proof_markdown_start_offset",
        ),
    ],
)
def test_build_statement_row_drafts_rejects_malformed_offset_spans(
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


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("pdf_regions", None),
        ("pdf_regions", {}),
        ("pdf_regions", "bad"),
        ("line_regions", None),
        ("line_regions", {}),
        ("line_regions", "bad"),
        ("proof_pdf_regions", None),
        ("proof_pdf_regions", {}),
        ("proof_pdf_regions", "bad"),
        ("proof_line_regions", None),
        ("proof_line_regions", {}),
        ("proof_line_regions", "bad"),
    ],
)
def test_build_statement_row_drafts_rejects_present_non_list_region_fields(
    field_name: str,
    value: object,
) -> None:
    with pytest.raises(
        (StatementIndexContractError, RegionGeometryContractError),
        match=field_name,
    ):
        build_statement_row_drafts(
            _statement_input({"statements": [_valid_statement(**{field_name: value})]})
        )


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("pdf_regions", ["bad"]),
        ("pdf_regions", [{"page_index": 0}]),
        ("line_regions", ["bad"]),
        ("line_regions", [{"page_index": 0, "line_index": 1}]),
        ("proof_pdf_regions", ["bad"]),
        ("proof_pdf_regions", [{"page_index": 0}]),
        ("proof_line_regions", ["bad"]),
        ("proof_line_regions", [{"page_index": 0, "line_index": 1}]),
    ],
)
def test_build_statement_row_drafts_rejects_malformed_region_members(
    field_name: str,
    value: list[object],
) -> None:
    with pytest.raises(RegionGeometryContractError, match=field_name):
        build_statement_row_drafts(
            _statement_input({"statements": [_valid_statement(**{field_name: value})]})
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


def test_link_statement_graph_ignores_supplied_used_by_when_deriving_canonical_graph() -> (
    None
):
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    _valid_statement(index=0, used_by=[1]),
                    _valid_statement(index=1, type="Theorem", author_label="2"),
                ]
            }
        )
    )

    linked = link_statement_graph(drafts)
    by_index = {draft.statement_index: draft for draft in linked}

    assert by_index[0].used_by == []
    assert by_index[1].used_by == []


def test_link_statement_graph_rejects_dangling_references() -> None:
    drafts = build_statement_row_drafts(
        _statement_input({"statements": [_valid_statement(index=0, references=[999])]})
    )

    with pytest.raises(StatementIndexContractError, match="unknown statement index"):
        link_statement_graph(drafts)


def test_link_statement_graph_ignores_dangling_supplied_used_by() -> None:
    drafts = build_statement_row_drafts(
        _statement_input({"statements": [_valid_statement(index=0, used_by=[999])]})
    )

    linked = link_statement_graph(drafts)

    assert linked[0].used_by == []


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
