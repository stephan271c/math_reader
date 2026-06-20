from __future__ import annotations

from dataclasses import replace

import pytest

from app.region_geometry import AppLineRegion, AppPdfRegion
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
    ocr_markdown: str = "Lemma 1.",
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


def test_builder_consumes_typed_regions_from_app_resolved_statements() -> None:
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


def test_link_statement_graph_ignores_supplied_used_by_when_deriving_canonical_graph() -> (
    None
):
    drafts = build_statement_row_drafts(
        _statement_input(
            {
                "statements": [
                    _valid_statement(index=0),
                    _valid_statement(index=1, type="Theorem", author_label="2"),
                ]
            }
        )
    )
    drafts = [
        replace(drafts[0], used_by=[1]),
        replace(drafts[1], used_by=[0]),
    ]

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
        _statement_input({"statements": [_valid_statement(index=0)]})
    )
    drafts = [replace(drafts[0], used_by=[999])]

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
