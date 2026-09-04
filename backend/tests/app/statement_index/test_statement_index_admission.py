from __future__ import annotations

import math
from uuid import uuid4

import pytest
from app.documents.regions import (
    AppLineRegion,
    AppPdfRegion,
    RegionGeometryContractError,
)
from app.statement_index import sanitization as statement_sanitization
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.models import DocumentStatement
from app.statement_index.names import (
    STATEMENT_DISPLAY_NAME_MAX_CHARS,
    STATEMENT_LABEL_MAX_CHARS,
    STATEMENT_TYPE_MAX_CHARS,
    statement_display_name_from_parts,
)
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.queries import StatementIndexQueries
from app.statement_index.sanitization import (
    AppResolvedStatements,
    project_publishable_statements,
)
from sqlalchemy import select
from tests.app.statement_index.statement_index_test_support import (
    OCR_MARKDOWN,
)
from tests.app.statement_index.statement_index_test_support import (
    app_resolved as _app_resolved,
)
from tests.app.statement_index.statement_index_test_support import (
    seed_document as _seed_document,
)
from tests.app.statement_index.statement_index_test_support import (
    seed_statement_index as _seed_statement_index,
)


class _PrefixOnlyDisplayString(str):
    """Fail if ingestion operates on the original unbounded display string."""

    def strip(self, *args, **kwargs):
        raise AssertionError("display normalization stripped the unbounded value")

    def replace(self, *args, **kwargs):
        raise AssertionError("NUL sanitization traversed the unbounded value")


def test_statement_display_components_are_bounded_before_stripping() -> None:
    raw_type = _PrefixOnlyDisplayString(
        "Theorem" + " " * (STATEMENT_TYPE_MAX_CHARS - len("Theorem")) + "ignored"
    )
    raw_label = _PrefixOnlyDisplayString(
        "7" + " " * (STATEMENT_LABEL_MAX_CHARS - 1) + "ignored"
    )

    resolved = _app_resolved(
        {
            "statements": [
                {
                    "index": 0,
                    "type": raw_type,
                    "author_label": raw_label,
                    "statement": "Theorem 7.",
                }
            ]
        }
    )

    statement = resolved.as_dict()["statements"][0]
    row = resolved.statement_rows()[0]
    assert statement["type"] == "Theorem"
    assert statement["author_label"] == "7"
    assert row.statement_type == "Theorem"
    assert row.author_label == "7"


def test_statement_display_components_normalize_empty_values_and_fallback() -> None:
    resolved = _app_resolved(
        {
            "statements": [
                {
                    "index": 0,
                    "type": "  Theorem  ",
                    "author_label": "   ",
                    "system_number": "  II  ",
                    "statement": "Theorem II.",
                }
            ]
        }
    )

    statement = resolved.as_dict()["statements"][0]
    assert statement["type"] == "Theorem"
    assert statement["author_label"] is None
    assert statement["system_number"] == "II"
    assert (
        statement_display_name_from_parts(
            statement["type"],
            statement["author_label"],
            statement["system_number"],
        )
        == "Theorem II"
    )


@pytest.mark.parametrize(
    "statement",
    [
        {
            "index": 0,
            "type": " " * STATEMENT_TYPE_MAX_CHARS + "Theorem",
            "author_label": "1",
            "system_number": "1",
            "statement": "Theorem 1.",
        },
        {
            "index": 0,
            "type": "Theorem",
            "author_label": None,
            "system_number": " " * STATEMENT_LABEL_MAX_CHARS + "1",
            "statement": "Theorem 1.",
        },
    ],
)
def test_statement_display_identity_rejects_values_only_beyond_supported_prefix(
    statement: dict[str, object],
) -> None:
    with pytest.raises(StatementIndexContractError, match="display metadata"):
        _app_resolved({"statements": [statement]})


def test_statement_display_name_uses_admitted_bounded_components() -> None:
    raw_type = "  " + "T" * STATEMENT_TYPE_MAX_CHARS
    raw_author = "  " + "1" * STATEMENT_LABEL_MAX_CHARS
    expected_type = raw_type[:STATEMENT_TYPE_MAX_CHARS].strip()
    expected_author = raw_author[:STATEMENT_LABEL_MAX_CHARS].strip()

    row = _app_resolved(
        {
            "statements": [
                {
                    "index": 0,
                    "type": raw_type,
                    "author_label": raw_author,
                    "system_number": "fallback",
                    "statement": "A statement.",
                }
            ]
        }
    ).statement_rows()[0]
    name = statement_display_name_from_parts(
        row.statement_type, row.author_label, row.system_number
    )

    assert name == f"{expected_type} {expected_author}"
    assert len(name) <= STATEMENT_DISPLAY_NAME_MAX_CHARS


async def test_statement_index_persists_canonical_display_components_under_postgres(
    session_factory,
) -> None:
    document_id = uuid4()
    raw_type = "  " + "T" * (STATEMENT_TYPE_MAX_CHARS + 20)
    raw_author = "  " + "A" * (STATEMENT_LABEL_MAX_CHARS + 20)
    raw_system = "  " + "S" * (STATEMENT_LABEL_MAX_CHARS + 20)
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=[
            {
                "index": 0,
                "type": raw_type,
                "author_label": raw_author,
                "system_number": raw_system,
                "statement": "Canonical display components.",
                "markdown_start_offset": 0,
                "markdown_end_offset": 1,
            },
            {
                "index": 1,
                "type": "  Lemma  ",
                "author_label": "  ",
                "system_number": "  II  ",
                "statement": "System-number fallback.",
                "markdown_start_offset": 0,
                "markdown_end_offset": 1,
            },
        ],
    )

    async with session_factory() as session:
        row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )
        names = await StatementIndexQueries(session).get_display_names_by_indices(
            document_id=document_id,
            statement_indices=[0, 1],
        )

    assert row is not None
    assert row.statement_type == raw_type[:STATEMENT_TYPE_MAX_CHARS].strip()
    assert row.author_label == raw_author[:STATEMENT_LABEL_MAX_CHARS].strip()
    assert row.system_number == raw_system[:STATEMENT_LABEL_MAX_CHARS].strip()
    assert len(row.statement_type) <= STATEMENT_TYPE_MAX_CHARS
    assert len(row.author_label) <= STATEMENT_LABEL_MAX_CHARS
    assert len(row.system_number) <= STATEMENT_LABEL_MAX_CHARS
    assert [item.name for item in names] == [
        f"{raw_type[:STATEMENT_TYPE_MAX_CHARS].strip()} "
        f"{raw_author[:STATEMENT_LABEL_MAX_CHARS].strip()}",
        "Lemma II",
    ]


def test_app_resolved_statements_projects_to_app_owned_fields() -> None:
    payload = {
        "top_level_debug": "drop me",
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "A\x00 statement.",
                "proof": "A\x00 proof.",
                "references": [
                    {"raw": "Lemma\x00 1", "resolved_index": 2},
                    {"resolved_index": 2},
                ],
                "equations": ["1.1"],
                "markdown_start_offset": 10,
                "markdown_end_offset": 20,
                "page_start_index": 0,
                "page_end_index": 0,
                "page_indices": [0],
                "pdf_regions": [
                    {
                        "page_index": 0,
                        "bbox_2d": [1, 2, 3, 4],
                        "text_excerpt": "drop me",
                    }
                ],
                "line_regions": [
                    {
                        "page_index": 0,
                        "bbox_2d": [5, 6, 7, 8],
                        "global_line_index": 3,
                        "text_excerpt": "drop me",
                    },
                    {
                        "page_index": 0,
                        "block_index": 1,
                        "line_index": 2,
                        "debug_note": "drop me",
                    },
                ],
                "proof_pdf_regions": [
                    {
                        "page_index": 1,
                        "bbox_2d": [9, 10, 11, 12],
                        "text_excerpt": "drop me",
                    }
                ],
                "proof_page_start_index": 1,
                "proof_page_end_index": 1,
                "proof_page_indices": [1],
                "proof_line_regions": [
                    {
                        "page_index": 1,
                        "bbox_2d": [13, 14, 15, 16],
                        "block_index": 4,
                        "line_index": 5,
                        "debug_note": "drop me",
                    }
                ],
                "part_file": "part_001.json",
                "part_statement_index": 0,
                "source_chunk": "chunk_001",
                "source_offsets": {"start": 0, "end": 12},
                "proof_source_offsets": {"start": 13, "end": 20},
                "research_debug": {"keep": False},
            }
        ],
        "summary": {"statements_total": 1, "note": "drop me"},
    }

    sanitized = _app_resolved(payload).as_dict()
    statement = sanitized["statements"][0]
    assert set(sanitized) == {"statements"}
    assert statement["statement"] == "A statement."
    assert statement["proof"] == "A proof."
    assert statement["references"] == [2]
    assert "used_by" not in statement
    assert statement["equations"] == ["1.1"]
    assert statement["markdown_start_offset"] == 10
    assert statement["markdown_end_offset"] == 20
    assert "page_start_index" not in statement
    assert "page_end_index" not in statement
    assert "page_indices" not in statement
    assert "proof_page_start_index" not in statement
    assert "proof_page_end_index" not in statement
    assert "proof_page_indices" not in statement
    assert statement["pdf_regions"] == [
        {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
    ]
    assert statement["line_regions"] == [
        {
            "page_index": 0,
            "bbox_2d": [5.0, 6.0, 7.0, 8.0],
            "global_line_index": 3,
        },
        {
            "page_index": 0,
            "bbox_2d": None,
            "block_index": 1,
            "line_index": 2,
        },
    ]
    assert statement["proof_pdf_regions"] == [
        {"page_index": 1, "bbox_2d": [9.0, 10.0, 11.0, 12.0]}
    ]
    assert statement["proof_line_regions"] == [
        {
            "page_index": 1,
            "bbox_2d": [13.0, 14.0, 15.0, 16.0],
            "block_index": 4,
            "line_index": 5,
        }
    ]
    assert "part_file" not in statement
    assert "part_statement_index" not in statement
    assert "source_chunk" not in statement
    assert "source_offsets" not in statement
    assert "proof_source_offsets" not in statement
    assert "research_debug" not in statement


def test_app_resolved_statements_preserves_empty_region_lists() -> None:
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "pdf_regions": [],
                "line_regions": [],
                "proof_pdf_regions": [],
                "proof_line_regions": [],
            }
        ]
    }

    statement = _app_resolved(payload).as_dict()["statements"][0]

    assert statement["pdf_regions"] == []
    assert statement["line_regions"] == []
    assert statement["proof_pdf_regions"] == []
    assert statement["proof_line_regions"] == []


def test_app_resolved_statements_exports_do_not_mutate_boundary() -> None:
    resolved = _app_resolved(
        {
            "statements": [
                {
                    "index": 0,
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "statement": "Lemma 1.",
                    "references": [{"resolved_index": 1}],
                },
                {
                    "index": 1,
                    "type": "Theorem",
                    "author_label": "2",
                    "statement": "Theorem 2.",
                },
            ]
        }
    )

    exported = resolved.as_dict()
    exported["statements"][0]["statement"] = "Changed."
    exported["statements"][0]["references"].append(99)
    exported["statements"].append(
        {
            "index": 99,
            "type": "Lemma",
            "author_label": "99",
            "statement": "Injected.",
        }
    )

    assert resolved.as_dict()["statements"][0]["statement"] == "Lemma 1."
    assert resolved.as_dict()["statements"][0]["references"] == [1]
    assert len(resolved.as_dict()["statements"]) == 2
    rows = resolved.statement_rows()
    assert rows[0].statement_text == "Lemma 1."
    assert rows[0].references == (1,)


def test_app_resolved_statement_rows_expose_typed_regions() -> None:
    resolved = _app_resolved(
        {
            "statements": [
                {
                    "index": 0,
                    "type": "Lemma",
                    "author_label": "1",
                    "statement": "Lemma 1.",
                    "pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                    "line_regions": [{"page_index": 0, "global_line_index": 3}],
                    "proof_pdf_regions": [{"page_index": 1, "bbox_2d": [5, 6, 7, 8]}],
                    "proof_line_regions": [
                        {"page_index": 1, "block_index": 2, "line_index": 4}
                    ],
                }
            ]
        }
    )

    row = resolved.statement_rows()[0]

    assert row.pdf_regions == (
        AppPdfRegion(page_index=0, bbox_2d=(1.0, 2.0, 3.0, 4.0)),
    )
    assert row.line_regions == (
        AppLineRegion(page_index=0, bbox_2d=None, global_line_index=3),
    )
    assert row.proof_pdf_regions == (
        AppPdfRegion(page_index=1, bbox_2d=(5.0, 6.0, 7.0, 8.0)),
    )
    assert row.proof_line_regions == (
        AppLineRegion(
            page_index=1,
            bbox_2d=None,
            block_index=2,
            line_index=4,
        ),
    )


async def test_statement_regions_are_admitted_but_not_republished(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    calls = {
        "admit_pdf": 0,
        "admit_line": 0,
    }
    original_admit_pdf = statement_sanitization.normalize_pdf_regions_for_app
    original_admit_line = statement_sanitization.normalize_line_regions_for_app

    def count_admit_pdf(value, *, field_name="pdf_regions"):
        calls["admit_pdf"] += 1
        return original_admit_pdf(value, field_name=field_name)

    def count_admit_line(value, *, field_name="line_regions"):
        calls["admit_line"] += 1
        return original_admit_line(value, field_name=field_name)

    monkeypatch.setattr(
        statement_sanitization,
        "normalize_pdf_regions_for_app",
        count_admit_pdf,
    )
    monkeypatch.setattr(
        statement_sanitization,
        "normalize_line_regions_for_app",
        count_admit_line,
    )
    resolved = _app_resolved(
        {
            "statements": [
                {
                    "index": 0,
                    "type": "Lemma",
                    "author_label": "1",
                    "statement": "Lemma 1.",
                    "markdown_start_offset": 0,
                    "markdown_end_offset": 8,
                    "pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                    "line_regions": [{"page_index": 0, "global_line_index": 1}],
                    "proof_pdf_regions": [{"page_index": 0, "bbox_2d": [5, 6, 7, 8]}],
                    "proof_line_regions": [
                        {"page_index": 0, "block_index": 1, "line_index": 2}
                    ],
                }
            ]
        }
    )
    assert calls == {
        "admit_pdf": 2,
        "admit_line": 2,
    }

    async with session_factory() as session:
        await StatementIndexRepository(session).publish_for_document(
            document_id=document_id,
            app_resolved_statements=resolved,
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    assert calls == {
        "admit_pdf": 2,
        "admit_line": 2,
    }


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("pdf_regions", None),
        ("line_regions", {}),
        ("proof_pdf_regions", "bad"),
        ("proof_line_regions", [{"page_index": 0, "line_index": 1}]),
        ("pdf_regions", [{"page_index": 0, "bbox_2d": [1, 2, math.inf, 4]}]),
        ("proof_pdf_regions", [{"page_index": 0, "bbox_2d": [3, 2, 1, 4]}]),
        ("proof_line_regions", [{"page_index": 0, "bbox_2d": [1, 5, 3, 4]}]),
    ],
)
def test_app_resolved_statements_rejects_malformed_region_fields(
    field_name: str,
    value: object,
) -> None:
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                field_name: value,
            }
        ]
    }

    with pytest.raises(RegionGeometryContractError, match=field_name):
        _app_resolved(payload)


def test_app_resolved_statements_rejects_non_dict_pipeline_payload() -> None:
    with pytest.raises(StatementIndexContractError, match="must be a dictionary"):
        AppResolvedStatements.from_pipeline_payload([])


@pytest.mark.parametrize(
    "payload,match",
    [
        ({}, "statements list"),
        ({"statements": "bad"}, "statements must be a list"),
        ({"statements": ["bad"]}, "must be a dictionary"),
        (
            {
                "statements": [
                    {
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                    }
                ]
            },
            "missing required index",
        ),
        (
            {
                "statements": [
                    {
                        "index": "bad",
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                    }
                ]
            },
            "strict integer",
        ),
        (
            {
                "statements": [
                    {
                        "index": True,
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                    }
                ]
            },
            "strict integer",
        ),
        (
            {"statements": [{"index": 0, "statement": "Missing display metadata."}]},
            "display metadata",
        ),
        (
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "system_number": None,
                        "statement": "Lemma 1.",
                    }
                ]
            },
            "non-empty system number",
        ),
        (
            {
                "statements": [
                    {
                        "index": 0,
                        "type": 1,
                        "author_label": "1",
                        "statement": "Lemma 1.",
                    }
                ]
            },
            "display field type",
        ),
        (
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": 1,
                        "system_number": "1",
                        "statement": "Lemma 1.",
                    }
                ]
            },
            "display field author_label",
        ),
        (
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "   ",
                    }
                ]
            },
            "non-empty string",
        ),
        (
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                    },
                    {
                        "index": 0,
                        "type": "Theorem",
                        "author_label": "2",
                        "statement": "Theorem 2.",
                    },
                ]
            },
            "Duplicate statement index",
        ),
        (
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                        "markdown_start_offset": "bad",
                        "markdown_end_offset": 1,
                    }
                ]
            },
            "markdown_start_offset",
        ),
        (
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                        "markdown_start_offset": 5,
                    }
                ]
            },
            "missing markdown_end_offset",
        ),
        (
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                        "proof_markdown_start_offset": 5,
                        "proof_markdown_end_offset": 4,
                    }
                ]
            },
            "proof_markdown_start_offset/proof_markdown_end_offset",
        ),
        (
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                        "proof": 123,
                    }
                ]
            },
            "field proof",
        ),
        (
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                        "equations": "bad",
                    }
                ]
            },
            "field equations",
        ),
        (
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                        "equations": ["1.1", 2],
                    }
                ]
            },
            "equations\\[1\\]",
        ),
    ],
)
def test_app_resolved_statements_rejects_malformed_pipeline_payload(
    payload: dict[str, object],
    match: str,
) -> None:
    with pytest.raises(StatementIndexContractError, match=match):
        _app_resolved(payload)


def test_app_resolved_statements_accepts_line_only_locations_when_offsets_absent() -> (
    None
):
    payload = AppResolvedStatements.from_pipeline_payload(
        {
            "statements": [
                {
                    "index": 0,
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "statement": "Lemma 1.",
                    "markdown_start_offset": None,
                    "markdown_end_offset": None,
                    "markdown_start_line": 7,
                    "markdown_end_line": 8,
                    "proof_markdown_start_offset": None,
                    "proof_markdown_end_offset": None,
                    "proof_markdown_start_line": 9,
                    "proof_markdown_end_line": 10,
                }
            ]
        }
    ).as_dict()

    statement = payload["statements"][0]
    assert statement["markdown_start_offset"] is None
    assert statement["markdown_end_offset"] is None
    assert statement["markdown_start_line"] == 7
    assert statement["markdown_end_line"] == 8
    assert statement["proof_markdown_start_offset"] is None
    assert statement["proof_markdown_end_offset"] is None
    assert statement["proof_markdown_start_line"] == 9
    assert statement["proof_markdown_end_line"] == 10


def test_app_resolved_statements_strips_supplied_used_by() -> None:
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "system_number": "1",
                "statement": "Lemma 1.",
                "references": [],
                "used_by": [1, {"statement_index": 1}, True],
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "statement": "Theorem 2.",
                "references": [],
            },
        ]
    }

    sanitized = AppResolvedStatements.from_pipeline_payload(payload).as_dict()

    assert "used_by" not in sanitized["statements"][0]


def test_publication_projects_trusted_rows_without_reentering_admission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = AppResolvedStatements.from_pipeline_payload(
        {
            "statements": [
                {
                    "index": 0,
                    "type": "Theorem",
                    "author_label": "1",
                    "system_number": "1",
                    "statement": "Semantic theorem text.",
                    "proof": "Semantic proof text without a selected range.",
                    "markdown_start_offset": 0,
                    "markdown_end_offset": 10,
                    "proof_markdown_start_line": 2,
                    "proof_markdown_end_line": 3,
                    "proof_pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                    "references": [1, 2],
                },
                {
                    "index": 1,
                    "type": "Lemma",
                    "author_label": "2",
                    "system_number": "2",
                    "statement": "Unlocated lemma.",
                },
                {
                    "index": 2,
                    "type": "Corollary",
                    "author_label": "3",
                    "system_number": "3",
                    "statement": "Located corollary.",
                    "markdown_start_offset": 20,
                    "markdown_end_offset": 30,
                },
            ]
        }
    )

    def reject_readmission(_payload: object) -> tuple[object, ...]:
        raise AssertionError("trusted rows must not re-enter pipeline admission")

    monkeypatch.setattr(
        statement_sanitization,
        "_sanitize_resolved_statements_for_app",
        reject_readmission,
    )

    projection = project_publishable_statements(resolved)

    assert projection.unlocated_statement_count == 1
    assert projection.omitted_proof_count == 1
    assert [row.statement_index for row in projection.statements.statement_rows()] == [
        0,
        2,
    ]
    theorem = projection.statements.as_dict()["statements"][0]
    assert theorem["references"] == [2]
    assert theorem["proof"] is None
    assert not any(key.startswith("proof_") for key in theorem)

    original = resolved.as_dict()["statements"][0]
    assert original["proof"] == "Semantic proof text without a selected range."
    assert original["references"] == [1, 2]


async def test_statement_index_persists_canonical_sanitized_values(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1\x00",
                "statement": "A\x00 statement.",
                "markdown_start_offset": 0,
                "markdown_end_offset": 1,
                "proof_pdf_regions": [
                    {
                        "page_index": 0,
                        "bbox_2d": [1, 2, 3, 4],
                        "text_excerpt": "Bad\x00 proof region",
                    }
                ],
                "references": [],
                "source_offsets": {"start": 0, "end": "bad\x00"},
                "debug_note": "Bad\x00 debug",
            }
        ],
        "summary": {"note": "bad\x00char"},
    }
    app_resolved_statements = _app_resolved(payload)

    async with session_factory() as session:
        await StatementIndexRepository(session).publish_for_document(
            document_id=document_id,
            app_resolved_statements=app_resolved_statements,
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        assert row is not None
        assert row.author_label == "1"
        assert row.statement_text == "A statement."
