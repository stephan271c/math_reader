from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import func, select

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag.retrieval_results import RetrievalResult
from app.region_geometry import AppLineRegion, AppPdfRegion, RegionGeometryContractError
from app.statement_index.context import (
    statement_context,
    statement_contexts_for_retrieval_results,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.mentions import resolve_mentioned_statement_context
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from app.statement_index.service import StatementIndexService

OCR_MARKDOWN = "Lemma 1. A.\nProof of Lemma 1.\n\nTheorem 2. By Lemma 1, B."


def _context_statement(**overrides: Any) -> SimpleNamespace:
    values: dict[str, Any] = {
        "document_id": uuid4(),
        "statement_index": 4,
        "statement_type": None,
        "author_label": None,
        "system_number": None,
        "statement_text": "Statement text.",
        "proof_text": None,
        "labels": [],
        "references": [],
        "used_by": [],
        "markdown_start_offset": None,
        "markdown_end_offset": None,
        "markdown_start_line": None,
        "markdown_end_line": None,
        "page_indices": [],
        "pdf_regions": [],
        "line_regions": [],
        "proof_markdown_start_offset": None,
        "proof_markdown_end_offset": None,
        "proof_markdown_start_line": None,
        "proof_markdown_end_line": None,
        "proof_page_indices": [],
        "proof_pdf_regions": [],
        "proof_line_regions": [],
    }
    values.update(overrides)
    return SimpleNamespace(**values)


async def _seed_document(
    session_factory,
    *,
    document_id,
) -> None:
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
            content_type="application/pdf",
            file_size=15,
            checksum_sha256="a" * 64,
            status=DocumentStatus.statements_ready,
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            ocr_markdown=OCR_MARKDOWN,
            ocr_blocks_json=[],
        )
        session.add(document)
        session.add(artifact)
        await session.commit()


def _resolved_payload() -> dict:
    theorem = "Theorem 2. By Lemma 1, B."
    theorem_start = OCR_MARKDOWN.index(theorem)
    return {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "system_number": "1",
                "statement": "Lemma 1. A.",
                "proof": "Proof of Lemma 1.",
                "part_file": "chunk_001.json",
                "part_statement_index": 0,
                "source_chunk": "chunk_001",
                "source_offsets": {"start": 0, "end": 11},
                "markdown_start_offset": 0,
                "markdown_end_offset": 11,
                "pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                "line_regions": [{"page_index": 0, "block_index": 0, "line_index": 1}],
                "proof_markdown_start_offset": 12,
                "proof_markdown_end_offset": 29,
                "proof_pdf_regions": [{"page_index": 0, "bbox_2d": [1, 5, 3, 6]}],
                "proof_line_regions": [
                    {"page_index": 0, "block_index": 0, "line_index": 2}
                ],
                "equations": ["1.1"],
                "references": [],
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "system_number": "2",
                "statement": "Theorem 2. By Lemma 1, B.",
                "markdown_start_offset": theorem_start,
                "markdown_end_offset": theorem_start + len(theorem),
                "references": [0],
            },
        ],
        "summary": {"statements_total": 2},
    }


def _app_resolved(payload: dict[str, Any]) -> AppResolvedStatements:
    return AppResolvedStatements.from_pipeline_payload(payload)


def _canonical_json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


async def _seed_statement_index(
    session_factory,
    *,
    document_id,
    statements: list[dict[str, Any]],
) -> None:
    await _seed_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved({"statements": statements}),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()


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

    assert not hasattr(resolved, "payload")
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


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("pdf_regions", None),
        ("line_regions", {}),
        ("proof_pdf_regions", "bad"),
        ("proof_line_regions", [{"page_index": 0, "line_index": 1}]),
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


async def test_statement_index_source_hash_uses_projected_app_payload(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    base_payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "references": [{"resolved_index": 1}],
                "pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                "line_regions": [{"page_index": 0, "block_index": 0, "line_index": 1}],
                "proof_pdf_regions": [{"page_index": 1, "bbox_2d": [5, 6, 7, 8]}],
                "proof_line_regions": [{"page_index": 1, "global_line_index": 2}],
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "statement": "Theorem 2.",
            },
        ],
    }
    transient_payload = {
        **base_payload,
        "statements": [
            {
                **base_payload["statements"][0],
                "part_file": "part_001.json",
                "part_statement_index": 0,
                "source_chunk": "chunk_001",
                "source_offsets": {"start": 0, "end": 8},
                "proof_source_offsets": {"start": 9, "end": 10},
                "debug_note": "first",
                "pdf_regions": [
                    {
                        **base_payload["statements"][0]["pdf_regions"][0],
                        "text_excerpt": "first",
                    }
                ],
                "line_regions": [
                    {
                        **base_payload["statements"][0]["line_regions"][0],
                        "text_excerpt": "first",
                    }
                ],
                "proof_pdf_regions": [
                    {
                        **base_payload["statements"][0]["proof_pdf_regions"][0],
                        "text_excerpt": "first",
                    }
                ],
                "proof_line_regions": [
                    {
                        **base_payload["statements"][0]["proof_line_regions"][0],
                        "text_excerpt": "first",
                    }
                ],
            },
            {
                **base_payload["statements"][1],
                "debug_note": "second",
            },
        ],
        "summary": {"statements_total": 2},
    }
    changed_transient_payload = {
        **transient_payload,
        "statements": [
            {
                **transient_payload["statements"][0],
                "part_file": "part_999.json",
                "source_chunk": "chunk_999",
                "source_offsets": {"start": 100, "end": 200},
                "debug_note": "changed",
                "pdf_regions": [
                    {
                        **transient_payload["statements"][0]["pdf_regions"][0],
                        "text_excerpt": "changed",
                    }
                ],
                "line_regions": [
                    {
                        **transient_payload["statements"][0]["line_regions"][0],
                        "text_excerpt": "changed",
                    }
                ],
                "proof_pdf_regions": [
                    {
                        **transient_payload["statements"][0]["proof_pdf_regions"][0],
                        "text_excerpt": "changed",
                    }
                ],
                "proof_line_regions": [
                    {
                        **transient_payload["statements"][0]["proof_line_regions"][0],
                        "text_excerpt": "changed",
                    }
                ],
            },
            {
                **transient_payload["statements"][1],
                "debug_note": "changed",
            },
        ],
    }

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(transient_payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        first_hash = await session.scalar(
            select(DocumentStatement.source_resolved_statements_sha256).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(changed_transient_payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        second_hash = await session.scalar(
            select(DocumentStatement.source_resolved_statements_sha256).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )
        await session.commit()

    assert first_hash == second_hash
    assert first_hash == _canonical_json_sha256(_app_resolved(base_payload).as_dict())
    assert first_hash != _canonical_json_sha256(transient_payload)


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
                        "references": [{"raw": "Lemma 2"}],
                    }
                ]
            },
            "resolved_index",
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
                        "markdown_start_offset": None,
                        "markdown_end_offset": None,
                        "markdown_start_line": 7,
                        "markdown_end_line": 8,
                    }
                ]
            },
            "non-null markdown_start_offset",
        ),
        (
            {
                "statements": [
                    {
                        "index": 0,
                        "type": "Lemma",
                        "author_label": "1",
                        "statement": "Lemma 1.",
                        "proof_markdown_start_offset": None,
                        "proof_markdown_end_offset": None,
                        "proof_markdown_start_line": 9,
                        "proof_markdown_end_line": 10,
                    }
                ]
            },
            "non-null proof_markdown_start_offset",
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
        AppResolvedStatements.from_pipeline_payload(payload)


def test_app_resolved_statements_rejects_null_offsets_instead_of_line_fallback() -> (
    None
):
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "markdown_start_offset": None,
                "markdown_end_offset": None,
                "markdown_start_line": 7,
                "markdown_end_line": 8,
            }
        ]
    }

    with pytest.raises(
        StatementIndexContractError,
        match="non-null markdown_start_offset",
    ):
        AppResolvedStatements.from_pipeline_payload(payload)


def test_app_resolved_statements_strips_page_hint_fields_from_hash_payload() -> None:
    base_payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
            }
        ]
    }
    hinted_payload = {
        "statements": [
            {
                **base_payload["statements"][0],
                "page_start_index": "bad",
                "page_end_index": -2,
                "page_indices": [99, True, "bad"],
                "proof_page_start_index": 4,
                "proof_page_end_index": 3,
                "proof_page_indices": {"bad": 1},
            }
        ]
    }

    base_sanitized = AppResolvedStatements.from_pipeline_payload(base_payload).as_dict()
    hinted_sanitized = AppResolvedStatements.from_pipeline_payload(
        hinted_payload
    ).as_dict()
    statement = hinted_sanitized["statements"][0]

    assert hinted_sanitized == base_sanitized
    assert _canonical_json_sha256(hinted_sanitized) == _canonical_json_sha256(
        base_sanitized
    )
    assert "page_start_index" not in statement
    assert "page_end_index" not in statement
    assert "page_indices" not in statement
    assert "proof_page_start_index" not in statement
    assert "proof_page_end_index" not in statement
    assert "proof_page_indices" not in statement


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
                    "statement": "Lemma 1.",
                    "markdown_start_line": 7,
                    "markdown_end_line": 8,
                    "proof_markdown_start_line": 9,
                    "proof_markdown_end_line": 10,
                }
            ]
        }
    ).as_dict()

    statement = payload["statements"][0]
    assert "markdown_start_offset" not in statement
    assert "markdown_end_offset" not in statement
    assert statement["markdown_start_line"] == 7
    assert statement["markdown_end_line"] == 8
    assert "proof_markdown_start_offset" not in statement
    assert "proof_markdown_end_offset" not in statement
    assert statement["proof_markdown_start_line"] == 9
    assert statement["proof_markdown_end_line"] == 10


@pytest.mark.parametrize(
    "used_by",
    [
        [1],
        [{"statement_index": 1}],
        [1, {"statement_index": 1}, 0],
        "bad",
        [{"note": "bad"}],
        [True],
    ],
)
def test_app_resolved_statements_strips_supplied_used_by(used_by: object) -> None:
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "references": [],
                "used_by": used_by,
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "statement": "Theorem 2.",
                "references": [],
            },
        ]
    }

    sanitized = AppResolvedStatements.from_pipeline_payload(payload).as_dict()

    assert "used_by" not in sanitized["statements"][0]


def test_app_resolved_statements_requires_factory() -> None:
    with pytest.raises(TypeError, match="from_pipeline_payload"):
        AppResolvedStatements(_payload={})


async def test_statement_index_replacement_requires_app_resolved_statements(
    session_factory,
) -> None:
    async with session_factory() as session:
        with pytest.raises(TypeError, match="AppResolvedStatements"):
            await StatementIndexRepository(session).replace_for_document(
                document_id=uuid4(),
                app_resolved_statements={"statements": []},  # type: ignore[arg-type]
                ocr_markdown=OCR_MARKDOWN,
            )


async def test_statement_index_replacement_requires_markdown_before_deleting_rows(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.flush()

        with pytest.raises(TypeError, match="OCR markdown"):
            await repository.replace_for_document(
                document_id=document_id,
                app_resolved_statements=_app_resolved({"statements": []}),
                ocr_markdown=None,  # type: ignore[arg-type]
            )

        rows = (
            await session.scalars(
                select(DocumentStatement)
                .where(DocumentStatement.document_id == document_id)
                .order_by(DocumentStatement.statement_index.asc())
            )
        ).all()

    assert [row.statement_text for row in rows] == [
        "Lemma 1. A.",
        "Theorem 2. By Lemma 1, B.",
    ]


async def test_statement_index_replacement_preserves_rows_when_validation_fails(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.flush()

        with pytest.raises(
            StatementIndexContractError, match="unknown statement index"
        ):
            await repository.replace_for_document(
                document_id=document_id,
                app_resolved_statements=_app_resolved(
                    {
                        "statements": [
                            {
                                "index": 0,
                                "type": "Lemma",
                                "author_label": "1",
                                "statement": "Replacement with bad pointer.",
                                "references": [999],
                            }
                        ]
                    }
                ),
                ocr_markdown=OCR_MARKDOWN,
            )

        rows = (
            await session.scalars(
                select(DocumentStatement)
                .where(DocumentStatement.document_id == document_id)
                .order_by(DocumentStatement.statement_index.asc())
            )
        ).all()

    assert [row.statement_text for row in rows] == [
        "Lemma 1. A.",
        "Theorem 2. By Lemma 1, B.",
    ]


def test_statement_context_name_requires_app_visible_statement_metadata() -> None:
    metadata_backed = statement_context(
        _context_statement(statement_type="Theorem", author_label="4.5")
    )

    assert metadata_backed["name"] == "Theorem 4.5"
    with pytest.raises(ValueError, match="statement type and label"):
        statement_context(_context_statement(statement_type="Theorem"))
    with pytest.raises(ValueError, match="statement type and label"):
        statement_context(_context_statement())


def test_statement_context_does_not_fallback_to_proof_location() -> None:
    context = statement_context(
        _context_statement(
            statement_type="Theorem",
            author_label="4.5",
            proof_text="Proof.",
            proof_markdown_start_line=12,
            proof_markdown_end_line=14,
            proof_page_indices=[2],
            proof_pdf_regions=[
                AppPdfRegion(page_index=2, bbox_2d=(5.0, 6.0, 7.0, 8.0))
            ],
            proof_line_regions=[
                AppLineRegion(page_index=2, bbox_2d=(1.0, 2.0, 3.0, 4.0))
            ],
        )
    )

    assert context["markdown_start_line"] is None
    assert context["markdown_end_line"] is None
    assert context["page_indices"] == []
    assert context["pdf_regions"] == []
    assert context["line_regions"] == []
    assert context["proof_markdown_start_line"] == 12
    assert context["proof_markdown_end_line"] == 14
    assert context["proof_page_indices"] == [2]
    assert context["proof_pdf_regions"] == [
        {"page_index": 2, "bbox_2d": [5.0, 6.0, 7.0, 8.0]}
    ]
    assert context["proof_line_regions"] == [
        {"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
    ]


async def test_statement_contexts_for_retrieval_results_enriches_relationship_names(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        session.add_all(
            [
                DocumentStatement(
                    document_id=document_id,
                    statement_index=0,
                    statement_type="Theorem",
                    author_label="4.1",
                    statement_text="Theorem 4.1.",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=1,
                    statement_type="Proposition",
                    author_label="4.3",
                    statement_text="Proposition 4.3.",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=2,
                    statement_type="Lemma",
                    author_label="4.5",
                    statement_text="Lemma 4.5.",
                    references=[0, 1, 1],
                    used_by=[3, 3],
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=3,
                    statement_type="Corollary",
                    author_label="4.6",
                    statement_text="Corollary 4.6.",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                ),
            ]
        )
        await session.commit()

    class RecordingStatementIndexService:
        def __init__(self, service: StatementIndexService) -> None:
            self.service = service
            self.requests: list[list[int]] = []

        async def get_statements_by_indices(self, **kwargs):
            self.requests.append(list(kwargs["statement_indices"]))
            return await self.service.get_statements_by_indices(**kwargs)

        async def list_catalog_by_document(self, **kwargs):
            return await self.service.list_catalog_by_document(**kwargs)

    retrieval_results = [
        RetrievalResult(
            document_id=document_id,
            chunk_id="chunk-a",
            score=0.9,
            text="Lemma 4.5 uses earlier statements.",
            markdown_start_offset=None,
            markdown_end_offset=None,
            markdown_start_line=None,
            markdown_end_line=None,
            page_indices=[],
            pdf_regions=[],
            line_regions=[],
            statement_indices=[2, 1],
            math_spans=[],
        ),
        RetrievalResult(
            document_id=document_id,
            chunk_id="chunk-b",
            score=0.8,
            text="The same lemma appears again.",
            markdown_start_offset=None,
            markdown_end_offset=None,
            markdown_start_line=None,
            markdown_end_line=None,
            page_indices=[],
            pdf_regions=[],
            line_regions=[],
            statement_indices=[1, 2],
            math_spans=[],
        ),
    ]

    async with session_factory() as session:
        service = RecordingStatementIndexService(StatementIndexService(session))
        contexts = await statement_contexts_for_retrieval_results(
            service=service,
            results=retrieval_results,
            document_titles={document_id: "Doc"},
        )

    assert service.requests == [[2, 1]]
    assert [item["name"] for item in contexts[(document_id, "chunk-a")]] == [
        "Lemma 4.5",
        "Proposition 4.3",
    ]
    assert [item["name"] for item in contexts[(document_id, "chunk-b")]] == [
        "Proposition 4.3",
        "Lemma 4.5",
    ]
    lemma_context = contexts[(document_id, "chunk-a")][0]
    assert lemma_context["document_title"] == "Doc"
    assert lemma_context["reference_names"] == ["Theorem 4.1", "Proposition 4.3"]
    assert lemma_context["used_by_names"] == ["Corollary 4.6"]
    assert "references" not in lemma_context
    assert "used_by" not in lemma_context


async def test_statement_contexts_for_retrieval_results_rejects_unresolved_indices(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        service = StatementIndexService(session)
        with pytest.raises(StatementIndexContractError) as exc_info:
            await statement_contexts_for_retrieval_results(
                service=service,
                results=[
                    RetrievalResult(
                        document_id=document_id,
                        chunk_id="chunk-missing",
                        score=0.9,
                        text="Missing statement.",
                        markdown_start_offset=None,
                        markdown_end_offset=None,
                        markdown_start_line=None,
                        markdown_end_line=None,
                        page_indices=[],
                        pdf_regions=[],
                        line_regions=[],
                        statement_indices=[999],
                        math_spans=[],
                    )
                ],
                document_titles={document_id: "Doc"},
            )

    message = str(exc_info.value)
    assert str(document_id) in message
    assert "chunk-missing" in message
    assert "statement_index=999" in message


async def test_statement_contexts_for_retrieval_results_keeps_empty_indices_empty(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    result = RetrievalResult(
        document_id=document_id,
        chunk_id="chunk-empty",
        score=0.9,
        text="No statements.",
        markdown_start_offset=None,
        markdown_end_offset=None,
        markdown_start_line=None,
        markdown_end_line=None,
        page_indices=[],
        pdf_regions=[],
        line_regions=[],
        statement_indices=[],
        math_spans=[],
    )

    async with session_factory() as session:
        contexts = await statement_contexts_for_retrieval_results(
            service=StatementIndexService(session),
            results=[result],
            document_titles={document_id: "Doc"},
        )

    assert contexts[(document_id, "chunk-empty")] == []


async def test_statement_index_app_serialization_round_trips_valid_relationships(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1. A.",
                "references": [],
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "statement": "Theorem 2. By Lemma 1.",
                "references": [
                    0,
                    0,
                    {"resolved_index": 0},
                ],
            },
        ]
    }

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        rows = (
            await session.scalars(
                select(DocumentStatement)
                .where(DocumentStatement.document_id == document_id)
                .order_by(DocumentStatement.statement_index.asc())
            )
        ).all()
        rows_by_index = {row.statement_index: row for row in rows}
        assert set(rows_by_index) == {0, 1}
        assert rows_by_index[0].references == []
        assert rows_by_index[0].used_by == [1]
        assert rows_by_index[1].references == [0]
        assert rows_by_index[1].used_by == []

        statements = await StatementIndexService(session).list_by_document(
            document_id=document_id
        )

    by_index = {statement.statement_index: statement for statement in statements}
    assert set(by_index) == {0, 1}
    assert by_index[0].used_by == [1]
    assert by_index[1].references == [0]
    assert all(
        isinstance(pointer_index, int) and not isinstance(pointer_index, bool)
        for statement in statements
        for pointer_index in [*statement.references, *statement.used_by]
    )


async def test_statement_index_replace_and_query_methods(session_factory) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        service = StatementIndexService(session)
        lemma = await service.get_statement(document_id=document_id, statement_index=0)
        assert lemma is not None
        assert lemma.statement_text == "Lemma 1. A."
        assert lemma.proof_text == "Proof of Lemma 1."
        assert lemma.markdown_start_offset == 0
        assert lemma.markdown_end_offset == 11
        assert lemma.markdown_start_line == 1
        assert lemma.markdown_end_line == 1
        assert lemma.page_indices == [0]
        assert lemma.page_start_index == 0
        assert lemma.page_end_index == 0
        assert lemma.pdf_regions == [
            AppPdfRegion(page_index=0, bbox_2d=(1.0, 2.0, 3.0, 4.0))
        ]
        assert lemma.line_regions == [
            AppLineRegion(page_index=0, bbox_2d=None, block_index=0, line_index=1)
        ]
        assert lemma.proof_markdown_start_offset == 12
        assert lemma.proof_markdown_end_offset == 29
        assert lemma.proof_markdown_start_line == 2
        assert lemma.proof_markdown_end_line == 2
        assert lemma.proof_page_indices == [0]
        assert lemma.proof_pdf_regions == [
            AppPdfRegion(page_index=0, bbox_2d=(1.0, 5.0, 3.0, 6.0))
        ]
        assert lemma.proof_line_regions == [
            AppLineRegion(page_index=0, bbox_2d=None, block_index=0, line_index=2)
        ]
        assert lemma.equations == ["1.1"]
        assert lemma.used_by == [1]

        by_label = await service.find_by_label(
            document_id=document_id,
            statement_type="lemma",
            label="1",
        )
        assert [item.statement_index for item in by_label] == [0]

        overlapping = await service.find_overlapping_offsets(
            document_id=document_id,
            start=5,
            end=20,
        )
        assert [item.statement_index for item in overlapping] == [0]

        proof_overlapping = await service.find_overlapping_offsets(
            document_id=document_id,
            start=15,
            end=20,
        )
        assert [item.statement_index for item in proof_overlapping] == [0]

        listed = await service.list_by_document(document_id=document_id)
        assert [item.statement_index for item in listed] == [0, 1]

        catalog = await service.list_catalog_by_document(document_id=document_id)
        assert [item.statement_index for item in catalog] == [0, 1]
        assert catalog[0].name == "Lemma 1"
        assert catalog[0].aliases == ["Lemma 1", "1"]
        assert not hasattr(catalog[0], "references")
        assert not hasattr(catalog[0], "used_by")
        assert not hasattr(catalog[0], "pdf_regions")
        assert not hasattr(catalog[0], "line_regions")
        assert not hasattr(catalog[0], "page_indices")
        assert not hasattr(catalog[0], "snippet")

        resolved_payload = await service.get_resolved_payload(document_id=document_id)
        payload_statement = resolved_payload["statements"][0]
        assert not hasattr(DocumentStatement, "equations_json")
        assert not hasattr(DocumentStatement, "references_json")
        assert not hasattr(DocumentStatement, "used_by_json")
        assert payload_statement["markdown_start_offset"] == 0
        assert payload_statement["markdown_start_line"] == 1
        assert payload_statement["page_indices"] == [0]
        assert payload_statement["pdf_regions"] == [
            {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
        ]
        assert payload_statement["proof_markdown_start_offset"] == 12
        assert payload_statement["proof_page_indices"] == [0]
        assert "source_chunk" not in payload_statement
        assert "source_offsets" not in payload_statement
        assert "document_offsets" not in payload_statement
        assert "highlight_regions" not in payload_statement
        assert "part_file" not in payload_statement
        assert "part_statement_index" not in payload_statement
        assert "proof_source_offsets" not in payload_statement
        assert "proof_document_offsets" not in payload_statement
        assert "proof_highlight_regions" not in payload_statement
        assert payload_statement["equations"] == ["1.1"]
        assert payload_statement["references"] == []
        assert payload_statement["used_by"] == [1]
        assert resolved_payload["statements"][1]["proof"] is None
        assert "proof_markdown_start_offset" not in resolved_payload["statements"][1]
        assert resolved_payload["statements"][1]["references"] == [0]


async def test_statement_index_serialization_raises_for_malformed_pdf_regions_json(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=_resolved_payload()["statements"],
    )

    async with session_factory() as session:
        row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )
        assert row is not None
        row.pdf_regions_json = {"bad": 1}  # type: ignore[assignment]
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(RegionGeometryContractError) as exc_info:
            await StatementIndexService(session).get_statement(
                document_id=document_id,
                statement_index=0,
            )

    message = str(exc_info.value)
    assert "pdf_regions_json" in message
    assert str(document_id) in message
    assert "statement_index=0" in message


async def test_statement_index_serialization_raises_for_malformed_line_regions_json(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=_resolved_payload()["statements"],
    )

    async with session_factory() as session:
        row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )
        assert row is not None
        row.line_regions_json = [{"page_index": 0, "line_index": 1}]
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(RegionGeometryContractError) as exc_info:
            await StatementIndexService(session).get_statement(
                document_id=document_id,
                statement_index=0,
            )

    message = str(exc_info.value)
    assert "line_regions_json" in message
    assert str(document_id) in message
    assert "statement_index=0" in message


@pytest.mark.parametrize(
    "field_name,value,member_context",
    [
        ("page_indices_json", {"bad": 1}, None),
        ("proof_page_indices_json", [True], "[0]"),
        ("references", [True, "1"], "[0]"),
        ("used_by", {"bad": 1}, None),
    ],
)
async def test_statement_index_persisted_list_contract_errors_include_context(
    session_factory,
    field_name: str,
    value: object,
    member_context: str | None,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        statement = DocumentStatement(
            document_id=document_id,
            statement_index=0,
            statement_type="Lemma",
            author_label="1",
            statement_text="Lemma 1.",
            pdf_regions_json=[],
            line_regions_json=[],
            proof_pdf_regions_json=[],
            proof_line_regions_json=[],
        )
        setattr(statement, field_name, value)
        session.add(statement)
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(StatementIndexContractError) as exc_info:
            await StatementIndexService(session).list_by_document(
                document_id=document_id
            )

    message = str(exc_info.value)
    assert field_name in message
    assert str(document_id) in message
    assert "statement_index=0" in message
    if member_context is not None:
        assert member_context in message


async def test_statement_index_round_trips_valid_pointer_payload(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "references": [1, 1],
                "used_by": [],
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "statement": "Theorem 2.",
                "references": [
                    0,
                    {"resolved_index": 0},
                ],
                "used_by": [],
            },
        ]
    }

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        first_export = await StatementIndexService(session).get_resolved_payload(
            document_id=document_id
        )
        round_tripped_app_payload = AppResolvedStatements.from_pipeline_payload(
            first_export
        )
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=round_tripped_app_payload,
            ocr_markdown=OCR_MARKDOWN,
        )
        second_export = await StatementIndexService(session).get_resolved_payload(
            document_id=document_id
        )
        await session.commit()

    assert first_export["statements"][0]["references"] == [1]
    assert first_export["statements"][0]["used_by"] == [1]
    assert first_export["statements"][1]["references"] == [0]
    assert first_export["statements"][1]["used_by"] == [0]
    assert second_export["statements"][0]["references"] == [1]
    assert second_export["statements"][0]["used_by"] == [1]
    assert second_export["statements"][1]["references"] == [0]
    assert second_export["statements"][1]["used_by"] == [0]


def test_statement_index_rejects_malformed_pointer_payloads() -> None:
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "references": [True],
            }
        ]
    }

    with pytest.raises(StatementIndexContractError, match="references"):
        _app_resolved(payload)


async def test_statement_index_replacement_is_idempotent_and_dedupes_label_results(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        payload = _resolved_payload()
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        statement_count = await session.scalar(select(func.count(DocumentStatement.id)))
        label_count = await session.scalar(
            select(func.count()).select_from(DocumentStatementLabel)
        )
        assert statement_count == 2
        assert label_count == 4

        by_label = await StatementIndexService(session).find_by_label(
            document_id=document_id,
            statement_type="Lemma",
            label="1",
        )
        assert [item.statement_index for item in by_label] == [0]


async def test_mentioned_statement_resolver_finds_metadata_in_longer_message(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "4.1",
                            "statement": "Theorem 4.1.",
                        },
                        {
                            "index": 1,
                            "type": "Proposition",
                            "author_label": "4.3",
                            "statement": "Proposition 4.3.",
                        },
                        {
                            "index": 2,
                            "type": "Lemma",
                            "author_label": "4.5",
                            "statement": "Lemma 4.5.",
                            "proof": "Proof of Lemma 4.5.",
                            "markdown_start_line": 120,
                            "markdown_end_line": 128,
                            "proof_markdown_start_line": 129,
                            "proof_markdown_end_line": 160,
                            "references": [0, 1],
                        },
                        {
                            "index": 3,
                            "type": "Theorem",
                            "author_label": "4.7",
                            "statement": "Theorem 4.7.",
                            "references": [2],
                        },
                    ]
                }
            ),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        mentions = await resolve_mentioned_statement_context(
            session=session,
            document_id=document_id,
            text="How does Lemma 4.5 depend on previous results?",
        )

    assert mentions == (
        {
            "document_id": str(document_id),
            "document_title": "Doc",
            "statement_index": 2,
            "name": "Lemma 4.5",
            "reference_names": ["Theorem 4.1", "Proposition 4.3"],
            "used_by_names": ["Theorem 4.7"],
            "markdown_start_line": 120,
            "markdown_end_line": 128,
            "proof_markdown_start_line": 129,
            "proof_markdown_end_line": 160,
        },
    )


async def test_mentioned_statement_resolver_rejects_dangling_relationships(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Lemma",
                            "author_label": "4.5",
                            "statement": "Lemma 4.5.",
                        }
                    ]
                }
            ),
            ocr_markdown=OCR_MARKDOWN,
        )
        row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )
        assert row is not None
        row.references = [999]
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(
            StatementIndexContractError, match="target_statement_index=999"
        ):
            await resolve_mentioned_statement_context(
                session=session,
                document_id=document_id,
                text="How does Lemma 4.5 depend on previous results?",
            )


async def test_mentioned_statement_resolver_is_case_insensitive_tolerates_typos_and_dedupes(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Lemma",
                            "author_label": "4.5",
                            "statement": "Lemma 4.5.",
                        },
                        {
                            "index": 1,
                            "type": "Theorem",
                            "author_label": "4.7",
                            "statement": "Theorem 4.7.",
                        },
                    ]
                }
            ),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        mentions = await resolve_mentioned_statement_context(
            session=session,
            document_id=document_id,
            text="Does teorem 4.7 use LEMMA 4.5? Lemma 4.5 appears twice.",
        )
        bare_number = await resolve_mentioned_statement_context(
            session=session,
            document_id=document_id,
            text="Does 4.5 appear here?",
        )

    assert [mention["statement_index"] for mention in mentions] == [1, 0]
    assert bare_number == ()


async def test_mentioned_statement_resolver_rejects_attached_label_suffixes(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=[
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "4.5",
                "statement": "Lemma 4.5.",
            }
        ],
    )

    rejected_texts = [
        "Lemma 4.5_extra",
        "Lemma 4.5abc",
        "Lemma 4.5(foo)",
        "Lemma 4.5 (foo)",
        "Lemma 4.5(civil)",
        "Lemma 4.5(dim)",
        "Lemma 4.5(foo)bar",
        "Lemma 4.5'sabc",
        "Lemma 4.5_foo",
        "Lemma 4.5-foo",
        "Lemma 4.5:2",
        "xLemma 4.5",
        "Does 4.5 appear here?",
    ]

    async with session_factory() as session:
        for text in rejected_texts:
            mentions = await resolve_mentioned_statement_context(
                session=session,
                document_id=document_id,
                text=text,
            )
            assert mentions == (), text


async def test_mentioned_statement_resolver_accepts_possessives_and_boundaries(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=[
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "4.5",
                "statement": "Lemma 4.5.",
            },
            {
                "index": 1,
                "type": "Proposition",
                "author_label": "3-A:2",
                "statement": "Proposition 3-A:2.",
            },
        ],
    )

    accepted_texts = [
        "Lemma 4.5.",
        "Lemma 4.5,",
        "Lemma 4.5's assertion",
        "Lemma 4.5\u2019s proof",
        "lemma 4.5'S proof",
    ]

    async with session_factory() as session:
        for text in accepted_texts:
            mentions = await resolve_mentioned_statement_context(
                session=session,
                document_id=document_id,
                text=text,
            )
            assert [mention["statement_index"] for mention in mentions] == [0], text

        punctuation_label = await resolve_mentioned_statement_context(
            session=session,
            document_id=document_id,
            text="Use Proposition 3-A:2.",
        )

    assert [mention["statement_index"] for mention in punctuation_label] == [1]


async def test_mentioned_statement_resolver_accepts_simple_subpart_references(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=[
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "4.5",
                "statement": "Lemma 4.5.",
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2.1",
                "statement": "Theorem 2.1.",
            },
        ],
    )

    lemma_texts = [
        "Lemma 4.5(i)",
        "Lemma 4.5(i)'s proof",
        "Lemma 4.5(i)\u2019s proof",
        "Lemma 4.5 (i)",
        "Lemma 4.5(a)",
        "Lemma 4.5(1)",
        "LEMMA 4.5(A)",
    ]

    async with session_factory() as session:
        for text in lemma_texts:
            mentions = await resolve_mentioned_statement_context(
                session=session,
                document_id=document_id,
                text=text,
            )
            assert [mention["statement_index"] for mention in mentions] == [0], text

        theorem_mentions = await resolve_mentioned_statement_context(
            session=session,
            document_id=document_id,
            text="Use Theorem 2.1(a).",
        )

    assert [mention["statement_index"] for mention in theorem_mentions] == [1]


async def test_mentioned_statement_resolver_prefers_exact_parenthesized_labels(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=[
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "4.5",
                "statement": "Lemma 4.5.",
            },
            {
                "index": 1,
                "type": "Lemma",
                "author_label": "4.5(i)",
                "statement": "Lemma 4.5(i).",
            },
            {
                "index": 2,
                "type": "Lemma",
                "author_label": "4.5(foo)",
                "statement": "Lemma 4.5(foo).",
            },
        ],
    )

    async with session_factory() as session:
        subpart_mentions = await resolve_mentioned_statement_context(
            session=session,
            document_id=document_id,
            text="Use Lemma 4.5(i).",
        )
        arbitrary_parenthesized_mentions = await resolve_mentioned_statement_context(
            session=session,
            document_id=document_id,
            text="Use Lemma 4.5(foo).",
        )
        possessive_subpart_mentions = await resolve_mentioned_statement_context(
            session=session,
            document_id=document_id,
            text="Use Lemma 4.5(i)'s proof.",
        )

    assert [mention["statement_index"] for mention in subpart_mentions] == [1]
    assert [
        mention["statement_index"] for mention in arbitrary_parenthesized_mentions
    ] == [2]
    assert [mention["statement_index"] for mention in possessive_subpart_mentions] == [
        1
    ]


async def test_mentioned_statement_resolver_rejects_nested_parenthesized_suffixes(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=[
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "4.5",
                "statement": "Lemma 4.5.",
            },
            {
                "index": 1,
                "type": "Lemma",
                "author_label": "4.5(i)(a)",
                "statement": "Lemma 4.5(i)(a).",
            },
        ],
    )

    rejected_texts = [
        "Use Lemma 4.5(i)(a).",
        "Use Lemma 4.5(i)(a)'s proof.",
        "Use Lemma 4.5 (i)(a).",
    ]

    async with session_factory() as session:
        for text in rejected_texts:
            mentions = await resolve_mentioned_statement_context(
                session=session,
                document_id=document_id,
                text=text,
            )
            assert mentions == (), text


async def test_statement_search_exact_lookup_normalization_typos_and_links(
    session_factory,
) -> None:
    first_document_id = uuid4()
    second_document_id = uuid4()
    other_document_id = uuid4()

    async with session_factory() as session:
        first_document = Document(
            id=first_document_id,
            title="Alpha Notes",
            original_filename="alpha.pdf",
            content_type="application/pdf",
            file_size=15,
            checksum_sha256="b" * 64,
            status=DocumentStatus.statements_ready,
        )
        second_document = Document(
            id=second_document_id,
            title="Beta Notes",
            original_filename="beta.pdf",
            content_type="application/pdf",
            file_size=15,
            checksum_sha256="c" * 64,
            status=DocumentStatus.statements_ready,
        )
        other_document = Document(
            id=other_document_id,
            title="Other Notes",
            original_filename="other.pdf",
            content_type="application/pdf",
            file_size=15,
            checksum_sha256="d" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add_all([first_document, second_document, other_document])
        await session.flush()
        session.add_all(
            [
                DocumentArtifact(
                    document_id=first_document_id,
                    ocr_markdown="Lemma 1. Compactness.\nTheorem 2. Spectral gap.",
                    ocr_blocks_json=[],
                ),
                DocumentArtifact(
                    document_id=second_document_id,
                    ocr_markdown="Theorem 2. Duplicate statement.",
                    ocr_blocks_json=[],
                ),
                DocumentArtifact(
                    document_id=other_document_id,
                    ocr_markdown="Theorem 2. Cross project spectral result.",
                    ocr_blocks_json=[],
                ),
            ]
        )
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=first_document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Lemma",
                            "author_label": "1",
                            "statement": "Lemma 1. Compactness estimate.",
                            "proof": "Proof of compactness.",
                            "markdown_start_offset": 0,
                            "markdown_end_offset": 21,
                            "pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                            "line_regions": [
                                {"page_index": 0, "block_index": 0, "line_index": 1}
                            ],
                            "references": [],
                        },
                        {
                            "index": 1,
                            "type": "Theorem",
                            "author_label": "2",
                            "system_number": "II",
                            "statement": "Theorem 2. Spectral gap follows.",
                            "proof": "Proof uses compactness from Lemma 1.",
                            "proof_markdown_start_offset": 22,
                            "proof_markdown_end_offset": 48,
                            "proof_pdf_regions": [
                                {"page_index": 1, "bbox_2d": [2, 3, 4, 5]}
                            ],
                            "proof_line_regions": [
                                {"page_index": 1, "global_line_index": 3}
                            ],
                            "equations": ["2.1"],
                            "references": [0],
                        },
                        {
                            "index": 2,
                            "type": "Corollary",
                            "author_label": "3",
                            "statement": "Corollary 3. Uses Theorem 2.",
                            "references": [1],
                        },
                        {
                            "index": 3,
                            "type": "Proposition",
                            "author_label": "4",
                            "statement": "Proposition 4. Long type typo target.",
                        },
                        {
                            "index": 4,
                            "type": "Theorem",
                            "author_label": "1",
                            "statement": "Theorem 1. Parent theorem.",
                        },
                        {
                            "index": 5,
                            "type": "Theorem",
                            "author_label": "1(i)",
                            "statement": "Theorem 1(i). Subitem theorem.",
                        },
                    ]
                }
            ),
            ocr_markdown=(
                "Lemma 1. Compactness.\n"
                "Proof uses compactness from Lemma 1. "
                "Theorem 2. Spectral gap."
            ),
        )
        await repository.replace_for_document(
            document_id=second_document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "2",
                            "statement": "Theorem 2. Duplicate project result.",
                        }
                    ]
                }
            ),
            ocr_markdown="Theorem 2. Duplicate statement.",
        )
        await repository.replace_for_document(
            document_id=other_document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "2",
                            "statement": "Theorem 2. Other project spectral result.",
                        }
                    ]
                }
            ),
            ocr_markdown="Theorem 2. Cross project spectral result.",
        )
        await session.commit()

    async with session_factory() as session:
        service = StatementIndexService(session)
        exact = await service.search_document_statement(
            document_id=first_document_id,
            query="THEOREM 2",
        )
        whitespace_result = await service.search_document_statement(
            document_id=first_document_id,
            query=" theorem   2. ",
        )
        typo_result = await service.search_document_statement(
            document_id=first_document_id,
            query="theorm 2",
        )
        lemma_typo_result = await service.search_document_statement(
            document_id=first_document_id,
            query="lema 1",
        )
        long_type_typo_result = await service.search_document_statement(
            document_id=first_document_id,
            query="proposiion 4",
        )
        parent_result = await service.search_document_statement(
            document_id=first_document_id,
            query="Theorem 1",
        )
        subitem_result = await service.search_document_statement(
            document_id=first_document_id,
            query="Theorem 1(i)",
        )
        filtered = await service.search_document_statement(
            document_id=second_document_id,
            query="Theorem 2",
        )
        missing_label = await service.search_document_statement(
            document_id=first_document_id,
            query="Theorem 9",
        )
        missing_type = await service.search_document_statement(
            document_id=first_document_id,
            query="2",
        )
        unrecognized_type = await service.search_document_statement(
            document_id=first_document_id,
            query="there 2",
        )
        first_character_mismatch = await service.search_document_statement(
            document_id=first_document_id,
            query="xheorem 2",
        )
        excessive_distance = await service.search_document_statement(
            document_id=first_document_id,
            query="thexxm 2",
        )
        other_document_result = await service.search_document_statement(
            document_id=other_document_id,
            query="Theorem 2",
        )
        exact_with_source = await service.search_document_statement_with_source(
            document_id=first_document_id,
            query="THEOREM 2",
            tool_call_id="call-statement",
        )

    assert exact is not None
    assert (exact["document_title"], exact["name"]) == ("Alpha Notes", "Theorem 2")
    assert exact["statement"] == "Theorem 2. Spectral gap follows."
    assert exact["proof"] == "Proof uses compactness from Lemma 1."
    assert exact["markdown_location"] == {
        "start_line": None,
        "end_line": None,
        "start_offset": None,
        "end_offset": None,
    }
    assert exact["proof_markdown_location"] == {
        "start_line": 2,
        "end_line": 2,
        "start_offset": 22,
        "end_offset": 48,
    }
    assert exact["equations"] == ["2.1"]
    assert exact["references"] == ["Lemma 1"]
    assert exact["used_by"] == ["Corollary 3"]
    assert "proof_pdf_regions" not in exact
    assert "citation_id" not in exact
    assert exact_with_source is not None
    exact_model, exact_artifact = exact_with_source
    assert exact_model == exact
    assert exact_artifact == {
        "toolCallId": "call-statement",
        "document_id": str(first_document_id),
        "document_title": "Alpha Notes",
        "statement_index": 1,
        "name": "Theorem 2",
        "targets": [
            {
                "kind": "proof",
                "label": "Highlight proof",
                "page_indices": [1],
                "line_regions": [
                    {
                        "page_index": 1,
                        "bbox_2d": None,
                        "global_line_index": 3,
                    }
                ],
                "pdf_regions": [{"page_index": 1, "bbox_2d": [2.0, 3.0, 4.0, 5.0]}],
            }
        ],
    }
    assert whitespace_result is not None
    assert (whitespace_result["document_title"], whitespace_result["name"]) == (
        "Alpha Notes",
        "Theorem 2",
    )
    assert typo_result is not None
    assert (typo_result["document_title"], typo_result["name"]) == (
        "Alpha Notes",
        "Theorem 2",
    )
    assert lemma_typo_result is not None
    assert (lemma_typo_result["document_title"], lemma_typo_result["name"]) == (
        "Alpha Notes",
        "Lemma 1",
    )
    assert long_type_typo_result is not None
    assert (long_type_typo_result["document_title"], long_type_typo_result["name"]) == (
        "Alpha Notes",
        "Proposition 4",
    )
    assert parent_result is not None
    assert (parent_result["document_title"], parent_result["name"]) == (
        "Alpha Notes",
        "Theorem 1",
    )
    assert subitem_result is not None
    assert (subitem_result["document_title"], subitem_result["name"]) == (
        "Alpha Notes",
        "Theorem 1(i)",
    )
    assert filtered is not None
    assert (filtered["document_title"], filtered["name"]) == (
        "Beta Notes",
        "Theorem 2",
    )
    assert missing_label is None
    assert missing_type is None
    assert unrecognized_type is None
    assert first_character_mismatch is None
    assert excessive_distance is None
    assert other_document_result is not None
    assert (other_document_result["document_title"], other_document_result["name"]) == (
        "Other Notes",
        "Theorem 2",
    )


async def test_statement_search_returns_blank_and_malformed_queries_as_none(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        service = StatementIndexService(session)
        assert (
            await service.search_document_statement(
                document_id=document_id,
                query="   ",
            )
            is None
        )
        assert (
            await service.search_document_statement(
                document_id=document_id,
                query="Lemma",
            )
            is None
        )


async def test_statement_search_rejects_dangling_relationship_pointers(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )
        assert row is not None
        row.references = [999]
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(
            StatementIndexContractError, match="target_statement_index=999"
        ):
            await StatementIndexService(session).search_document_statement_detail(
                document_id=document_id,
                query="Lemma 1",
            )


async def test_statement_index_rows_strip_nul_chars(session_factory) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1\x00",
                "statement": "A\x00 statement.",
                "proof_pdf_regions": [
                    {
                        "page_index": 0,
                        "bbox_2d": [1, 2, 3, 4],
                        "text_excerpt": "Bad\x00 proof region",
                    }
                ],
                "references": [],
            }
        ]
    }

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        row = await session.scalar(select(DocumentStatement))
        assert row is not None
        assert row.author_label == "1"
        assert row.statement_text == "A statement."
        assert row.proof_pdf_regions_json == [
            {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
        ]
        assert row.references == []


async def test_statement_index_hash_uses_sanitized_payload(session_factory) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "A\x00 statement.",
                "references": [],
                "source_offsets": {"start": 0, "end": "bad\x00"},
                "debug_note": "Bad\x00 debug",
            }
        ],
        "summary": {"note": "bad\x00char"},
    }
    app_resolved_statements = _app_resolved(payload)
    expected_hash = _canonical_json_sha256(app_resolved_statements.as_dict())

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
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
        original_hash = row.source_resolved_statements_sha256
        assert original_hash == expected_hash
        assert row.statement_text == "A statement."
        assert row.references == []
        assert row.used_by == []

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(app_resolved_statements.as_dict()),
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
        assert row.source_resolved_statements_sha256 == original_hash
        assert row.source_resolved_statements_sha256 == expected_hash


async def test_statement_index_rows_are_deleted_with_document(session_factory) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        document = await session.get(Document, document_id)
        assert document is not None
        await session.delete(document)
        await session.commit()

    async with session_factory() as session:
        statement_count = await session.scalar(select(func.count(DocumentStatement.id)))
        label_count = await session.scalar(
            select(func.count()).select_from(DocumentStatementLabel)
        )
        assert statement_count == 0
        assert label_count == 0
