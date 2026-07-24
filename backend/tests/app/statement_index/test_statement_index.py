from __future__ import annotations

import hashlib
import json
import math
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest
from sqlalchemy import func, select

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag.retrieval_results import RetrievalResult
from app.documents.regions import (
    AppLineRegion,
    AppPdfRegion,
    RegionGeometryContractError,
)
from app.statement_index.context import (
    statement_context,
    statement_metadata_for_retrieval_results,
)
from app.statement_index.contracts import (
    StatementIndexContractError,
    StatementIndexStorageInvariantError,
)
from app.statement_index.mentions import resolve_mentioned_statement_context
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from app.statement_index.names import (
    STATEMENT_DISPLAY_NAME_MAX_CHARS,
    STATEMENT_LABEL_MAX_CHARS,
    STATEMENT_TYPE_MAX_CHARS,
    statement_display_name_from_parts,
)
from app.statement_index import repository as statement_index_repository
from app.statement_index import sanitization as statement_sanitization
from app.statement_index.repository import (
    StatementIndexRepository,
    serialize_statement_index_record,
)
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
            "statement": "Theorem 1.",
        },
        {
            "index": 0,
            "type": "Theorem",
            "author_label": " " * STATEMENT_LABEL_MAX_CHARS + "1",
            "statement": "Theorem 1.",
        },
    ],
)
def test_statement_display_identity_rejects_values_only_beyond_supported_prefix(
    statement: dict[str, object],
) -> None:
    with pytest.raises(StatementIndexContractError, match="display metadata"):
        _app_resolved({"statements": [statement]})


def test_statement_display_name_normalizes_prechange_rows_idempotently() -> None:
    raw_type = "  " + "T" * STATEMENT_TYPE_MAX_CHARS
    raw_author = "  " + "1" * STATEMENT_LABEL_MAX_CHARS
    expected_type = raw_type[:STATEMENT_TYPE_MAX_CHARS].strip()
    expected_author = raw_author[:STATEMENT_LABEL_MAX_CHARS].strip()

    name = statement_display_name_from_parts(raw_type, raw_author, "fallback")

    assert name == f"{expected_type} {expected_author}"
    assert name is not None
    assert len(name) <= STATEMENT_DISPLAY_NAME_MAX_CHARS
    assert (
        statement_display_name_from_parts(expected_type, expected_author, None) == name
    )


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


async def test_statement_index_persists_canonical_display_components_under_sqlite(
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
            }
        ],
    )

    async with session_factory() as session:
        row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )

    assert row is not None
    assert row.statement_type == raw_type[:STATEMENT_TYPE_MAX_CHARS].strip()
    assert row.author_label == raw_author[:STATEMENT_LABEL_MAX_CHARS].strip()
    assert row.system_number == raw_system[:STATEMENT_LABEL_MAX_CHARS].strip()
    assert len(row.statement_type) <= STATEMENT_TYPE_MAX_CHARS
    assert len(row.author_label) <= STATEMENT_LABEL_MAX_CHARS
    assert len(row.system_number) <= STATEMENT_LABEL_MAX_CHARS


async def _seed_mention_boundary_index(session_factory):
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
            {
                "index": 2,
                "type": "Theorem",
                "author_label": "2.1",
                "statement": "Theorem 2.1.",
            },
            {
                "index": 3,
                "type": "Lemma",
                "author_label": "4.5(i)(a)",
                "statement": "Lemma 4.5(i)(a).",
            },
        ],
    )
    return document_id


async def _mention_statement_indices(
    session,
    *,
    document_id,
    text: str,
    limit: int = 5,
) -> list[int]:
    mentions = await resolve_mentioned_statement_context(
        session=session,
        document_id=document_id,
        text=text,
        limit=limit,
    )
    return [mention.statement_index for mention in mentions]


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


async def test_statement_regions_are_admitted_and_persisted_once(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    calls = {
        "admit_pdf": 0,
        "admit_line": 0,
        "persist_pdf": 0,
        "persist_line": 0,
    }
    original_admit_pdf = statement_sanitization.normalize_pdf_regions_for_app
    original_admit_line = statement_sanitization.normalize_line_regions_for_app
    original_persist_pdf = statement_index_repository.pdf_regions_to_payload
    original_persist_line = statement_index_repository.line_regions_to_payload

    def count_admit_pdf(value, *, field_name="pdf_regions"):
        calls["admit_pdf"] += 1
        return original_admit_pdf(value, field_name=field_name)

    def count_admit_line(value, *, field_name="line_regions"):
        calls["admit_line"] += 1
        return original_admit_line(value, field_name=field_name)

    def count_persist_pdf(regions):
        calls["persist_pdf"] += 1
        return original_persist_pdf(regions)

    def count_persist_line(regions):
        calls["persist_line"] += 1
        return original_persist_line(regions)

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
    monkeypatch.setattr(
        statement_index_repository,
        "pdf_regions_to_payload",
        count_persist_pdf,
    )
    monkeypatch.setattr(
        statement_index_repository,
        "line_regions_to_payload",
        count_persist_line,
    )

    resolved = _app_resolved(
        {
            "statements": [
                {
                    "index": 0,
                    "type": "Lemma",
                    "author_label": "1",
                    "statement": "Lemma 1.",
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
        "persist_pdf": 0,
        "persist_line": 0,
    }

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=resolved,
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    assert calls == {
        "admit_pdf": 2,
        "admit_line": 2,
        "persist_pdf": 2,
        "persist_line": 2,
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
                "page_start_index": 99,
                "page_end_index": 100,
                "page_indices": [99, 100],
                "pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                "line_regions": [{"page_index": 0, "block_index": 0, "line_index": 1}],
                "proof_page_start_index": 77,
                "proof_page_end_index": 78,
                "proof_page_indices": [77, 78],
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
                "page_start_index": "bad",
                "page_end_index": -2,
                "page_indices": [99, True, "bad"],
                "proof_page_start_index": 4,
                "proof_page_end_index": 3,
                "proof_page_indices": {"bad": 1},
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
                "page_start_index": 101,
                "page_end_index": 102,
                "page_indices": [101, 102],
                "proof_page_start_index": 103,
                "proof_page_end_index": 104,
                "proof_page_indices": [103, 104],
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


def test_app_resolved_statements_strips_supplied_used_by() -> None:
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "references": [],
                "used_by": [1, {"statement_index": 1}, True],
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


async def test_statement_metadata_for_retrieval_results_is_targeted_and_ordered(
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
                    statement_type="  Theorem  ",
                    author_label="  4.1  ",
                    statement_text="Historical duplicate display name.",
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
                *[
                    DocumentStatement(
                        document_id=document_id,
                        statement_index=100 + index,
                        statement_type="Lemma",
                        author_label=f"unrelated-{index}",
                        statement_text=f"Unrelated statement {index}.",
                        # A broad full-record hydration would fail on this impossible
                        # region shape; the retrieval projection never selects it.
                        pdf_regions_json=cast(Any, {"not": "a canonical list"}),
                    )
                    for index in range(25)
                ],
            ]
        )
        await session.commit()

    class RecordingStatementIndexService:
        def __init__(self, service: StatementIndexService) -> None:
            self.service = service
            self.graph_requests: list[list[int]] = []
            self.name_requests: list[list[int]] = []

        async def get_retrieval_graph_by_indices(self, **kwargs):
            self.graph_requests.append(list(kwargs["statement_indices"]))
            return await self.service.get_retrieval_graph_by_indices(**kwargs)

        async def get_display_names_by_indices(self, **kwargs):
            self.name_requests.append(list(kwargs["statement_indices"]))
            return await self.service.get_display_names_by_indices(**kwargs)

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
        contexts = await statement_metadata_for_retrieval_results(
            service=service,
            results=retrieval_results,
        )

    assert service.graph_requests == [[2, 1]]
    assert service.name_requests == [[0, 3]]
    assert [item["name"] for item in contexts[(document_id, "chunk-a")]] == [
        "Lemma 4.5",
        "Theorem 4.1",
    ]
    assert [item["name"] for item in contexts[(document_id, "chunk-b")]] == [
        "Theorem 4.1",
        "Lemma 4.5",
    ]
    lemma_context = contexts[(document_id, "chunk-a")][0]
    assert lemma_context == {
        "name": "Lemma 4.5",
        "references": ["Theorem 4.1"],
        "used_by": ["Corollary 4.6"],
    }


async def test_statement_metadata_for_retrieval_results_rejects_unresolved_indices(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        service = StatementIndexService(session)
        with pytest.raises(StatementIndexContractError) as exc_info:
            await statement_metadata_for_retrieval_results(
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
            )

    message = str(exc_info.value)
    assert str(document_id) in message
    assert "chunk-missing" in message
    assert "statement_index=999" in message


async def test_statement_metadata_rejects_missing_relationship_target(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        session.add(
            DocumentStatement(
                document_id=document_id,
                statement_index=4,
                statement_type="Theorem",
                author_label="4.5",
                statement_text="Theorem 4.5.",
                references=[999],
            )
        )
        await session.commit()

    result = RetrievalResult(
        document_id=document_id,
        chunk_id="chunk-dangling",
        score=0.9,
        text="Theorem 4.5.",
        markdown_start_offset=None,
        markdown_end_offset=None,
        markdown_start_line=None,
        markdown_end_line=None,
        page_indices=[],
        pdf_regions=[],
        line_regions=[],
        statement_indices=[4],
        math_spans=[],
    )

    async with session_factory() as session:
        with pytest.raises(StatementIndexContractError) as exc_info:
            await statement_metadata_for_retrieval_results(
                service=StatementIndexService(session),
                results=[result],
            )

    message = str(exc_info.value)
    assert str(document_id) in message
    assert "statement_index=4" in message
    assert "target_statement_index=999" in message


async def test_statement_metadata_for_retrieval_results_skips_empty_indices_reads(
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

    class RejectingStatementIndexService:
        async def get_retrieval_graph_by_indices(self, **kwargs):
            del kwargs
            raise AssertionError("empty chunks must not read statement graph rows")

        async def get_display_names_by_indices(self, **kwargs):
            del kwargs
            raise AssertionError("empty chunks must not read statement name rows")

    contexts = await statement_metadata_for_retrieval_results(
        service=RejectingStatementIndexService(),
        results=[result],
    )

    assert contexts[(document_id, "chunk-empty")] == []


async def test_statement_index_replace_persists_locations_and_relationships(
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
        await session.commit()

    async with session_factory() as session:
        service = StatementIndexService(session)
        lemma = await service.get_statement(
            document_id=document_id,
            statement_index=0,
        )
        listed_statements = await service.list_by_document(document_id=document_id)
        stored_lemma = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )

    payload_statement = listed_statements[0]
    assert [item.statement_index for item in listed_statements] == [0, 1]
    assert listed_statements[1].proof_text is None
    assert listed_statements[1].proof_markdown_start_offset is None
    assert listed_statements[1].references == [0]

    assert payload_statement.markdown_start_offset == 0
    assert payload_statement.markdown_start_line == 1
    assert payload_statement.page_indices == [0]
    assert [region.to_payload() for region in payload_statement.pdf_regions] == [
        {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
    ]
    assert payload_statement.proof_markdown_start_offset == 12
    assert payload_statement.proof_page_indices == [0]
    assert payload_statement.proof_pdf_regions == [
        AppPdfRegion(page_index=0, bbox_2d=(1.0, 5.0, 3.0, 6.0))
    ]
    assert payload_statement.proof_line_regions == [
        AppLineRegion(page_index=0, bbox_2d=None, block_index=0, line_index=2)
    ]
    assert payload_statement.equations == ["1.1"]
    assert payload_statement.references == []
    assert payload_statement.used_by == [1]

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
    assert lemma.proof_page_start_index == 0
    assert lemma.proof_page_end_index == 0
    assert lemma.proof_pdf_regions == [
        AppPdfRegion(page_index=0, bbox_2d=(1.0, 5.0, 3.0, 6.0))
    ]
    assert lemma.proof_line_regions == [
        AppLineRegion(page_index=0, bbox_2d=None, block_index=0, line_index=2)
    ]
    assert lemma.equations == ["1.1"]
    assert lemma.references == []
    assert lemma.used_by == [1]

    assert stored_lemma is not None
    assert stored_lemma.page_indices_json == [0]
    assert stored_lemma.pdf_regions_json == [
        {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
    ]
    assert stored_lemma.line_regions_json == [
        {
            "page_index": 0,
            "bbox_2d": None,
            "block_index": 0,
            "line_index": 1,
        }
    ]
    assert stored_lemma.proof_page_indices_json == [0]
    assert stored_lemma.proof_pdf_regions_json == [
        {"page_index": 0, "bbox_2d": [1.0, 5.0, 3.0, 6.0]}
    ]
    assert stored_lemma.proof_line_regions_json == [
        {
            "page_index": 0,
            "bbox_2d": None,
            "block_index": 0,
            "line_index": 2,
        }
    ]
    assert stored_lemma.equations == ["1.1"]
    assert stored_lemma.references == []
    assert stored_lemma.used_by == [1]
    assert payload_statement.page_indices is not stored_lemma.page_indices_json
    assert payload_statement.pdf_regions is not stored_lemma.pdf_regions_json
    assert payload_statement.line_regions is not stored_lemma.line_regions_json
    assert (
        payload_statement.proof_page_indices is not stored_lemma.proof_page_indices_json
    )
    assert (
        payload_statement.proof_pdf_regions is not stored_lemma.proof_pdf_regions_json
    )
    assert (
        payload_statement.proof_line_regions is not stored_lemma.proof_line_regions_json
    )
    assert payload_statement.equations is not stored_lemma.equations
    assert payload_statement.references is not stored_lemma.references
    assert payload_statement.used_by is not stored_lemma.used_by


async def test_statement_index_lists_catalog_names_and_labels(session_factory) -> None:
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
        by_label = await service.find_by_label(
            document_id=document_id,
            statement_type="lemma",
            label="1",
        )
        listed = await service.list_by_document(document_id=document_id)
        catalog = await service.list_catalog_by_document(document_id=document_id)

    assert [item.statement_index for item in by_label] == [0]
    assert [item.statement_index for item in listed] == [0, 1]
    assert [item.statement_index for item in catalog] == [0, 1]
    assert catalog[0].name == "Lemma 1"
    assert catalog[0].aliases == ["Lemma 1", "1"]


async def test_statement_index_catalog_records_omit_heavy_detail_fields(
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
        catalog = await StatementIndexService(session).list_catalog_by_document(
            document_id=document_id
        )

    assert not hasattr(catalog[0], "references")
    assert not hasattr(catalog[0], "used_by")
    assert not hasattr(catalog[0], "pdf_regions")
    assert not hasattr(catalog[0], "line_regions")
    assert not hasattr(catalog[0], "page_indices")
    assert not hasattr(catalog[0], "snippet")


async def test_statement_index_find_overlapping_offsets_uses_half_open_boundaries(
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
                "author_label": "1",
                "statement": "Lemma 1.",
                "markdown_start_offset": 0,
                "markdown_end_offset": 10,
                "proof_markdown_start_offset": 20,
                "proof_markdown_end_offset": 30,
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "statement": "Theorem 2.",
                "markdown_start_offset": 10,
                "markdown_end_offset": 20,
            },
        ],
    )

    async with session_factory() as session:
        service = StatementIndexService(session)
        statement_overlap = await service.find_overlapping_offsets(
            document_id=document_id,
            start=10,
            end=15,
        )
        proof_overlap = await service.find_overlapping_offsets(
            document_id=document_id,
            start=20,
            end=25,
        )
        proof_adjacent = await service.find_overlapping_offsets(
            document_id=document_id,
            start=30,
            end=31,
        )
        with pytest.raises(ValueError):
            await service.find_overlapping_offsets(
                document_id=document_id,
                start=30,
                end=29,
            )

    assert [item.statement_index for item in statement_overlap] == [1]
    assert [item.statement_index for item in proof_overlap] == [0]
    assert proof_adjacent == []


@pytest.mark.parametrize(
    ("field_name", "malformed_value"),
    [
        ("pdf_regions_json", [{"page_index": 0}]),
        ("page_indices_json", {"unexpected": 1}),
    ],
)
async def test_statement_index_hydration_failure_reports_canonical_row_identity(
    session_factory,
    field_name: str,
    malformed_value: object,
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
        setattr(row, field_name, malformed_value)
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(StatementIndexStorageInvariantError) as exc_info:
            await StatementIndexService(session).get_statement(
                document_id=document_id,
                statement_index=0,
            )

    message = str(exc_info.value)
    assert "durable invariant" in message
    assert str(document_id) in message
    assert "statement_index=0" in message


def test_statement_index_hydration_does_not_revalidate_or_repair_members() -> None:
    page_indices = cast(list[int], [3, 1, 3, True, "page"])
    proof_page_indices = cast(list[int], [5, 2, 5, False, "proof-page"])
    equations = cast(list[str], ["2.1", "1.1", "2.1", 7])
    references = cast(list[int], [4, 2, 4, False, "reference"])
    used_by = cast(list[int], [8, 1, 8, True, "used-by"])
    statement = DocumentStatement(
        document_id=uuid4(),
        statement_index=7,
        statement_text="Trusted stored statement.",
        page_indices_json=page_indices,
        pdf_regions_json=[],
        line_regions_json=[],
        proof_page_indices_json=proof_page_indices,
        proof_pdf_regions_json=[],
        proof_line_regions_json=[],
        equations=equations,
        references=references,
        used_by=used_by,
    )

    record = serialize_statement_index_record(statement)

    assert record.page_indices == page_indices
    assert record.proof_page_indices == proof_page_indices
    assert record.equations == equations
    assert record.references == references
    assert record.used_by == used_by
    assert record.page_indices is not page_indices
    assert record.proof_page_indices is not proof_page_indices
    assert record.equations is not equations
    assert record.references is not references
    assert record.used_by is not used_by


def test_statement_index_read_hydration_has_no_pointer_repair_helpers() -> None:
    assert "ordered_unique_ints" not in statement_index_repository.__dict__
    assert "_stored_pointer_indices" not in statement_index_repository.__dict__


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
                "references": [1, 1, {"resolved_index": 1}],
                "used_by": [999],
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "statement": "Theorem 2.",
                "references": [
                    0,
                    0,
                    {"resolved_index": 0},
                ],
                "used_by": [{"statement_index": 0}],
            },
            {
                "index": 2,
                "type": "Corollary",
                "author_label": "3",
                "statement": "Corollary 3.",
                "references": [],
                "used_by": [3],
            },
            {
                "index": 3,
                "type": "Proposition",
                "author_label": "4",
                "statement": "Proposition 4.",
                "references": [
                    {"resolved_index": 2},
                    0,
                    2,
                    {"resolved_index": 1},
                    {"resolved_index": 0},
                ],
                "used_by": [0],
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
        await session.commit()

    async with session_factory() as session:
        rows = (
            await session.scalars(
                select(DocumentStatement)
                .where(DocumentStatement.document_id == document_id)
                .order_by(DocumentStatement.statement_index.asc())
            )
        ).all()
        service = StatementIndexService(session)
        first_export = await service.list_by_document(document_id=document_id)

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        rows_after_replace = (
            await session.scalars(
                select(DocumentStatement)
                .where(DocumentStatement.document_id == document_id)
                .order_by(DocumentStatement.statement_index.asc())
            )
        ).all()
        service = StatementIndexService(session)
        second_export = await service.list_by_document(document_id=document_id)

    rows_by_index = {row.statement_index: row for row in rows}
    rows_after_replace_by_index = {
        row.statement_index: row for row in rows_after_replace
    }
    assert set(rows_by_index) == {0, 1, 2, 3}
    assert set(rows_after_replace_by_index) == {0, 1, 2, 3}
    assert rows_by_index[0].references == [1]
    assert rows_by_index[0].used_by == [1, 3]
    assert rows_by_index[1].references == [0]
    assert rows_by_index[1].used_by == [0, 3]
    assert rows_by_index[2].references == []
    assert rows_by_index[2].used_by == [3]
    assert rows_by_index[3].references == [2, 0, 1]
    assert rows_by_index[3].used_by == []
    assert rows_after_replace_by_index[3].references == [2, 0, 1]
    assert first_export[0].references == [1]
    assert first_export[0].used_by == [1, 3]
    assert first_export[1].references == [0]
    assert first_export[1].used_by == [0, 3]
    assert first_export[2].references == []
    assert first_export[2].used_by == [3]
    assert first_export[3].references == [2, 0, 1]
    assert first_export[3].used_by == []
    assert second_export[0].references == [1]
    assert second_export[0].used_by == [1, 3]
    assert second_export[1].references == [0]
    assert second_export[1].used_by == [0, 3]
    assert second_export[2].references == []
    assert second_export[2].used_by == [3]
    assert second_export[3].references == [2, 0, 1]
    assert second_export[3].used_by == []
    assert all(
        isinstance(pointer_index, int) and not isinstance(pointer_index, bool)
        for statement in [*first_export, *second_export]
        for pointer_index in [*statement.references, *statement.used_by]
    )


def test_statement_index_projects_reference_pointer_losses() -> None:
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "references": [
                    2,
                    2,
                    {"resolved_index": 3},
                    {"raw": "Theorem 9", "resolved_index": None},
                    {"raw": "Lemma 2"},
                    True,
                    {"resolved_index": True},
                    {"resolved_index": "4"},
                    {"resolved_index": ["bad"]},
                    {"resolved_index": {"bad": 1}},
                    {"resolved_index": SimpleNamespace(value=5)},
                    "3",
                    ["nested"],
                    None,
                    4.5,
                    {"resolved_index": 2},
                    1,
                ],
            }
        ]
    }

    resolved = _app_resolved(payload)

    assert resolved.as_dict()["statements"][0]["references"] == [2, 3, 1]
    assert resolved.statement_rows()[0].references == (2, 3, 1)


def test_statement_index_rejects_non_list_references_payload() -> None:
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "references": {"resolved_index": 1},
            }
        ]
    }

    with pytest.raises(StatementIndexContractError, match="references must be a list"):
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

    assert [mention.to_metadata() for mention in mentions] == [
        {
            "statement_index": 2,
            "name": "Lemma 4.5",
            "reference_names": ["Theorem 4.1", "Proposition 4.3"],
            "used_by_names": ["Theorem 4.7"],
            "markdown_start_line": 120,
            "markdown_end_line": 128,
            "proof_markdown_start_line": 129,
            "proof_markdown_end_line": 160,
        }
    ]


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


async def test_mentioned_statement_resolver_preserves_order_dedupes_and_applies_limit(
    session_factory,
) -> None:
    document_id = await _seed_mention_boundary_index(session_factory)

    async with session_factory() as session:
        mentions = await _mention_statement_indices(
            session,
            document_id=document_id,
            text="Does teorem 2.1 use LEMMA 4.5? Lemma 4.5 appears twice.",
        )
        bare_number = await _mention_statement_indices(
            session,
            document_id=document_id,
            text="Does 4.5 appear here?",
        )
        limited = await _mention_statement_indices(
            session,
            document_id=document_id,
            text=(
                "Proposition 3-A:2, Theorem 2.1, and Lemma 4.5. "
                "Proposition 3-A:2 appears twice."
            ),
            limit=2,
        )

    assert mentions == [2, 0]
    assert bare_number == []
    assert limited == [1, 2]


async def test_mentioned_statement_resolver_rejects_boundary_false_positives(
    session_factory,
) -> None:
    document_id = await _seed_mention_boundary_index(session_factory)

    rejected_texts = [
        "Lemma 4.5abc",
        "xLemma 4.5",
        "Lemma 4.5_extra",
        "Lemma 4.5(foo)",
        "Lemma 4.5'sabc",
        "Use Lemma 4.5(i)(a).",
        "Does 4.5 appear here?",
    ]

    async with session_factory() as session:
        for text in rejected_texts:
            mentions = await _mention_statement_indices(
                session,
                document_id=document_id,
                text=text,
            )
            assert mentions == [], text


async def test_mentioned_statement_resolver_accepts_boundaries_possessives_and_subparts(
    session_factory,
) -> None:
    document_id = await _seed_mention_boundary_index(session_factory)
    cases = [
        ("Lemma 4.5.", [0]),
        ("Lemma 4.5's assertion", [0]),
        ("Lemma 4.5\u2019s proof", [0]),
        ("Lemma 4.5(i)", [0]),
        ("Use Theorem 2.1(a).", [2]),
        ("Use Proposition 3-A:2.", [1]),
    ]

    async with session_factory() as session:
        for text, expected_indices in cases:
            mentions = await _mention_statement_indices(
                session,
                document_id=document_id,
                text=text,
            )
            assert mentions == expected_indices, text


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

    assert [mention.statement_index for mention in subpart_mentions] == [1]
    assert [
        mention.statement_index for mention in arbitrary_parenthesized_mentions
    ] == [2]
    assert [mention.statement_index for mention in possessive_subpart_mentions] == [1]


async def _seed_statement_search_index(session_factory):
    first_document_id = uuid4()
    second_document_id = uuid4()
    other_document_id = uuid4()

    async with session_factory() as session:
        first_document = Document(
            id=first_document_id,
            title="Alpha Notes",
            original_filename="alpha.pdf",
            file_size=15,
            checksum_sha256="b" * 64,
            status=DocumentStatus.statements_ready,
        )
        second_document = Document(
            id=second_document_id,
            title="Beta Notes",
            original_filename="beta.pdf",
            file_size=15,
            checksum_sha256="c" * 64,
            status=DocumentStatus.statements_ready,
        )
        other_document = Document(
            id=other_document_id,
            title="Other Notes",
            original_filename="other.pdf",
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

    return first_document_id, second_document_id, other_document_id


async def test_statement_search_exact_lookup_returns_statement_relationships_and_locations(
    session_factory,
    monkeypatch,
) -> None:
    first_document_id, _, _ = await _seed_statement_search_index(session_factory)
    label_lookups: list[tuple[object, object, object]] = []
    relationship_lookups: list[list[int]] = []
    original_find_by_label = StatementIndexRepository.find_by_label
    original_list_by_indices = StatementIndexRepository.list_by_indices

    async def record_find_by_label(self, **kwargs):
        label_lookups.append(
            (kwargs["document_id"], kwargs["statement_type"], kwargs["label"])
        )
        return await original_find_by_label(self, **kwargs)

    async def record_list_by_indices(self, **kwargs):
        relationship_lookups.append(list(kwargs["statement_indices"]))
        return await original_list_by_indices(self, **kwargs)

    async def reject_full_document_scan(self, **kwargs):
        del self, kwargs
        raise AssertionError("exact statement search must not scan full document rows")

    monkeypatch.setattr(
        StatementIndexRepository,
        "find_by_label",
        record_find_by_label,
    )
    monkeypatch.setattr(
        StatementIndexRepository,
        "list_by_indices",
        record_list_by_indices,
    )
    monkeypatch.setattr(
        StatementIndexRepository,
        "list_document_statement_records",
        reject_full_document_scan,
    )

    async with session_factory() as session:
        exact = await StatementIndexService(session).search_document_statement(
            document_id=first_document_id,
            query="THEOREM 2",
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
    assert label_lookups
    assert all(lookup[:2] == (first_document_id, "theorem") for lookup in label_lookups)
    assert relationship_lookups == [[0, 2]]


async def test_statement_search_normalizes_case_whitespace_and_limited_type_typos(
    session_factory,
) -> None:
    first_document_id, _, _ = await _seed_statement_search_index(session_factory)
    cases = [
        (" theorem   2. ", "Theorem 2"),
        ("theorm 2", "Theorem 2"),
        ("lema 1", "Lemma 1"),
        ("proposiion 4", "Proposition 4"),
    ]

    async with session_factory() as session:
        service = StatementIndexService(session)
        for query, expected_name in cases:
            result = await service.search_document_statement(
                document_id=first_document_id,
                query=query,
            )
            assert result is not None, query
            assert (result["document_title"], result["name"]) == (
                "Alpha Notes",
                expected_name,
            )


async def test_statement_search_scopes_results_to_document(session_factory) -> None:
    (
        first_document_id,
        second_document_id,
        other_document_id,
    ) = await _seed_statement_search_index(session_factory)

    async with session_factory() as session:
        service = StatementIndexService(session)
        first_result = await service.search_document_statement(
            document_id=first_document_id,
            query="Theorem 2",
        )
        second_result = await service.search_document_statement(
            document_id=second_document_id,
            query="Theorem 2",
        )
        other_result = await service.search_document_statement(
            document_id=other_document_id,
            query="Theorem 2",
        )

    assert first_result is not None
    assert (first_result["document_title"], first_result["name"]) == (
        "Alpha Notes",
        "Theorem 2",
    )
    assert second_result is not None
    assert (second_result["document_title"], second_result["name"]) == (
        "Beta Notes",
        "Theorem 2",
    )
    assert other_result is not None
    assert (other_result["document_title"], other_result["name"]) == (
        "Other Notes",
        "Theorem 2",
    )


async def test_statement_search_distinguishes_parenthesized_labels(
    session_factory,
) -> None:
    first_document_id, _, _ = await _seed_statement_search_index(session_factory)

    async with session_factory() as session:
        service = StatementIndexService(session)
        parent_result = await service.search_document_statement(
            document_id=first_document_id,
            query="Theorem 1",
        )
        subitem_result = await service.search_document_statement(
            document_id=first_document_id,
            query="Theorem 1(i)",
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


async def test_statement_search_returns_none_for_invalid_or_missing_queries(
    session_factory,
) -> None:
    first_document_id, _, _ = await _seed_statement_search_index(session_factory)
    queries = [
        "   ",
        "Lemma",
        "Theorem 9",
        "2",
        "there 2",
        "xheorem 2",
        "thexxm 2",
    ]

    async with session_factory() as session:
        service = StatementIndexService(session)
        for query in queries:
            assert (
                await service.search_document_statement(
                    document_id=first_document_id,
                    query=query,
                )
                is None
            ), query


async def test_statement_search_with_source_returns_highlight_artifact(
    session_factory,
) -> None:
    first_document_id, _, _ = await _seed_statement_search_index(session_factory)

    async with session_factory() as session:
        service = StatementIndexService(session)
        exact = await service.search_document_statement(
            document_id=first_document_id,
            query="THEOREM 2",
        )
        exact_with_source = await service.search_document_statement_with_source(
            document_id=first_document_id,
            query="THEOREM 2",
            tool_call_id="call-statement",
        )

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


async def test_statement_index_hash_uses_sanitized_payload(
    session_factory,
    monkeypatch,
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
    exported_projection = app_resolved_statements.as_dict()
    expected_hash = _canonical_json_sha256(exported_projection)
    assert app_resolved_statements.canonical_sha256 == expected_hash

    def reject_mutable_export(self):
        del self
        raise AssertionError("row persistence must not export the canonical projection")

    monkeypatch.setattr(AppResolvedStatements, "as_dict", reject_mutable_export)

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
        assert row.author_label == "1"
        assert row.statement_text == "A statement."
        assert row.proof_pdf_regions_json == [
            {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
        ]
        assert row.references == []
        assert row.used_by == []

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(exported_projection),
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
