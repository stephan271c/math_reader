from __future__ import annotations

from uuid import uuid4

import pytest

from app.db import models as _db_models  # noqa: F401 - registers ORM relationships
from app.rag.retrieval_results import (
    CanonicalRagChunkHydrationError,
    retrieval_result_from_persisted_chunk,
)
from tests.app.rag.chunk_helpers import persisted_chunk


def test_retrieval_result_mechanically_hydrates_canonical_fields_exactly() -> None:
    document_id = uuid4()
    chunk = persisted_chunk(
        document_id,
        "chunk-cited",
        [1.0, 0.0],
        markdown_start_offset=10,
        markdown_end_offset=40,
        statement_part_memberships_json=[
            {"statement_index": 3, "parts": ["proof"]},
            {"statement_index": 7, "parts": ["statement", "proof"]},
        ],
    )

    result = retrieval_result_from_persisted_chunk(chunk, score=1.0)

    assert result.markdown_start_offset == 10
    assert result.markdown_end_offset == 40
    assert result.markdown_start_line is None
    assert result.markdown_end_line is None
    assert result.page_indices == []
    assert result.pdf_regions == []
    assert result.line_regions == []
    assert result.statement_indices == [3, 7]
    assert [
        membership.model_dump(mode="json") for membership in result.statement_parts
    ] == [
        {"statement_index": 3, "parts": ["proof"]},
        {"statement_index": 7, "parts": ["statement", "proof"]},
    ]
    assert result.math_spans == []


def test_retrieval_result_uses_established_null_collection_semantics() -> None:
    chunk = persisted_chunk(
        uuid4(),
        "chunk-null-collections",
        [1.0, 0.0],
        statement_part_memberships_json=[],
    )

    result = retrieval_result_from_persisted_chunk(chunk, score=1.0)

    assert result.page_indices == []
    assert result.pdf_regions == []
    assert result.line_regions == []
    assert result.statement_indices == []
    assert result.statement_parts == []
    assert result.math_spans == []


def test_retrieval_result_has_no_chunk_owned_geometry_input() -> None:
    chunk = persisted_chunk(
        uuid4(),
        "chunk-with-current-geometry",
        [1.0, 0.0],
    )

    result = retrieval_result_from_persisted_chunk(chunk, score=1.0)

    assert result.page_indices == []
    assert result.pdf_regions == []
    assert result.line_regions == []


def test_retrieval_result_fails_loudly_for_noncanonical_statement_parts() -> None:
    chunk = persisted_chunk(
        uuid4(),
        "chunk-bad-membership",
        [1.0, 0.0],
        statement_part_memberships_json=[
            {"statement_index": 4, "parts": ["proof", "statement"]}
        ],
    )

    with pytest.raises(CanonicalRagChunkHydrationError):
        retrieval_result_from_persisted_chunk(chunk, score=1.0)
