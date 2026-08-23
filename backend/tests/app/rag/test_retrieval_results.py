from __future__ import annotations

from uuid import uuid4

import pytest

from app.db import models as _db_models  # noqa: F401 - registers ORM relationships
from app.documents.regions import AppLineRegion, AppPdfRegion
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
        markdown_start_line=3,
        markdown_end_line=5,
        page_indices_json=[2, 1, 2],
        pdf_regions_json=[
            {"page_index": 1, "bbox_2d": [1, 2, 3, 4]},
            {"page_index": 1, "bbox_2d": [1, 2, 3, 4]},
        ],
        line_regions_json=[
            {
                "page_index": 1,
                "bbox_2d": [5, 6, 7, 8],
                "global_line_index": 9,
            },
            {
                "page_index": 1,
                "bbox_2d": None,
                "block_index": 2,
                "line_index": 3,
            },
        ],
        statement_indices_json=[7, 3, 7],
        statement_part_memberships_json=[
            {"statement_index": 3, "parts": ["proof"]},
            {"statement_index": 7, "parts": ["statement", "proof"]},
        ],
        math_spans_json=["inline_math", "inline_math"],
    )

    result = retrieval_result_from_persisted_chunk(chunk, score=1.0)

    assert result.markdown_start_offset == 10
    assert result.markdown_end_offset == 40
    assert result.markdown_start_line == 3
    assert result.markdown_end_line == 5
    assert result.page_indices == [2, 1, 2]
    assert result.pdf_regions == [
        AppPdfRegion(page_index=1, bbox_2d=(1, 2, 3, 4)),
        AppPdfRegion(page_index=1, bbox_2d=(1, 2, 3, 4)),
    ]
    assert result.line_regions == [
        AppLineRegion(
            page_index=1,
            bbox_2d=(5, 6, 7, 8),
            global_line_index=9,
        ),
        AppLineRegion(
            page_index=1,
            bbox_2d=None,
            block_index=2,
            line_index=3,
        ),
    ]
    assert result.statement_indices == [7, 3, 7]
    assert [
        membership.model_dump(mode="json") for membership in result.statement_parts
    ] == [
        {"statement_index": 3, "parts": ["proof"]},
        {"statement_index": 7, "parts": ["statement", "proof"]},
    ]
    assert result.math_spans == ["inline_math", "inline_math"]


def test_retrieval_result_uses_established_null_collection_semantics() -> None:
    chunk = persisted_chunk(
        uuid4(),
        "chunk-null-collections",
        [1.0, 0.0],
        page_indices_json=None,
        pdf_regions_json=None,
        line_regions_json=None,
        statement_indices_json=None,
        statement_part_memberships_json=None,
        math_spans_json=None,
    )

    result = retrieval_result_from_persisted_chunk(chunk, score=1.0)

    assert result.page_indices == []
    assert result.pdf_regions == []
    assert result.line_regions == []
    assert result.statement_indices == []
    assert result.statement_parts == []
    assert result.math_spans == []


def test_retrieval_result_fails_loudly_for_undecodable_present_region() -> None:
    document_id = uuid4()
    chunk_id = "chunk-bad-region"
    chunk = persisted_chunk(
        document_id,
        chunk_id,
        [1.0, 0.0],
        pdf_regions_json=[{"page_index": 1, "bbox_2d": [1, 2, 3]}],
    )

    with pytest.raises(CanonicalRagChunkHydrationError) as exc_info:
        retrieval_result_from_persisted_chunk(chunk, score=1.0)

    message = str(exc_info.value)
    assert str(document_id) in message
    assert chunk_id in message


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
