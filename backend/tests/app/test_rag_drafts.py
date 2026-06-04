from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.rag.drafts import rag_indexing_draft_from_chunking_result


def test_rag_indexing_draft_adapter_drops_chunker_only_fields() -> None:
    draft = rag_indexing_draft_from_chunking_result(
        {
            "chunk_count": 1,
            "oversized_chunk_count": 0,
            "rag_manifest": {"chunk_count": 1},
            "chunks": [
                {
                    "chunk_id": "chunk_001",
                    "text": "A chunk.",
                    "statements": [{"name": "Theorem 1"}],
                    "pdf_regions": [
                        {
                            "page_index": 0,
                            "page_number": 1,
                            "bbox_2d": [1, 2, 3, 4],
                            "source": "ocr_block",
                        }
                    ],
                    "line_regions": [
                        {
                            "page_index": 0,
                            "page_number": 1,
                            "bbox_2d": [1, 2, 3, 4],
                            "global_line_index": 7,
                            "block_index": 2,
                            "line_index": 3,
                            "geometry_relation": "contained",
                        }
                    ],
                }
            ],
        }
    )

    assert draft.chunk_count == 1
    assert draft.chunks[0].pdf_regions[0].model_dump(mode="json") == {
        "page_index": 0,
        "bbox_2d": [1.0, 2.0, 3.0, 4.0],
    }
    assert draft.chunks[0].line_regions[0].model_dump(mode="json") == {
        "page_index": 0,
        "bbox_2d": [1.0, 2.0, 3.0, 4.0],
        "global_line_index": 7,
        "block_index": 2,
        "line_index": 3,
    }


def test_rag_indexing_draft_adapter_requires_chunk_id_and_text() -> None:
    with pytest.raises(ValidationError):
        rag_indexing_draft_from_chunking_result(
            {
                "chunk_count": 1,
                "rag_manifest": {"chunk_count": 1},
                "chunks": [{"chunk_id": "chunk_001"}],
            }
        )
