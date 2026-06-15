from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.rag.drafts import (
    RagChunkDraft,
    RagIndexingDraft,
    RagLineRegionDraft,
    rag_indexing_draft_from_chunking_result,
    rag_line_regions_to_payload,
)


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


def test_rag_indexing_draft_adapter_rejects_non_list_chunks() -> None:
    with pytest.raises(ValueError, match="chunks must be a list"):
        rag_indexing_draft_from_chunking_result(
            {
                "chunk_count": 1,
                "oversized_chunk_count": 0,
                "rag_manifest": {"chunk_count": 1, "oversized_chunk_count": 0},
                "chunks": ({"chunk_id": "chunk_001", "text": "A chunk."},),
            }
        )


@pytest.mark.parametrize("field_name", ["pdf_regions", "line_regions"])
def test_rag_indexing_draft_adapter_rejects_null_regions(
    field_name: str,
) -> None:
    chunk = {
        "chunk_id": "chunk_001",
        "text": "A chunk.",
        "pdf_regions": [],
        "line_regions": [],
    }
    chunk[field_name] = None

    with pytest.raises(ValidationError):
        rag_indexing_draft_from_chunking_result(
            {
                "chunk_count": 1,
                "oversized_chunk_count": 0,
                "rag_manifest": {"chunk_count": 1, "oversized_chunk_count": 0},
                "chunks": [chunk],
            }
        )


@pytest.mark.parametrize("field_name", ["pdf_regions", "line_regions"])
def test_rag_indexing_draft_adapter_rejects_missing_regions(
    field_name: str,
) -> None:
    chunk = {
        "chunk_id": "chunk_001",
        "text": "A chunk.",
        "pdf_regions": [],
        "line_regions": [],
    }
    del chunk[field_name]

    with pytest.raises(ValueError, match=f"{field_name} is required"):
        rag_indexing_draft_from_chunking_result(
            {
                "chunk_count": 1,
                "oversized_chunk_count": 0,
                "rag_manifest": {"chunk_count": 1, "oversized_chunk_count": 0},
                "chunks": [chunk],
            }
        )


def test_rag_indexing_draft_adapter_accepts_empty_region_lists() -> None:
    draft = rag_indexing_draft_from_chunking_result(
        {
            "chunk_count": 1,
            "oversized_chunk_count": 0,
            "rag_manifest": {"chunk_count": 1, "oversized_chunk_count": 0},
            "chunks": [
                {
                    "chunk_id": "chunk_001",
                    "text": "A chunk.",
                    "pdf_regions": [],
                    "line_regions": [],
                }
            ],
        }
    )

    assert draft.chunks[0].pdf_regions == []
    assert draft.chunks[0].line_regions == []


@pytest.mark.parametrize("field_name", ["pdf_regions", "line_regions"])
def test_rag_chunk_draft_rejects_missing_region_fields(field_name: str) -> None:
    chunk = {
        "chunk_id": "chunk_001",
        "text": "A chunk.",
        "pdf_regions": [],
        "line_regions": [],
    }
    del chunk[field_name]

    with pytest.raises(ValidationError):
        RagChunkDraft.model_validate(chunk)


def test_rag_chunk_draft_accepts_explicit_empty_region_lists() -> None:
    chunk = RagChunkDraft(
        chunk_id="chunk_001",
        text="A chunk.",
        pdf_regions=[],
        line_regions=[],
    )

    assert chunk.pdf_regions == []
    assert chunk.line_regions == []


def test_rag_indexing_draft_adapter_requires_chunk_id_and_text() -> None:
    with pytest.raises(ValidationError):
        rag_indexing_draft_from_chunking_result(
            {
                "chunk_count": 1,
                "rag_manifest": {"chunk_count": 1},
                "chunks": [
                    {
                        "chunk_id": "chunk_001",
                        "pdf_regions": [],
                        "line_regions": [],
                    }
                ],
            }
        )


@pytest.mark.parametrize(
    "line_region",
    [
        {"page_index": 0},
        {"page_index": 0, "block_index": 2},
        {"page_index": 0, "line_index": 3},
    ],
)
def test_rag_indexing_draft_adapter_rejects_incomplete_line_regions(
    line_region: dict[str, int],
) -> None:
    with pytest.raises(ValidationError):
        rag_indexing_draft_from_chunking_result(
            {
                "chunk_count": 1,
                "oversized_chunk_count": 0,
                "rag_manifest": {"chunk_count": 1, "oversized_chunk_count": 0},
                "chunks": [
                    {
                        "chunk_id": "chunk_001",
                        "text": "A chunk.",
                        "pdf_regions": [],
                        "line_regions": [line_region],
                    }
                ],
            }
        )


@pytest.mark.parametrize(
    ("line_region", "expected_payload"),
    [
        (
            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
            {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
        ),
        (
            {"page_index": 0, "global_line_index": 7},
            {"page_index": 0, "bbox_2d": None, "global_line_index": 7},
        ),
        (
            {"page_index": 0, "block_index": 2, "line_index": 3},
            {"page_index": 0, "bbox_2d": None, "block_index": 2, "line_index": 3},
        ),
    ],
)
def test_rag_indexing_draft_adapter_accepts_valid_line_region_identities(
    line_region: dict[str, object],
    expected_payload: dict[str, object],
) -> None:
    draft = rag_indexing_draft_from_chunking_result(
        {
            "chunk_count": 1,
            "oversized_chunk_count": 0,
            "rag_manifest": {"chunk_count": 1, "oversized_chunk_count": 0},
            "chunks": [
                {
                    "chunk_id": "chunk_001",
                    "text": "A chunk.",
                    "pdf_regions": [],
                    "line_regions": [line_region],
                }
            ],
        }
    )

    assert rag_line_regions_to_payload(draft.chunks[0].line_regions) == [
        expected_payload
    ]


def test_rag_line_region_draft_requires_region_signal() -> None:
    with pytest.raises(ValidationError):
        RagLineRegionDraft(page_index=0)


def test_rag_line_region_payload_keeps_bbox_none_for_line_identity() -> None:
    assert rag_line_regions_to_payload(
        [RagLineRegionDraft(page_index=0, global_line_index=7)]
    ) == [{"page_index": 0, "bbox_2d": None, "global_line_index": 7}]


def test_rag_indexing_draft_rejects_chunk_count_mismatch() -> None:
    with pytest.raises(ValidationError):
        rag_indexing_draft_from_chunking_result(
            {
                "chunk_count": 2,
                "oversized_chunk_count": 0,
                "rag_manifest": {"chunk_count": 2, "oversized_chunk_count": 0},
                "chunks": [
                    {
                        "chunk_id": "chunk_001",
                        "text": "one",
                        "pdf_regions": [],
                        "line_regions": [],
                    }
                ],
            }
        )


def test_rag_indexing_draft_rejects_oversized_chunk_count_mismatch() -> None:
    with pytest.raises(ValidationError):
        rag_indexing_draft_from_chunking_result(
            {
                "chunk_count": 1,
                "oversized_chunk_count": 0,
                "rag_manifest": {"chunk_count": 1, "oversized_chunk_count": 0},
                "chunks": [
                    {
                        "chunk_id": "chunk_001",
                        "text": "one",
                        "pdf_regions": [],
                        "line_regions": [],
                        "oversized": True,
                    }
                ],
            }
        )


def test_rag_indexing_draft_rejects_manifest_chunk_count_mismatch() -> None:
    with pytest.raises(ValidationError):
        rag_indexing_draft_from_chunking_result(
            {
                "chunk_count": 1,
                "oversized_chunk_count": 0,
                "rag_manifest": {"chunk_count": 2, "oversized_chunk_count": 0},
                "chunks": [
                    {
                        "chunk_id": "chunk_001",
                        "text": "one",
                        "pdf_regions": [],
                        "line_regions": [],
                    }
                ],
            }
        )


def test_rag_indexing_draft_rejects_manifest_oversized_chunk_count_mismatch() -> None:
    with pytest.raises(ValidationError):
        rag_indexing_draft_from_chunking_result(
            {
                "chunk_count": 1,
                "rag_manifest": {"chunk_count": 1, "oversized_chunk_count": 0},
                "chunks": [
                    {
                        "chunk_id": "chunk_001",
                        "text": "one",
                        "pdf_regions": [],
                        "line_regions": [],
                        "oversized": True,
                    }
                ],
            }
        )


def test_rag_indexing_persistence_payload_returns_fresh_manifest() -> None:
    draft = RagIndexingDraft(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={
            "chunk_count": 1,
            "oversized_chunk_count": 0,
            "chunker_version": "test",
        },
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                pdf_regions=[],
                line_regions=[],
            )
        ],
    )

    payload = draft.to_persistence_payload()
    draft.rag_manifest["chunk_count"] = 2

    assert payload.rag_manifest is not draft.rag_manifest
    assert payload.rag_manifest == {
        "chunk_count": 1,
        "oversized_chunk_count": 0,
        "chunker_version": "test",
    }
    assert payload.chunks == tuple(draft.chunks)


def test_rag_indexing_persistence_payload_rejects_mutated_manifest_count() -> None:
    draft = RagIndexingDraft(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 1, "oversized_chunk_count": 0},
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                pdf_regions=[],
                line_regions=[],
            )
        ],
    )
    draft.rag_manifest["chunk_count"] = 2

    with pytest.raises(ValidationError, match="rag_manifest chunk_count"):
        draft.to_persistence_payload()


def test_rag_indexing_persistence_payload_rejects_mutated_chunks() -> None:
    draft = RagIndexingDraft(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 1, "oversized_chunk_count": 0},
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                pdf_regions=[],
                line_regions=[],
            )
        ],
    )
    draft.chunks.append(
        RagChunkDraft(
            chunk_id="chunk_002",
            text="two",
            pdf_regions=[],
            line_regions=[],
        )
    )

    with pytest.raises(ValidationError, match="chunk_count must match"):
        draft.to_persistence_payload()
