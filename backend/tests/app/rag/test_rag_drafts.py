from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.rag.drafts import (
    RagChunkDraft,
    RagIndexingDraft,
    RagLineRegionDraft,
    RagSourceOffsets,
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


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("markdown_start_offset", "1"),
        ("markdown_start_offset", True),
        ("markdown_start_offset", 1.0),
        ("markdown_start_offset", -1),
        ("markdown_end_offset", "1"),
        ("markdown_end_offset", True),
        ("markdown_end_offset", 1.0),
        ("markdown_end_offset", -1),
        ("page_start_index", "1"),
        ("page_start_index", True),
        ("page_start_index", 1.0),
        ("page_start_index", -1),
        ("page_end_index", "1"),
        ("page_end_index", True),
        ("page_end_index", 1.0),
        ("page_end_index", -1),
    ],
)
def test_rag_chunk_draft_rejects_coerced_or_negative_integer_fields(
    field_name: str,
    value: object,
) -> None:
    chunk = {
        "chunk_id": "chunk_001",
        "text": "A chunk.",
        "pdf_regions": [],
        "line_regions": [],
        field_name: value,
    }

    with pytest.raises(ValidationError):
        RagChunkDraft.model_validate(chunk)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("markdown_start_line", "3"),
        ("markdown_start_line", True),
        ("markdown_start_line", 3.0),
        ("markdown_start_line", 0),
        ("markdown_start_line", -1),
        ("markdown_end_line", "3"),
        ("markdown_end_line", True),
        ("markdown_end_line", 3.0),
        ("markdown_end_line", 0),
        ("markdown_end_line", -1),
    ],
)
def test_rag_chunk_draft_rejects_invalid_markdown_line_fields(
    field_name: str,
    value: object,
) -> None:
    chunk = {
        "chunk_id": "chunk_001",
        "text": "A chunk.",
        "pdf_regions": [],
        "line_regions": [],
        field_name: value,
    }

    with pytest.raises(ValidationError):
        RagChunkDraft.model_validate(chunk)


@pytest.mark.parametrize(
    "source_offsets",
    [
        {"start": "0", "end": 1},
        {"start": True, "end": 1},
        {"start": 0.0, "end": 1},
        {"start": -1, "end": 1},
        {"start": 1, "end": "2"},
        {"start": 1, "end": True},
        {"start": 1, "end": 2.0},
        {"start": 1, "end": -2},
    ],
)
def test_rag_source_offsets_rejects_coerced_or_negative_offsets(
    source_offsets: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        RagSourceOffsets.model_validate(source_offsets)


@pytest.mark.parametrize(
    "source_offsets",
    [
        {"start": 1, "end": 1},
        {"start": 2, "end": 1},
    ],
)
def test_rag_source_offsets_rejects_empty_or_inverted_ranges(
    source_offsets: dict[str, int],
) -> None:
    with pytest.raises(ValidationError, match="start must be less than end"):
        RagSourceOffsets.model_validate(source_offsets)


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (1, 1),
        (2, 1),
    ],
)
def test_rag_chunk_draft_rejects_empty_or_inverted_markdown_ranges(
    start: int,
    end: int,
) -> None:
    with pytest.raises(
        ValidationError,
        match="markdown_start_offset must be less than markdown_end_offset",
    ):
        RagChunkDraft(
            chunk_id="chunk_001",
            text="A chunk.",
            markdown_start_offset=start,
            markdown_end_offset=end,
            pdf_regions=[],
            line_regions=[],
        )


def test_rag_chunk_draft_rejects_inverted_page_bounds() -> None:
    with pytest.raises(
        ValidationError,
        match="page_start_index must be less than or equal to page_end_index",
    ):
        RagChunkDraft(
            chunk_id="chunk_001",
            text="A chunk.",
            page_start_index=2,
            page_end_index=1,
            pdf_regions=[],
            line_regions=[],
        )


def test_rag_chunk_draft_rejects_inverted_markdown_line_bounds() -> None:
    with pytest.raises(
        ValidationError,
        match="markdown_start_line must be less than or equal to markdown_end_line",
    ):
        RagChunkDraft(
            chunk_id="chunk_001",
            text="A chunk.",
            markdown_start_line=4,
            markdown_end_line=3,
            pdf_regions=[],
            line_regions=[],
        )


def test_rag_chunk_draft_accepts_equal_page_bounds() -> None:
    chunk = RagChunkDraft(
        chunk_id="chunk_001",
        text="A chunk.",
        page_start_index=1,
        page_end_index=1,
        pdf_regions=[],
        line_regions=[],
    )

    assert chunk.page_start_index == 1
    assert chunk.page_end_index == 1


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("page_indices", "1"),
        ("page_indices", (1,)),
        ("page_indices", [1, "2"]),
        ("page_indices", [1, True]),
        ("page_indices", [1, 2.0]),
        ("page_indices", [1, -2]),
        ("statement_indices", "1"),
        ("statement_indices", (1,)),
        ("statement_indices", [1, "2"]),
        ("statement_indices", [1, True]),
        ("statement_indices", [1, 2.0]),
        ("statement_indices", [1, -2]),
    ],
)
def test_rag_chunk_draft_rejects_malformed_index_lists(
    field_name: str,
    value: object,
) -> None:
    chunk = {
        "chunk_id": "chunk_001",
        "text": "A chunk.",
        "pdf_regions": [],
        "line_regions": [],
        field_name: value,
    }

    with pytest.raises(ValidationError):
        RagChunkDraft.model_validate(chunk)


@pytest.mark.parametrize("oversized", ["true", "False", 1, 0, None])
def test_rag_chunk_draft_rejects_non_bool_oversized(oversized: object) -> None:
    with pytest.raises(ValidationError, match="strict boolean"):
        RagChunkDraft(
            chunk_id="chunk_001",
            text="A chunk.",
            oversized=oversized,
            pdf_regions=[],
            line_regions=[],
        )


@pytest.mark.parametrize("oversized", [True, False])
def test_rag_chunk_draft_accepts_bool_oversized(oversized: bool) -> None:
    chunk = RagChunkDraft(
        chunk_id="chunk_001",
        text="A chunk.",
        oversized=oversized,
        pdf_regions=[],
        line_regions=[],
    )

    assert chunk.oversized is oversized


def test_rag_chunk_draft_accepts_strict_internal_metadata_and_integer_bbox() -> None:
    chunk = RagChunkDraft(
        chunk_id="chunk_001",
        text="A chunk.",
        source_offsets={"start": 0, "end": 10},
        markdown_start_offset=0,
        markdown_end_offset=10,
        markdown_start_line=3,
        markdown_end_line=3,
        page_start_index=1,
        page_end_index=1,
        page_indices=[1],
        pdf_regions=[{"page_index": 1, "bbox_2d": [1, 2, 3, 4]}],
        line_regions=[],
        statement_indices=[0, 2],
        oversized=True,
    )

    assert chunk.source_offsets == RagSourceOffsets(start=0, end=10)
    assert chunk.markdown_start_line == 3
    assert chunk.markdown_end_line == 3
    assert chunk.page_indices == [1]
    assert chunk.statement_indices == [0, 2]
    assert chunk.pdf_regions[0].model_dump(mode="json") == {
        "page_index": 1,
        "bbox_2d": [1.0, 2.0, 3.0, 4.0],
    }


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
