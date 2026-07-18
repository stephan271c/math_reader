from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import get_settings
from app.rag.drafts import (
    RagChunkDraft,
    RagEmbeddedChunk,
    RagIndexingDraft,
    RagLineRegionDraft,
    RagSourceHashSnapshot,
    RagSourceOffsets,
    rag_embedded_chunks_from_embeddings,
    rag_indexing_draft_from_chunking_result as _canonicalize_chunking_result,
    rag_line_regions_to_payload,
)


_NULL_SOURCE_HASHES = RagSourceHashSnapshot(
    ocr_markdown_sha256=None,
    ocr_blocks_sha256=None,
    source_pdf_sha256=None,
)
_EMBEDDING_DIMENSIONS = get_settings().pgvector_dimensions


def rag_indexing_draft_from_chunking_result(value: object) -> RagIndexingDraft:
    return _canonicalize_chunking_result(value, source_hashes=_NULL_SOURCE_HASHES)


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
                    "markdown_start_offset": 0,
                    "markdown_end_offset": 8,
                    "page_indices": [0],
                    "statement_indices": [1],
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
    assert draft.chunks[0].chunk_id == "chunk_001"
    assert draft.chunks[0].text == "A chunk."
    assert draft.chunks[0].markdown_start_offset == 0
    assert draft.chunks[0].markdown_end_offset == 8
    assert draft.chunks[0].page_indices == (0,)
    assert draft.chunks[0].statement_indices == (1,)
    assert "statements" not in draft.chunks[0].model_dump(mode="json")
    assert draft.chunks[0].pdf_regions[0].model_dump(mode="json") == {
        "page_index": 0,
        "bbox_2d": [1.0, 2.0, 3.0, 4.0],
    }
    assert set(draft.chunks[0].pdf_regions[0].model_dump(mode="json")) == {
        "page_index",
        "bbox_2d",
    }
    assert draft.chunks[0].line_regions[0].model_dump(mode="json") == {
        "page_index": 0,
        "bbox_2d": [1.0, 2.0, 3.0, 4.0],
        "global_line_index": 7,
        "block_index": 2,
        "line_index": 3,
    }
    assert set(draft.chunks[0].line_regions[0].model_dump(mode="json")) == {
        "page_index",
        "bbox_2d",
        "global_line_index",
        "block_index",
        "line_index",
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

    assert draft.chunks[0].pdf_regions == ()
    assert draft.chunks[0].line_regions == ()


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

    assert chunk.pdf_regions == ()
    assert chunk.line_regions == ()


def test_rag_embedded_chunks_bind_chunks_to_embeddings() -> None:
    chunks = [
        RagChunkDraft(
            chunk_id="chunk_001",
            text="First chunk.",
            search_text="first chunk",
            pdf_regions=[],
            line_regions=[],
        ),
        RagChunkDraft(
            chunk_id="chunk_002",
            text="Second chunk.",
            search_text="second chunk",
            pdf_regions=[],
            line_regions=[],
        ),
    ]

    embedded_chunks = rag_embedded_chunks_from_embeddings(
        chunks=chunks,
        embeddings=[[0.1, 0.0], [0.0, 0.1]],
        expected_dimensions=2,
    )

    assert [embedded.chunk_id for embedded in embedded_chunks] == [
        "chunk_001",
        "chunk_002",
    ]
    assert [embedded.embedding for embedded in embedded_chunks] == [
        (0.1, 0.0),
        (0.0, 0.1),
    ]
    assert isinstance(embedded_chunks[0], RagEmbeddedChunk)


def test_rag_embedded_chunks_reject_count_mismatch() -> None:
    chunk = RagChunkDraft(
        chunk_id="chunk_001",
        text="A chunk.",
        search_text="a chunk",
        pdf_regions=[],
        line_regions=[],
    )

    with pytest.raises(ValueError, match="Chunk and embedding counts must match"):
        rag_embedded_chunks_from_embeddings(
            chunks=[chunk],
            embeddings=[],
            expected_dimensions=2,
        )


def test_empty_embedding_transition_still_requires_positive_dimensions() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        rag_embedded_chunks_from_embeddings(
            chunks=[],
            embeddings=[],
            expected_dimensions=0,
        )


@pytest.mark.parametrize("search_text", [None, " \n\t", "\x00", "\x00 \n\t\x00"])
def test_embedding_transition_requires_persistable_search_text(
    search_text: str | None,
) -> None:
    chunk = RagChunkDraft(
        chunk_id="chunk_001",
        text="A chunk.",
        search_text=search_text,
        pdf_regions=[],
        line_regions=[],
    )

    with pytest.raises(ValueError, match="search_text"):
        RagEmbeddedChunk.from_chunk(
            chunk=chunk,
            embedding=[0.1, 0.2],
            expected_dimensions=2,
        )


@pytest.mark.parametrize("search_text", ["\x00", "\x00 \n\t\x00"])
def test_direct_embedded_chunk_rejects_search_text_blank_after_nul_stripping(
    search_text: str,
) -> None:
    with pytest.raises(ValueError, match="search_text"):
        RagEmbeddedChunk(
            chunk_id="chunk_001",
            text="A chunk.",
            search_text=search_text,
            pdf_regions=[],
            line_regions=[],
            embedding=[0.1] * _EMBEDDING_DIMENSIONS,
        )


@pytest.mark.parametrize(
    ("search_text", "expected"),
    [
        ("alpha\x00beta", "alphabeta"),
        ("already canonical", "already canonical"),
    ],
)
def test_embedded_chunk_construction_paths_share_canonical_search_text(
    search_text: str,
    expected: str,
) -> None:
    chunk = RagChunkDraft(
        chunk_id="chunk_001",
        text="A chunk.",
        search_text=search_text,
        pdf_regions=[],
        line_regions=[],
    )

    transitioned = RagEmbeddedChunk.from_chunk(
        chunk=chunk,
        embedding=[0.1, 0.2],
        expected_dimensions=2,
    )
    direct = RagEmbeddedChunk(
        chunk_id="chunk_001",
        text="A chunk.",
        search_text=search_text,
        pdf_regions=[],
        line_regions=[],
        embedding=[0.1] * _EMBEDDING_DIMENSIONS,
    )

    assert transitioned.search_text == expected
    assert direct.search_text == expected


@pytest.mark.parametrize(
    ("embedding", "message"),
    [
        (None, "list or tuple"),
        ([], "exactly 2"),
        ([0.1], "exactly 2"),
        ([0.1, 0.2, 0.3], "exactly 2"),
        ([0.1, "0.2"], "non-numeric"),
        ([0.1, True], "non-numeric"),
        ([0.1, float("nan")], "non-finite"),
        ([0.1, float("inf")], "non-finite"),
    ],
)
def test_embedding_transition_rejects_invalid_provider_vectors(
    embedding: object,
    message: str,
) -> None:
    chunk = RagChunkDraft(
        chunk_id="chunk_001",
        text="A chunk.",
        search_text="a chunk",
        pdf_regions=[],
        line_regions=[],
    )

    with pytest.raises(ValueError, match=message):
        RagEmbeddedChunk.from_chunk(
            chunk=chunk,
            embedding=embedding,  # type: ignore[arg-type]
            expected_dimensions=2,
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("markdown_start_offset", "1"),
        ("markdown_end_offset", -1),
        ("page_start_index", True),
        ("page_end_index", 1.0),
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
        ("markdown_end_line", 0),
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
        {"start": -1, "end": 1},
        {"start": 1, "end": True},
        {"start": 1, "end": 2.0},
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
        ("page_indices", [1, "2"]),
        ("statement_indices", (1,)),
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
    assert chunk.page_indices == (1,)
    assert chunk.statement_indices == (0, 2)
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


@pytest.mark.parametrize(
    ("payload_overrides", "chunk_overrides", "message_fragment"),
    [
        pytest.param(
            {
                "chunk_count": 2,
                "rag_manifest": {"chunk_count": 2, "oversized_chunk_count": 0},
            },
            {},
            "chunk_count must match",
            id="chunk-count",
        ),
        pytest.param(
            {},
            {"oversized": True},
            "oversized_chunk_count must match",
            id="oversized-count",
        ),
        pytest.param(
            {"rag_manifest": {"chunk_count": 2, "oversized_chunk_count": 0}},
            {},
            "rag_manifest chunk_count",
            id="manifest-chunk-count",
        ),
        pytest.param(
            {
                "oversized_chunk_count": None,
                "rag_manifest": {"chunk_count": 1, "oversized_chunk_count": 0},
            },
            {"oversized": True},
            "rag_manifest oversized_chunk_count",
            id="manifest-oversized-count",
        ),
    ],
)
def test_rag_indexing_draft_rejects_count_mismatches(
    payload_overrides: dict[str, object],
    chunk_overrides: dict[str, object],
    message_fragment: str,
) -> None:
    chunk = {
        "chunk_id": "chunk_001",
        "text": "one",
        "pdf_regions": [],
        "line_regions": [],
        **chunk_overrides,
    }
    payload = {
        "chunk_count": 1,
        "oversized_chunk_count": 0,
        "rag_manifest": {"chunk_count": 1, "oversized_chunk_count": 0},
        "chunks": [chunk],
        **payload_overrides,
    }

    with pytest.raises(ValidationError, match=message_fragment):
        rag_indexing_draft_from_chunking_result(payload)


def test_rag_indexing_draft_freezes_nested_values_and_serializes_json_shapes() -> None:
    draft = RagIndexingDraft(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={
            "chunk_count": 1,
            "oversized_chunk_count": 0,
            "chunker_version": "test",
            "source_hashes": {"ocr_markdown_sha256": None},
        },
        source_hashes=_NULL_SOURCE_HASHES,
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                page_indices=[1],
                pdf_regions=[],
                line_regions=[],
                statement_indices=[0, 2],
                math_spans=["x"],
                chunker_config={"limits": {"max_chars": 100}, "flags": [True]},
            )
        ],
    )

    with pytest.raises(ValidationError):
        draft.chunk_count = 2
    with pytest.raises(AttributeError):
        draft.chunks.append(  # type: ignore[attr-defined]
            RagChunkDraft(
                chunk_id="chunk_002",
                text="two",
                pdf_regions=[],
                line_regions=[],
            )
        )
    with pytest.raises(TypeError):
        draft.rag_manifest["chunk_count"] = 2
    with pytest.raises(TypeError):
        draft.rag_manifest["source_hashes"]["ocr_markdown_sha256"] = "abc"

    chunk = draft.chunks[0]
    with pytest.raises(ValidationError):
        chunk.text = "mutated"
    with pytest.raises(AttributeError):
        chunk.pdf_regions.append("region")  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        chunk.line_regions.append("region")  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        chunk.page_indices.append(2)  # type: ignore[union-attr]
    with pytest.raises(AttributeError):
        chunk.statement_indices.append(3)  # type: ignore[union-attr]
    with pytest.raises(TypeError):
        chunk.chunker_config["limits"]["max_chars"] = 200
    with pytest.raises(AttributeError):
        chunk.chunker_config["flags"].append(False)

    assert draft.model_dump(mode="json")["rag_manifest"] == {
        "chunk_count": 1,
        "oversized_chunk_count": 0,
        "chunker_version": "test",
        "source_hashes": {"ocr_markdown_sha256": None},
    }
    assert chunk.model_dump(mode="json")["page_indices"] == [1]
    assert chunk.model_dump(mode="json")["statement_indices"] == [0, 2]
    assert chunk.model_dump(mode="json")["math_spans"] == ["x"]
    assert chunk.model_dump(mode="json")["chunker_config"] == {
        "limits": {"max_chars": 100},
        "flags": [True],
    }


def test_rag_indexing_draft_with_embeddings_returns_embedded_draft() -> None:
    draft = RagIndexingDraft(
        chunk_count=1,
        oversized_chunk_count=0,
        rag_manifest={"chunk_count": 1, "oversized_chunk_count": 0},
        source_hashes=_NULL_SOURCE_HASHES,
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                search_text="one",
                pdf_regions=[],
                line_regions=[],
            )
        ],
    )

    embedded = draft.with_embeddings([[0.1, 0.0]], expected_dimensions=2)

    assert embedded.chunk_count == 1
    assert embedded.chunks[0].chunk_id == "chunk_001"
    assert embedded.chunks[0].embedding == (0.1, 0.0)
    with pytest.raises(ValidationError):
        embedded.chunks[0].embedding = (0.0, 0.1)


def test_rag_indexing_draft_rejects_chunk_outside_source_snapshot() -> None:
    with pytest.raises(ValidationError, match="source hashes must match"):
        RagIndexingDraft(
            chunk_count=1,
            oversized_chunk_count=0,
            rag_manifest={"chunk_count": 1, "oversized_chunk_count": 0},
            source_hashes=RagSourceHashSnapshot(
                ocr_markdown_sha256="a" * 64,
                ocr_blocks_sha256=None,
                source_pdf_sha256=None,
            ),
            chunks=[
                RagChunkDraft(
                    chunk_id="chunk_001",
                    text="one",
                    search_text="one",
                    pdf_regions=[],
                    line_regions=[],
                )
            ],
        )
