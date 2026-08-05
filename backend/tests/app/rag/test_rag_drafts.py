from __future__ import annotations

from uuid import UUID

import pytest
from pydantic import ValidationError

from app.core.config import get_settings
from app.rag.drafts import (
    RagChunkDraft,
    RagEmbeddedChunk,
    RagIndexingResult,
    RagLineRegionDraft,
    RagSourceOffsets,
    rag_embedded_chunks_from_embeddings,
    rag_line_regions_to_payload,
)
from doc_processing.retrieval.contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagLocationAtomDiagnosticsSnapshot,
    RagLocationAtomSizeDistribution,
    RagSkippedStatementSpanExample,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)


_DOCUMENT_ID = UUID("00000000-0000-0000-0000-000000000001")
_CHUNKER_CONFIG = RAGChunkingConfig(max_chars=100, min_chunk_chars=0)
_CHUNKER = RagChunkerSnapshot(version="test", config=_CHUNKER_CONFIG)
_STATEMENT_SPAN_VALIDATION = RagStatementSpanValidationSnapshot(
    match_kind_counts=RagStatementSpanMatchCounts(
        exact=0,
        compact_whitespace=0,
        fuzzy=0,
        partial=0,
        mismatch=0,
        invalid_offsets=0,
    ),
    skipped_examples=(),
)
_EMBEDDING_DIMENSIONS = get_settings().pgvector_dimensions


@pytest.mark.parametrize(
    "config_payload",
    [
        {"max_chars": 100, "min_chunk_chars": 0},
        {"max_chars": True, "min_chunk_chars": 0},
        {"max_chars": 100, "min_chunk_chars": False},
        {"max_chars": "100", "min_chunk_chars": 0},
        {"max_chars": 100, "min_chunk_chars": 1.5},
    ],
)
def test_rag_chunker_snapshot_rejects_raw_config_mappings(
    config_payload: dict[str, object],
) -> None:
    with pytest.raises(
        ValidationError,
        match="Input should be an instance of RAGChunkingConfig",
    ):
        RagChunkerSnapshot.model_validate({"version": "test", "config": config_payload})


def test_rag_chunker_snapshot_preserves_canonical_config_identity() -> None:
    config = RAGChunkingConfig(max_chars=140, min_chunk_chars=10)

    snapshot = RagChunkerSnapshot.model_validate({"version": "test", "config": config})

    assert snapshot.config is config


def _result_from_chunking_payloads(chunks: list[object]) -> RagIndexingResult:
    return RagIndexingResult(
        document_id=_DOCUMENT_ID,
        ocr_revision=1,
        chunker=_CHUNKER,
        statement_span_validation=_STATEMENT_SPAN_VALIDATION,
        chunks=tuple(RagChunkDraft.from_chunking_payload(chunk) for chunk in chunks),
    )


def test_rag_chunk_from_chunking_payload_drops_chunker_only_fields() -> None:
    result = _result_from_chunking_payloads(
        [
            {
                "chunk_id": "chunk_001",
                "text": "A chunk.",
                "markdown_start_offset": 0,
                "markdown_end_offset": 8,
                "page_indices": [0],
                "statement_indices": [1],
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
        ]
    )

    assert result.chunk_count == 1
    assert result.chunks[0].chunk_id == "chunk_001"
    assert result.chunks[0].text == "A chunk."
    assert result.chunks[0].markdown_start_offset == 0
    assert result.chunks[0].markdown_end_offset == 8
    assert result.chunks[0].page_indices == (0,)
    assert result.chunks[0].statement_indices == (1,)
    assert "statements" not in result.chunks[0].model_dump(mode="json")
    assert result.chunks[0].pdf_regions[0].model_dump(mode="json") == {
        "page_index": 0,
        "bbox_2d": [1.0, 2.0, 3.0, 4.0],
    }
    assert set(result.chunks[0].pdf_regions[0].model_dump(mode="json")) == {
        "page_index",
        "bbox_2d",
    }
    assert result.chunks[0].line_regions[0].model_dump(mode="json") == {
        "page_index": 0,
        "bbox_2d": [1.0, 2.0, 3.0, 4.0],
        "global_line_index": 7,
        "block_index": 2,
        "line_index": 3,
    }
    assert set(result.chunks[0].line_regions[0].model_dump(mode="json")) == {
        "page_index",
        "bbox_2d",
        "global_line_index",
        "block_index",
        "line_index",
    }


@pytest.mark.parametrize("field_name", ["pdf_regions", "line_regions"])
def test_rag_chunk_adapter_rejects_null_regions(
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
        RagChunkDraft.from_chunking_payload(chunk)


@pytest.mark.parametrize("field_name", ["pdf_regions", "line_regions"])
def test_rag_chunk_adapter_rejects_missing_regions(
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
        RagChunkDraft.from_chunking_payload(chunk)


def test_rag_chunk_adapter_accepts_empty_region_lists() -> None:
    result = _result_from_chunking_payloads(
        [
            {
                "chunk_id": "chunk_001",
                "text": "A chunk.",
                "pdf_regions": [],
                "line_regions": [],
            }
        ]
    )

    assert result.chunks[0].pdf_regions == ()
    assert result.chunks[0].line_regions == ()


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


def test_rag_chunk_adapter_requires_chunk_id_and_text() -> None:
    with pytest.raises(ValidationError):
        RagChunkDraft.from_chunking_payload(
            {
                "chunk_id": "chunk_001",
                "pdf_regions": [],
                "line_regions": [],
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
def test_rag_chunk_adapter_rejects_incomplete_line_regions(
    line_region: dict[str, int],
) -> None:
    with pytest.raises(ValidationError):
        RagChunkDraft.from_chunking_payload(
            {
                "chunk_id": "chunk_001",
                "text": "A chunk.",
                "pdf_regions": [],
                "line_regions": [line_region],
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
def test_rag_chunk_adapter_accepts_valid_line_region_identities(
    line_region: dict[str, object],
    expected_payload: dict[str, object],
) -> None:
    result = _result_from_chunking_payloads(
        [
            {
                "chunk_id": "chunk_001",
                "text": "A chunk.",
                "pdf_regions": [],
                "line_regions": [line_region],
            }
        ]
    )

    assert rag_line_regions_to_payload(result.chunks[0].line_regions) == [
        expected_payload
    ]


def test_rag_line_region_draft_requires_region_signal() -> None:
    with pytest.raises(ValidationError):
        RagLineRegionDraft(page_index=0)


def test_rag_line_region_payload_keeps_bbox_none_for_line_identity() -> None:
    assert rag_line_regions_to_payload(
        [RagLineRegionDraft(page_index=0, global_line_index=7)]
    ) == [{"page_index": 0, "bbox_2d": None, "global_line_index": 7}]


def test_statement_span_validation_derives_totals_for_manifest() -> None:
    diagnostics = RagStatementSpanValidationSnapshot(
        match_kind_counts=RagStatementSpanMatchCounts(
            exact=2,
            compact_whitespace=1,
            fuzzy=3,
            partial=4,
            mismatch=5,
            invalid_offsets=6,
        ),
        skipped_examples=(
            RagSkippedStatementSpanExample(
                statement_index=7,
                name="Definition 7",
                kind="partial",
                span_length=10,
                statement_length=20,
                reason="length ratio below accepted range",
            ),
        ),
    )

    assert diagnostics.accepted_count == 6
    assert diagnostics.skipped_count == 15
    expected_manifest = {
        "accepted_count": 6,
        "skipped_count": 15,
        "match_kind_counts": {
            "exact": 2,
            "compact_whitespace": 1,
            "fuzzy": 3,
            "partial": 4,
            "mismatch": 5,
            "invalid_offsets": 6,
        },
        "skipped_examples": [
            {
                "statement_index": 7,
                "name": "Definition 7",
                "kind": "partial",
                "span_length": 10,
                "statement_length": 20,
                "reason": "length ratio below accepted range",
                "len_ratio": None,
                "char_similarity": None,
                "token_precision": None,
                "token_recall": None,
            }
        ],
    }
    result = RagIndexingResult(
        document_id=_DOCUMENT_ID,
        ocr_revision=1,
        chunker=_CHUNKER,
        statement_span_validation=diagnostics,
        chunks=(),
    )

    assert diagnostics.to_manifest_metadata() == expected_manifest
    assert (
        result.to_manifest_metadata()["statement_span_validation"] == expected_manifest
    )


@pytest.mark.parametrize("total_name", ["accepted_count", "skipped_count"])
def test_statement_span_validation_does_not_accept_derived_totals(
    total_name: str,
) -> None:
    payload = {
        "match_kind_counts": {
            "exact": 0,
            "compact_whitespace": 0,
            "fuzzy": 0,
            "partial": 0,
            "mismatch": 0,
            "invalid_offsets": 0,
        },
        "skipped_examples": [],
        total_name: 0,
    }

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RagStatementSpanValidationSnapshot.model_validate(payload)


@pytest.mark.parametrize("accepted_kind", ["exact", "compact_whitespace", "fuzzy"])
def test_skipped_statement_span_example_rejects_accepted_kinds(
    accepted_kind: str,
) -> None:
    with pytest.raises(ValidationError, match="Input should be"):
        RagSkippedStatementSpanExample.model_validate(
            {
                "statement_index": 0,
                "name": "Lemma 1",
                "kind": accepted_kind,
                "statement_length": 8,
            }
        )


@pytest.mark.parametrize(
    ("oversized_flags", "expected_oversized_count"),
    [([], 0), ([False], 0), ([True, False, True], 2)],
)
def test_rag_indexing_result_derives_counts_from_chunks(
    oversized_flags: list[bool],
    expected_oversized_count: int,
) -> None:
    result = RagIndexingResult(
        document_id=_DOCUMENT_ID,
        ocr_revision=1,
        chunker=_CHUNKER,
        statement_span_validation=_STATEMENT_SPAN_VALIDATION,
        chunks=[
            RagChunkDraft(
                chunk_id=f"chunk_{index:03d}",
                text="one",
                pdf_regions=[],
                line_regions=[],
                oversized=oversized,
            )
            for index, oversized in enumerate(oversized_flags, start=1)
        ],
    )

    assert result.chunk_count == len(oversized_flags)
    assert result.oversized_chunk_count == expected_oversized_count


def test_rag_indexing_result_does_not_accept_derived_or_manifest_fields() -> None:
    payload = {
        "document_id": _DOCUMENT_ID,
        "ocr_revision": 1,
        "chunker": _CHUNKER,
        "statement_span_validation": _STATEMENT_SPAN_VALIDATION,
        "chunks": [],
        "chunk_count": 0,
        "oversized_chunk_count": 0,
        "rag_manifest": {},
    }

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RagIndexingResult.model_validate(payload)


def test_rag_indexing_result_freezes_nested_values_and_serializes_manifest() -> None:
    result = RagIndexingResult(
        document_id=_DOCUMENT_ID,
        ocr_revision=1,
        chunker=_CHUNKER,
        statement_span_validation=_STATEMENT_SPAN_VALIDATION,
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                page_indices=[1],
                pdf_regions=[],
                line_regions=[],
                statement_indices=[0, 2],
                math_spans=["x"],
            )
        ],
    )

    with pytest.raises(AttributeError):
        result.chunker.config.max_chars = 200
    with pytest.raises(AttributeError):
        result.chunks.append(  # type: ignore[attr-defined]
            RagChunkDraft(
                chunk_id="chunk_002",
                text="two",
                pdf_regions=[],
                line_regions=[],
            )
        )
    chunk = result.chunks[0]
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
    assert result.to_manifest_metadata() == {
        "document_id": str(_DOCUMENT_ID),
        "ocr_revision": 1,
        "chunker_version": "test",
        "chunker_config": {"max_chars": 100, "min_chunk_chars": 0},
        "chunk_count": 1,
        "oversized_chunk_count": 0,
        "statement_span_validation": {
            "accepted_count": 0,
            "skipped_count": 0,
            "match_kind_counts": {
                "exact": 0,
                "compact_whitespace": 0,
                "fuzzy": 0,
                "partial": 0,
                "mismatch": 0,
                "invalid_offsets": 0,
            },
            "skipped_examples": [],
        },
        "location_atoms": {
            "canonical_atom_count": 0,
            "best_effort_atom_count": 0,
            "statement_atom_count": 0,
            "proof_atom_count": 0,
            "multi_atom_row_count": 0,
            "oversized_contiguous_atom_count": 0,
            "protected_gap_chars_avoided": 0,
            "size_distribution": {
                "up_to_100": 0,
                "from_101_to_500": 0,
                "from_501_to_1000": 0,
                "from_1001_to_4000": 0,
                "over_4000": 0,
            },
        },
    }
    assert chunk.model_dump(mode="json")["page_indices"] == [1]
    assert chunk.model_dump(mode="json")["statement_indices"] == [0, 2]
    assert chunk.model_dump(mode="json")["math_spans"] == ["x"]


def test_location_atom_diagnostics_are_strict_and_serialize_to_manifest() -> None:
    diagnostics = RagLocationAtomDiagnosticsSnapshot(
        canonical_atom_count=2,
        best_effort_atom_count=3,
        statement_atom_count=4,
        proof_atom_count=1,
        multi_atom_row_count=2,
        oversized_contiguous_atom_count=1,
        protected_gap_chars_avoided=847,
        size_distribution=RagLocationAtomSizeDistribution(
            up_to_100=3,
            from_101_to_500=1,
            over_4000=1,
        ),
    )
    result = RagIndexingResult(
        document_id=_DOCUMENT_ID,
        ocr_revision=1,
        chunker=_CHUNKER,
        statement_span_validation=_STATEMENT_SPAN_VALIDATION,
        chunks=(),
        location_atoms=diagnostics,
    )

    assert result.to_manifest_metadata()["location_atoms"] == {
        "canonical_atom_count": 2,
        "best_effort_atom_count": 3,
        "statement_atom_count": 4,
        "proof_atom_count": 1,
        "multi_atom_row_count": 2,
        "oversized_contiguous_atom_count": 1,
        "protected_gap_chars_avoided": 847,
        "size_distribution": {
            "up_to_100": 3,
            "from_101_to_500": 1,
            "from_501_to_1000": 0,
            "from_1001_to_4000": 0,
            "over_4000": 1,
        },
    }

    with pytest.raises(ValidationError):
        RagLocationAtomDiagnosticsSnapshot(canonical_atom_count=True)


def test_rag_manifest_uses_canonical_config_projection() -> None:
    class ConfigWithExtendedProjection(RAGChunkingConfig):
        def to_manifest_config(self) -> dict[str, int]:
            return {
                **super().to_manifest_config(),
                "projection_revision": 2,
            }

    config = ConfigWithExtendedProjection(max_chars=140, min_chunk_chars=10)
    result = RagIndexingResult(
        document_id=_DOCUMENT_ID,
        ocr_revision=1,
        chunker=RagChunkerSnapshot(version="test", config=config),
        statement_span_validation=_STATEMENT_SPAN_VALIDATION,
        chunks=(),
    )

    assert result.chunker.config is config
    assert result.to_manifest_metadata()["chunker_config"] == {
        "max_chars": 140,
        "min_chunk_chars": 10,
        "projection_revision": 2,
    }


def test_rag_indexing_result_with_embeddings_preserves_parent_and_order() -> None:
    result = RagIndexingResult(
        document_id=_DOCUMENT_ID,
        ocr_revision=1,
        chunker=_CHUNKER,
        statement_span_validation=_STATEMENT_SPAN_VALIDATION,
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="one",
                search_text="one",
                pdf_regions=[],
                line_regions=[],
            ),
            RagChunkDraft(
                chunk_id="chunk_002",
                text="two",
                search_text="two",
                pdf_regions=[],
                line_regions=[],
            ),
        ],
    )

    embedded = result.with_embeddings([[0.1, 0.0], [0.0, 0.1]], expected_dimensions=2)

    assert embedded.document_id == result.document_id
    assert embedded.ocr_revision == result.ocr_revision
    assert embedded.chunker is result.chunker
    assert embedded.chunker.config is _CHUNKER_CONFIG
    assert embedded.statement_span_validation is result.statement_span_validation
    assert [chunk.chunk_id for chunk in embedded.chunks] == ["chunk_001", "chunk_002"]
    assert [chunk.embedding for chunk in embedded.chunks] == [
        (0.1, 0.0),
        (0.0, 0.1),
    ]
    with pytest.raises(ValidationError):
        embedded.chunks[0].embedding = (0.0, 0.1)
