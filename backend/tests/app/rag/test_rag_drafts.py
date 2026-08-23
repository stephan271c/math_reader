from __future__ import annotations

from uuid import UUID

import pytest
from pydantic import ValidationError

from app.core.config import get_settings
from app.rag.chunking.contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagLocationDiagnosticsSnapshot,
    RagSkippedStatementSpanExample,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)
from app.rag.drafts import (
    RagChunkDraft,
    RagEmbeddedChunk,
    RagIndexingResult,
    rag_embedded_chunks_from_embeddings,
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


def _chunk(**updates: object) -> RagChunkDraft:
    values: dict[str, object] = {
        "chunk_id": "chunk_001",
        "text": "A chunk.",
        "search_text": "a chunk",
        "markdown_start_offset": 0,
        "markdown_end_offset": 8,
    }
    values.update(updates)
    return RagChunkDraft.model_validate(values)


def test_rag_chunker_snapshot_rejects_raw_config_mapping() -> None:
    with pytest.raises(
        ValidationError,
        match="Input should be an instance of RAGChunkingConfig",
    ):
        RagChunkerSnapshot.model_validate(
            {
                "version": "test",
                "config": {"max_chars": 100, "min_chunk_chars": 0},
            }
        )


def test_rag_chunker_snapshot_preserves_canonical_config_identity() -> None:
    config = RAGChunkingConfig(max_chars=140, min_chunk_chars=10)

    snapshot = RagChunkerSnapshot.model_validate({"version": "test", "config": config})

    assert snapshot.config is config


def test_rag_chunk_from_chunking_payload_keeps_only_minimal_fields() -> None:
    chunk = RagChunkDraft.from_chunking_payload(
        {
            "chunk_id": "chunk_001",
            "text": "A chunk.",
            "search_text": "a chunk",
            "markdown_start_offset": 0,
            "markdown_end_offset": 8,
            "statement_part_memberships": [
                {"statement_index": 1, "parts": ["statement"]}
            ],
            "source_offsets": {"start": 0, "end": 8},
            "page_indices": [0],
            "pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
            "line_regions": [{"page_index": 0, "global_line_index": 7}],
            "statement_indices": [1],
            "math_spans": ["x"],
            "oversized": True,
        }
    )

    assert chunk.model_dump(mode="json") == {
        "chunk_id": "chunk_001",
        "text": "A chunk.",
        "search_text": "a chunk",
        "markdown_start_offset": 0,
        "markdown_end_offset": 8,
        "statement_part_memberships": [{"statement_index": 1, "parts": ["statement"]}],
    }


@pytest.mark.parametrize(
    "missing_field",
    [
        "chunk_id",
        "text",
        "search_text",
        "markdown_start_offset",
        "markdown_end_offset",
    ],
)
def test_rag_chunk_adapter_requires_minimal_fields(missing_field: str) -> None:
    payload = _chunk().model_dump(mode="json")
    del payload[missing_field]

    with pytest.raises(ValidationError):
        RagChunkDraft.from_chunking_payload(payload)


def test_direct_chunk_rejects_removed_persistence_fields() -> None:
    payload = _chunk().model_dump(mode="json")
    payload["page_indices"] = [0]

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RagChunkDraft.model_validate(payload)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("markdown_start_offset", True),
        ("markdown_start_offset", -1),
        ("markdown_end_offset", "8"),
    ],
)
def test_rag_chunk_draft_rejects_coerced_or_negative_offsets(
    field_name: str,
    value: object,
) -> None:
    payload = _chunk().model_dump(mode="json")
    payload[field_name] = value

    with pytest.raises(ValidationError):
        RagChunkDraft.model_validate(payload)


@pytest.mark.parametrize(("start", "end"), [(1, 1), (2, 1)])
def test_rag_chunk_draft_rejects_empty_or_inverted_markdown_ranges(
    start: int,
    end: int,
) -> None:
    with pytest.raises(
        ValidationError,
        match="markdown_start_offset must be less than markdown_end_offset",
    ):
        _chunk(markdown_start_offset=start, markdown_end_offset=end)


@pytest.mark.parametrize("search_text", [None, " \n\t", "\x00", "\x00 \n\t\x00"])
def test_rag_chunk_requires_persistable_search_text(search_text: str | None) -> None:
    with pytest.raises(ValidationError, match="search_text"):
        _chunk(search_text=search_text)


@pytest.mark.parametrize(
    "memberships",
    [
        [{"statement_index": 2, "parts": ["proof", "statement"]}],
        [{"statement_index": 2, "parts": ["statement", "statement"]}],
        [{"statement_index": 2, "parts": []}],
        [
            {"statement_index": 2, "parts": ["statement"]},
            {"statement_index": 1, "parts": ["proof"]},
        ],
    ],
)
def test_rag_chunk_draft_rejects_noncanonical_statement_part_memberships(
    memberships: object,
) -> None:
    with pytest.raises(ValidationError):
        _chunk(statement_part_memberships=memberships)


def test_rag_chunk_draft_canonicalizes_nul_search_text_and_memberships() -> None:
    chunk = _chunk(
        search_text="alpha\x00 beta",
        statement_part_memberships=[
            {"statement_index": 2, "parts": ["statement", "proof"]}
        ],
    )

    assert chunk.search_text == "alpha beta"
    assert chunk.statement_part_memberships[0].statement_index == 2
    assert chunk.statement_part_memberships[0].parts == ("statement", "proof")


def test_rag_embedded_chunks_bind_chunks_to_embeddings_in_order() -> None:
    chunks = [
        _chunk(),
        _chunk(
            chunk_id="chunk_002",
            text="Second.",
            search_text="second",
            markdown_start_offset=8,
            markdown_end_offset=15,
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


def test_rag_embedded_chunks_reject_count_mismatch() -> None:
    with pytest.raises(ValueError, match="Chunk and embedding counts must match"):
        rag_embedded_chunks_from_embeddings(
            chunks=[_chunk()],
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


@pytest.mark.parametrize(
    ("embedding", "message"),
    [
        ([0.1], "exactly 2"),
        ([0.1, "0.2"], "non-numeric"),
        ([0.1, float("nan")], "non-finite"),
    ],
)
def test_embedding_transition_rejects_invalid_provider_vectors(
    embedding: object,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        RagEmbeddedChunk.from_chunk(
            chunk=_chunk(),
            embedding=embedding,  # type: ignore[arg-type]
            expected_dimensions=2,
        )


def test_direct_embedded_chunk_uses_configured_dimensions() -> None:
    with pytest.raises(ValidationError, match=f"exactly {_EMBEDDING_DIMENSIONS}"):
        RagEmbeddedChunk(
            **_chunk().model_dump(mode="python"),
            embedding=[0.1],
        )


def test_statement_span_validation_derives_transient_totals() -> None:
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
            ),
        ),
    )

    assert diagnostics.accepted_count == 6
    assert diagnostics.skipped_count == 15


def test_location_diagnostics_are_strict_transient_counts() -> None:
    diagnostics = RagLocationDiagnosticsSnapshot(
        canonical_location_count=2,
        best_effort_location_count=3,
        geometry_slice_count=4,
        protected_span_count=5,
        unlocated_row_count=6,
    )

    assert diagnostics.model_dump(mode="json") == {
        "canonical_location_count": 2,
        "best_effort_location_count": 3,
        "geometry_slice_count": 4,
        "protected_span_count": 5,
        "unlocated_row_count": 6,
    }
    with pytest.raises(ValidationError):
        RagLocationDiagnosticsSnapshot(canonical_location_count=True)


def test_rag_indexing_result_derives_count_and_freezes_nested_values() -> None:
    result = RagIndexingResult(
        document_id=_DOCUMENT_ID,
        ocr_revision=1,
        chunker=_CHUNKER,
        statement_span_validation=_STATEMENT_SPAN_VALIDATION,
        chunks=(_chunk(),),
    )

    assert result.chunk_count == 1
    with pytest.raises(AttributeError):
        result.chunker.config.max_chars = 200
    with pytest.raises(ValidationError):
        result.chunks[0].text = "mutated"


def test_rag_indexing_result_rejects_removed_manifest_and_derived_fields() -> None:
    payload = {
        "document_id": _DOCUMENT_ID,
        "ocr_revision": 1,
        "chunker": _CHUNKER,
        "statement_span_validation": _STATEMENT_SPAN_VALIDATION,
        "chunks": [],
        "chunk_count": 0,
        "rag_manifest": {},
    }

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RagIndexingResult.model_validate(payload)


def test_rag_indexing_result_with_embeddings_preserves_parent_and_order() -> None:
    result = RagIndexingResult(
        document_id=_DOCUMENT_ID,
        ocr_revision=1,
        chunker=_CHUNKER,
        statement_span_validation=_STATEMENT_SPAN_VALIDATION,
        chunks=(
            _chunk(),
            _chunk(
                chunk_id="chunk_002",
                text="Second.",
                search_text="second",
                markdown_start_offset=8,
                markdown_end_offset=15,
            ),
        ),
    )

    embedded = result.with_embeddings([[0.1, 0.0], [0.0, 0.1]], expected_dimensions=2)

    assert embedded.document_id == result.document_id
    assert embedded.ocr_revision == result.ocr_revision
    assert embedded.chunker is result.chunker
    assert embedded.statement_span_validation is result.statement_span_validation
    assert [chunk.chunk_id for chunk in embedded.chunks] == ["chunk_001", "chunk_002"]
    assert [chunk.embedding for chunk in embedded.chunks] == [
        (0.1, 0.0),
        (0.0, 0.1),
    ]
