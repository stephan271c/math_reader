"""Validated RAG indexing drafts exchanged between chunking, embedding, and DB writes.

These Pydantic models normalize chunker output into the storage contract used by
``DocumentChunk`` while preserving source offsets, citation lines, regions, and
source checksums exactly after validation.
"""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import math
from types import MappingProxyType
from typing import Any
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from app.core.config import get_settings
from app.rag.chunk_contracts import (
    RagSourceOffsetsPayload,
    require_non_blank_search_text,
    strict_int as _contract_strict_int,
    strict_nonnegative_int as _contract_strict_nonnegative_int,
    strict_optional_nonnegative_int as _contract_strict_optional_nonnegative_int,
    strict_optional_nonnegative_int_list as _contract_strict_optional_nonnegative_int_list,
    strict_optional_positive_int as _contract_strict_optional_positive_int,
    validate_half_open_range as _contract_validate_half_open_range,
    validate_chunk_location_spans,
)
from app.documents.regions import AppLineRegionPayload, AppPdfRegionPayload


class RagSourceHashSnapshot(BaseModel):
    """Source revision used to build a complete RAG indexing result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None
    source_pdf_sha256: str | None


class RagSourceOffsets(BaseModel):
    """Zero-based half-open source offsets attached to a chunk."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start: int | None = None
    end: int | None = None

    @field_validator("start", "end", mode="before")
    @classmethod
    def _validate_strict_optional_offset(cls, value: object) -> object:
        return _strict_optional_nonnegative_int(value)

    @model_validator(mode="after")
    def _validate_offset_ordering(self) -> Self:
        _contract_validate_half_open_range(
            self.start,
            self.end,
            start_field="start",
            end_field="end",
        )
        return self


class RagPdfRegionDraft(BaseModel):
    """PDF-space citation geometry for a zero-based page index."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_index: int = Field(ge=0)
    bbox_2d: tuple[float, float, float, float] = Field(min_length=4, max_length=4)

    @field_validator("page_index", mode="before")
    @classmethod
    def _validate_strict_page_index(cls, value: object) -> object:
        return _strict_int(value)

    @field_validator("bbox_2d", mode="before")
    @classmethod
    def _validate_bbox_2d(cls, value: object) -> object:
        return _bbox_2d(value)


class RagLineRegionDraft(BaseModel):
    """Line-level citation signal from OCR layout or statement alignment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_index: int = Field(ge=0)
    bbox_2d: tuple[float, float, float, float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
    )
    global_line_index: int | None = Field(default=None, ge=0)
    block_index: int | None = Field(default=None, ge=0)
    line_index: int | None = Field(default=None, ge=0)

    @field_validator("page_index", mode="before")
    @classmethod
    def _validate_strict_page_index(cls, value: object) -> object:
        return _strict_int(value)

    @field_validator("global_line_index", "block_index", "line_index", mode="before")
    @classmethod
    def _validate_strict_optional_index(cls, value: object) -> object:
        if value is None:
            return value
        return _strict_int(value)

    @field_validator("bbox_2d", mode="before")
    @classmethod
    def _validate_optional_bbox_2d(cls, value: object) -> object:
        if value is None:
            return value
        return _bbox_2d(value)

    @model_validator(mode="after")
    def _validate_has_region_signal(self) -> Self:
        has_bbox = self.bbox_2d is not None
        has_global_line_index = self.global_line_index is not None
        has_block_line_key = (
            self.block_index is not None and self.line_index is not None
        )
        if not has_bbox and not has_global_line_index and not has_block_line_key:
            raise ValueError(
                "Line regions require bbox_2d, global_line_index, "
                "or both block_index and line_index."
            )
        return self


class RagChunkDraft(BaseModel):
    """Validated chunk payload before embeddings are attached."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    text: str
    search_text: str | None = None
    source_offsets: RagSourceOffsets | None = None
    markdown_start_offset: int | None = None
    markdown_end_offset: int | None = None
    markdown_start_line: int | None = None
    markdown_end_line: int | None = None
    page_start_index: int | None = None
    page_end_index: int | None = None
    page_indices: tuple[int, ...] | None = None
    pdf_regions: tuple[RagPdfRegionDraft, ...]
    line_regions: tuple[RagLineRegionDraft, ...]
    statement_indices: tuple[int, ...] | None = None
    math_spans: tuple[str, ...] | None = None
    oversized: bool = False
    source_ocr_markdown_sha256: str | None = None
    source_ocr_blocks_sha256: str | None = None
    source_pdf_sha256: str | None = None
    chunker_version: str | None = None
    chunker_config: Mapping[str, Any] | None = None

    @field_validator(
        "markdown_start_offset",
        "markdown_end_offset",
        "page_start_index",
        "page_end_index",
        mode="before",
    )
    @classmethod
    def _validate_strict_optional_nonnegative_int(cls, value: object) -> object:
        return _strict_optional_nonnegative_int(value)

    @field_validator("markdown_start_line", "markdown_end_line", mode="before")
    @classmethod
    def _validate_strict_optional_positive_line(cls, value: object) -> object:
        return _strict_optional_positive_int(value)

    @field_validator("page_indices", "statement_indices", mode="before")
    @classmethod
    def _validate_strict_optional_index_list(cls, value: object) -> object:
        return _strict_optional_nonnegative_int_list(value)

    @field_validator("chunker_config", mode="after")
    @classmethod
    def _freeze_chunker_config(
        cls,
        value: Mapping[str, Any] | None,
    ) -> Mapping[str, Any] | None:
        if value is None:
            return value
        return _freeze_json_mapping(value)

    @field_serializer("chunker_config")
    def _serialize_chunker_config(
        self,
        value: Mapping[str, Any] | None,
    ) -> dict[str, Any] | None:
        if value is None:
            return value
        return _json_payload(value)

    @field_validator("oversized", mode="before")
    @classmethod
    def _validate_strict_oversized(cls, value: object) -> object:
        return _strict_bool(value)

    @model_validator(mode="after")
    def _validate_chunk_span_ordering(self) -> Self:
        validate_chunk_location_spans(
            chunk_id=self.chunk_id,
            owner="RagChunkDraft",
            markdown_start_offset=self.markdown_start_offset,
            markdown_end_offset=self.markdown_end_offset,
            markdown_start_line=self.markdown_start_line,
            markdown_end_line=self.markdown_end_line,
            page_start_index=self.page_start_index,
            page_end_index=self.page_end_index,
        )
        return self


class RagEmbeddedChunk(RagChunkDraft):
    """Persistable chunk payload with its embedding vector."""

    search_text: str = Field(default="", validate_default=True)
    embedding: tuple[float, ...]

    @field_validator("search_text")
    @classmethod
    def _validate_persisted_search_text(cls, value: str, info) -> str:
        chunk_id = info.data.get("chunk_id", "<unknown>")
        return require_non_blank_search_text(
            value,
            chunk_id=chunk_id,
            owner=cls.__name__,
        )

    @field_validator("embedding", mode="before")
    @classmethod
    def _validate_configured_embedding(cls, value: object, info) -> tuple[float, ...]:
        return _validated_embedding(
            value,
            expected_dimensions=get_settings().pgvector_dimensions,
            chunk_id=info.data.get("chunk_id", "<unknown>"),
        )

    @classmethod
    def from_chunk(
        cls,
        *,
        chunk: RagChunkDraft,
        embedding: Sequence[float],
        expected_dimensions: int,
    ) -> Self:
        """Trust canonical draft fields and validate newly introduced facts."""

        search_text = require_non_blank_search_text(
            chunk.search_text,
            chunk_id=chunk.chunk_id,
            owner=cls.__name__,
        )
        validated_embedding = _validated_embedding(
            embedding,
            expected_dimensions=expected_dimensions,
            chunk_id=chunk.chunk_id,
        )
        canonical_fields = {
            field_name: getattr(chunk, field_name)
            for field_name in RagChunkDraft.model_fields
        }
        canonical_fields["search_text"] = search_text
        return cls.model_construct(
            **canonical_fields,
            embedding=validated_embedding,
        )


def rag_embedded_chunks_from_embeddings(
    *,
    chunks: Sequence[RagChunkDraft],
    embeddings: Sequence[Sequence[float]],
    expected_dimensions: int,
) -> tuple[RagEmbeddedChunk, ...]:
    """Attach embeddings to chunks without reordering either sequence."""

    _require_positive_embedding_dimensions(expected_dimensions)
    if len(chunks) != len(embeddings):
        raise ValueError("Chunk and embedding counts must match.")
    return tuple(
        RagEmbeddedChunk.from_chunk(
            chunk=chunk,
            embedding=embedding,
            expected_dimensions=expected_dimensions,
        )
        for chunk, embedding in zip(chunks, embeddings)
    )


class RagIndexingDraft(BaseModel):
    """Complete chunking result plus manifest before vector persistence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_count: int = Field(ge=0)
    oversized_chunk_count: int | None = Field(default=None, ge=0)
    rag_manifest: Mapping[str, Any]
    source_hashes: RagSourceHashSnapshot
    chunks: tuple[RagChunkDraft, ...]

    def with_embeddings(
        self,
        embeddings: Sequence[Sequence[float]],
        *,
        expected_dimensions: int,
    ) -> RagEmbeddedIndexingDraft:
        embedded_chunks = rag_embedded_chunks_from_embeddings(
            chunks=self.chunks,
            embeddings=embeddings,
            expected_dimensions=expected_dimensions,
        )
        return RagEmbeddedIndexingDraft.model_construct(
            chunk_count=self.chunk_count,
            oversized_chunk_count=self.oversized_chunk_count,
            rag_manifest=self.rag_manifest,
            source_hashes=self.source_hashes,
            chunks=embedded_chunks,
        )

    @field_validator("chunk_count", mode="before")
    @classmethod
    def _validate_strict_chunk_count(cls, value: object) -> object:
        return _strict_int(value)

    @field_validator("oversized_chunk_count", mode="before")
    @classmethod
    def _validate_strict_optional_oversized_chunk_count(cls, value: object) -> object:
        if value is None:
            return value
        return _strict_int(value)

    @field_validator("rag_manifest", mode="after")
    @classmethod
    def _freeze_rag_manifest(cls, value: Mapping[str, Any]) -> Mapping[str, Any]:
        return _freeze_json_mapping(value)

    @field_serializer("rag_manifest")
    def _serialize_rag_manifest(self, value: Mapping[str, Any]) -> dict[str, Any]:
        return _json_payload(value)

    @model_validator(mode="after")
    def _validate_count_consistency(self) -> Self:
        actual_chunk_count = len(self.chunks)
        if self.chunk_count != actual_chunk_count:
            raise ValueError("chunk_count must match the number of chunks.")

        actual_oversized_count = sum(1 for chunk in self.chunks if chunk.oversized)
        if (
            self.oversized_chunk_count is not None
            and self.oversized_chunk_count != actual_oversized_count
        ):
            raise ValueError("oversized_chunk_count must match oversized chunk flags.")

        manifest_chunk_count = self.rag_manifest.get("chunk_count")
        if manifest_chunk_count is not None:
            manifest_chunk_count = _strict_int(manifest_chunk_count)
            if manifest_chunk_count != self.chunk_count:
                raise ValueError("rag_manifest chunk_count must match chunk_count.")

        manifest_oversized_count = self.rag_manifest.get("oversized_chunk_count")
        if manifest_oversized_count is not None:
            manifest_oversized_count = _strict_int(manifest_oversized_count)
            if manifest_oversized_count != actual_oversized_count:
                raise ValueError(
                    "rag_manifest oversized_chunk_count must match oversized chunks."
                )

        expected_hashes = (
            self.source_hashes.ocr_markdown_sha256,
            self.source_hashes.ocr_blocks_sha256,
            self.source_hashes.source_pdf_sha256,
        )
        for chunk in self.chunks:
            chunk_hashes = (
                chunk.source_ocr_markdown_sha256,
                chunk.source_ocr_blocks_sha256,
                chunk.source_pdf_sha256,
            )
            if chunk_hashes != expected_hashes:
                raise ValueError(
                    "Chunk source hashes must match the indexing source snapshot "
                    f"for chunk_id={chunk.chunk_id!r}."
                )

        return self


class RagEmbeddedIndexingDraft(RagIndexingDraft):
    """Complete indexing result after every chunk has an embedding."""

    chunks: tuple[RagEmbeddedChunk, ...]


def rag_pdf_regions_to_payload(
    regions: Iterable[RagPdfRegionDraft],
) -> list[AppPdfRegionPayload]:
    """Serialize validated PDF regions into the JSON shape stored on chunks."""

    return [
        {
            "page_index": region.page_index,
            "bbox_2d": list(region.bbox_2d),
        }
        for region in regions
    ]


def rag_line_regions_to_payload(
    regions: Iterable[RagLineRegionDraft],
) -> list[AppLineRegionPayload]:
    """Serialize validated line regions into the JSON shape stored on chunks."""

    payloads: list[AppLineRegionPayload] = []
    for region in regions:
        payload: AppLineRegionPayload = {
            "page_index": region.page_index,
            "bbox_2d": list(region.bbox_2d) if region.bbox_2d is not None else None,
        }
        if region.global_line_index is not None:
            payload["global_line_index"] = region.global_line_index
        if region.block_index is not None:
            payload["block_index"] = region.block_index
        if region.line_index is not None:
            payload["line_index"] = region.line_index
        payloads.append(payload)
    return payloads


def rag_indexing_draft_from_chunking_result(
    value: object,
    *,
    source_hashes: RagSourceHashSnapshot,
) -> RagIndexingDraft:
    """Canonicalize raw chunker output against an explicit source snapshot."""

    if not isinstance(value, Mapping):
        raise ValueError("RAG chunking output must be a mapping.")

    raw_chunks = value.get("chunks")
    if not isinstance(raw_chunks, list):
        raise ValueError("chunks must be a list.")

    chunks = [_canonical_chunk_payload(chunk) for chunk in raw_chunks]
    return RagIndexingDraft.model_validate(
        {
            "chunk_count": value.get("chunk_count"),
            "oversized_chunk_count": value.get("oversized_chunk_count"),
            "rag_manifest": value.get("rag_manifest"),
            "source_hashes": source_hashes,
            "chunks": chunks,
        }
    )


def rag_source_offsets_to_payload(
    offsets: RagSourceOffsets,
) -> RagSourceOffsetsPayload:
    """Serialize canonical source offsets for the repository mapping."""

    return {"start": offsets.start, "end": offsets.end}


def rag_json_mapping_to_payload(value: Mapping[str, Any]) -> dict[str, Any]:
    """Copy an immutable canonical JSON mapping into a writable JSON payload."""

    return _json_payload(value)


def _canonical_chunk_payload(value: object) -> object:
    if not isinstance(value, Mapping):
        return value
    return {
        "chunk_id": value.get("chunk_id"),
        "text": value.get("text"),
        "search_text": value.get("search_text"),
        "source_offsets": _source_offsets_payload(value.get("source_offsets")),
        "markdown_start_offset": value.get("markdown_start_offset"),
        "markdown_end_offset": value.get("markdown_end_offset"),
        "markdown_start_line": value.get("markdown_start_line"),
        "markdown_end_line": value.get("markdown_end_line"),
        "page_start_index": value.get("page_start_index"),
        "page_end_index": value.get("page_end_index"),
        "page_indices": value.get("page_indices"),
        "pdf_regions": _required_region_payloads(
            value,
            field_name="pdf_regions",
            keys=("page_index", "bbox_2d"),
        ),
        "line_regions": _required_region_payloads(
            value,
            field_name="line_regions",
            keys=(
                "page_index",
                "bbox_2d",
                "global_line_index",
                "block_index",
                "line_index",
            ),
        ),
        "statement_indices": value.get("statement_indices"),
        "math_spans": value.get("math_spans"),
        "oversized": value.get("oversized", False),
        "source_ocr_markdown_sha256": value.get("source_ocr_markdown_sha256"),
        "source_ocr_blocks_sha256": value.get("source_ocr_blocks_sha256"),
        "source_pdf_sha256": value.get("source_pdf_sha256"),
        "chunker_version": value.get("chunker_version"),
        "chunker_config": value.get("chunker_config"),
    }


def _required_region_payloads(
    value: Mapping[str, object],
    *,
    field_name: str,
    keys: tuple[str, ...],
) -> object:
    if field_name not in value:
        raise ValueError(f"{field_name} is required.")
    return _region_payloads(value[field_name], keys=keys)


def _source_offsets_payload(value: object) -> object:
    if value is None or not isinstance(value, Mapping):
        return value
    return {
        "start": value.get("start"),
        "end": value.get("end"),
    }


def _region_payloads(value: object, *, keys: tuple[str, ...]) -> object:
    if not isinstance(value, list):
        return value
    return [
        {key: item.get(key) for key in keys} if isinstance(item, Mapping) else item
        for item in value
    ]


def _strict_int(value: object) -> int:
    return _contract_strict_int(value)


def _strict_nonnegative_int(value: object) -> int:
    return _contract_strict_nonnegative_int(value)


def _strict_optional_nonnegative_int(value: object) -> int | None:
    return _contract_strict_optional_nonnegative_int(value)


def _strict_optional_positive_int(value: object) -> int | None:
    return _contract_strict_optional_positive_int(value)


def _strict_optional_nonnegative_int_list(value: object) -> tuple[int, ...] | None:
    return _contract_strict_optional_nonnegative_int_list(value)


def _strict_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError("Value must be a strict boolean.")


def _bbox_2d(value: object) -> object:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("bbox_2d must contain exactly four numeric values.")
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise ValueError("bbox_2d must contain exactly four numeric values.")
    return tuple(value)


def _freeze_json_mapping(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(
        {key: _freeze_json_value(item) for key, item in dict(value).items()}
    )


def _freeze_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return _freeze_json_mapping(value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json_value(item) for item in value)
    return value


def _json_payload(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _json_payload(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_payload(item) for item in value]
    if isinstance(value, list):
        return [_json_payload(item) for item in value]
    return value


def _validated_embedding(
    value: object,
    *,
    expected_dimensions: int,
    chunk_id: str,
) -> tuple[float, ...]:
    _require_positive_embedding_dimensions(expected_dimensions)
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"Embedding for chunk_id={chunk_id!r} must be a list or tuple."
        )
    if len(value) != expected_dimensions:
        raise ValueError(
            f"Embedding for chunk_id={chunk_id!r} must contain exactly "
            f"{expected_dimensions} values; got {len(value)}."
        )

    embedding: list[float] = []
    for index, item in enumerate(value):
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise ValueError(
                f"Embedding for chunk_id={chunk_id!r} contains a non-numeric "
                f"value at index {index}."
            )
        numeric = float(item)
        if not math.isfinite(numeric):
            raise ValueError(
                f"Embedding for chunk_id={chunk_id!r} contains a non-finite "
                f"value at index {index}."
            )
        embedding.append(numeric)
    return tuple(embedding)


def _require_positive_embedding_dimensions(value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("Expected embedding dimensions must be a positive integer.")
