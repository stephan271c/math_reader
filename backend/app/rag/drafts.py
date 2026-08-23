"""Canonical RAG indexing results exchanged from chunking through persistence.

The immutable result owns source identity and transient diagnostics. Its chunks
own only retrieval content, Markdown citation spans, statement membership, and
(after embedding) vectors.
"""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import math
from typing import Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from app.core.config import get_settings
from app.rag.chunk_contracts import (
    RagStatementPartMembership,
    RagStatementPartMembershipPayload,
    require_non_blank_search_text,
    strict_nonnegative_int as _contract_strict_nonnegative_int,
    validate_statement_part_memberships,
)
from app.rag.chunking import contracts as rag_contracts


class RagChunkDraft(BaseModel):
    """Validated chunk payload before embeddings are attached."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    text: str
    search_text: str = Field(default="", validate_default=True)
    markdown_start_offset: int
    markdown_end_offset: int
    statement_part_memberships: tuple[RagStatementPartMembership, ...] = ()

    @field_validator("search_text")
    @classmethod
    def _validate_search_text(cls, value: object, info) -> str:
        return require_non_blank_search_text(
            value,
            chunk_id=info.data.get("chunk_id", "<unknown>"),
            owner=cls.__name__,
        )

    @field_validator("markdown_start_offset", "markdown_end_offset", mode="before")
    @classmethod
    def _validate_strict_nonnegative_offset(cls, value: object) -> object:
        return _strict_nonnegative_int(value)

    @field_validator("statement_part_memberships", mode="before")
    @classmethod
    def _validate_statement_part_memberships(cls, value: object) -> object:
        memberships = validate_statement_part_memberships(value)
        return memberships or ()

    @model_validator(mode="after")
    def _validate_chunk_span_ordering(self) -> Self:
        if self.markdown_start_offset >= self.markdown_end_offset:
            raise ValueError(
                "markdown_start_offset must be less than markdown_end_offset."
            )
        return self

    @classmethod
    def from_chunking_payload(cls, value: object) -> Self:
        """Admit one raw chunker payload into the canonical child contract."""

        return cls.model_validate(_canonical_chunk_payload(value))


class RagEmbeddedChunk(RagChunkDraft):
    """Persistable chunk payload with its embedding vector."""

    embedding: tuple[float, ...]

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


class RagIndexingResult(BaseModel):
    """Complete parent-owned chunking result before vector persistence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: UUID
    ocr_revision: int = Field(ge=0)
    chunker: rag_contracts.RagChunkerSnapshot
    statement_span_validation: rag_contracts.RagStatementSpanValidationSnapshot
    chunks: tuple[RagChunkDraft, ...]
    location_diagnostics: rag_contracts.RagLocationDiagnosticsSnapshot = Field(
        default_factory=rag_contracts.RagLocationDiagnosticsSnapshot.empty
    )

    @field_validator("ocr_revision", mode="before")
    @classmethod
    def _validate_strict_ocr_revision(cls, value: object) -> object:
        return _strict_nonnegative_int(value)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def with_embeddings(
        self,
        embeddings: Sequence[Sequence[float]],
        *,
        expected_dimensions: int,
    ) -> RagEmbeddedIndexingResult:
        embedded_chunks = rag_embedded_chunks_from_embeddings(
            chunks=self.chunks,
            embeddings=embeddings,
            expected_dimensions=expected_dimensions,
        )
        return RagEmbeddedIndexingResult.model_construct(
            document_id=self.document_id,
            ocr_revision=self.ocr_revision,
            chunker=self.chunker,
            statement_span_validation=self.statement_span_validation,
            chunks=embedded_chunks,
            location_diagnostics=self.location_diagnostics,
        )


class RagEmbeddedIndexingResult(RagIndexingResult):
    """Complete indexing result after every chunk has an embedding."""

    chunks: tuple[RagEmbeddedChunk, ...]


def rag_statement_part_memberships_to_payload(
    memberships: Iterable[RagStatementPartMembership],
) -> list[RagStatementPartMembershipPayload]:
    """Serialize canonical statement-part memberships for persistence."""

    return [membership.to_payload() for membership in memberships]


def _canonical_chunk_payload(value: object) -> object:
    if not isinstance(value, Mapping):
        return value
    return {
        "chunk_id": value.get("chunk_id"),
        "text": value.get("text"),
        "search_text": value.get("search_text"),
        "markdown_start_offset": value.get("markdown_start_offset"),
        "markdown_end_offset": value.get("markdown_end_offset"),
        "statement_part_memberships": value.get("statement_part_memberships"),
    }


def _strict_nonnegative_int(value: object) -> int:
    return _contract_strict_nonnegative_int(value)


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
