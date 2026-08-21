"""Persistence models for mutable external-source corpora."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from hashlib import sha256
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Uuid,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import (
    NulStrippingString,
    NulStrippingStringList,
    NulStrippingText,
    NulStrippingJSON,
    embedding_vector_type,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


EXTERNAL_SOURCE_CHUNK_BM25_INDEX_NAME = (
    "ix_external_source_chunks_search_text_english_bm25"
)
EXTERNAL_SOURCE_CHUNK_HNSW_INDEX_NAME = "ix_external_source_chunks_embedding_hnsw"


def _legacy_content_hash(context: Any) -> str:
    raw_source = str(context.get_current_parameters().get("raw_source", ""))
    return sha256(raw_source.encode("utf-8")).hexdigest()


class ExternalSource(StrEnum):
    """Supported locally synchronized external sources."""

    NLAB = "nlab"
    STACKS = "stacks"
    WIKIPEDIA = "wikipedia"


class ExternalSourcePreferenceSource(StrEnum):
    """Every source whose agent access is controlled by a durable preference."""

    NLAB = "nlab"
    STACKS = "stacks"
    ARXIV = "arxiv"
    WIKIPEDIA = "wikipedia"


class ExternalSourceSetting(TimestampMixin, Base):
    """One authoritative, versioned access preference for an external source."""

    __tablename__ = "external_source_settings"
    __table_args__ = (
        CheckConstraint(
            "source IN ('nlab', 'stacks', 'arxiv', 'wikipedia')",
            name="ck_external_source_settings_source",
        ),
        CheckConstraint(
            "preference_version >= 1",
            name="ck_external_source_settings_version",
        ),
    )

    source: Mapped[str] = mapped_column(NulStrippingString(32), primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False)
    preference_version: Mapped[int] = mapped_column(Integer, nullable=False)


class ExternalSourceSyncState(TimestampMixin, Base):
    """The last upstream commit completely reflected in one mutable corpus."""

    __tablename__ = "external_source_sync_states"
    __table_args__ = (
        CheckConstraint(
            "source IN ('nlab', 'stacks', 'wikipedia')",
            name="ck_external_source_sync_states_source",
        ),
        CheckConstraint(
            "(lease_token IS NULL) = (lease_expires_at IS NULL)",
            name="ck_external_source_sync_states_lease_pair",
        ),
    )

    source: Mapped[str] = mapped_column(NulStrippingString(32), primary_key=True)
    upstream_commit: Mapped[str | None] = mapped_column(
        NulStrippingString(256), nullable=True
    )
    last_synced_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_attempt_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    next_run_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    status: Mapped[str] = mapped_column(
        NulStrippingString(32), default="idle", nullable=False
    )
    lease_token: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_error_code: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )


class ExternalSourceDocument(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Canonical source and complete readable projection for one source item."""

    __tablename__ = "external_source_documents"
    __table_args__ = (
        UniqueConstraint(
            "source", "source_key", name="uq_external_source_document_key"
        ),
        UniqueConstraint(
            "source", "public_id", name="uq_external_source_document_public_id"
        ),
        Index(
            "ix_external_source_documents_source_normalized_title",
            "source",
            "normalized_title",
        ),
        CheckConstraint(
            "source IN ('nlab', 'stacks', 'wikipedia')",
            name="ck_external_source_documents_source",
        ),
    )

    source: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    source_key: Mapped[str] = mapped_column(NulStrippingString(1024), nullable=False)
    public_id: Mapped[str] = mapped_column(NulStrippingString(43), nullable=False)
    title: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    normalized_title: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    canonical_url: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    raw_source: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    markdown: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    content_hash: Mapped[str] = mapped_column(
        NulStrippingString(64), default=_legacy_content_hash, nullable=False
    )
    upstream_revision: Mapped[str | None] = mapped_column(
        NulStrippingString(256), nullable=True
    )
    parser_version: Mapped[str] = mapped_column(
        NulStrippingString(64), default="legacy-v1", nullable=False
    )
    chunker_version: Mapped[str] = mapped_column(
        NulStrippingString(64), default="legacy-v1", nullable=False
    )
    embedding_fingerprint: Mapped[str] = mapped_column(
        NulStrippingString(256), default="pending-backfill", nullable=False
    )

    sections: Mapped[list["ExternalSourceSection"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )
    chunks: Mapped[list["ExternalSourceSearchChunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )
    link_occurrences: Mapped[list["ExternalSourceLinkOccurrence"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class ExternalSourceSection(UUIDPrimaryKeyMixin, Base):
    """Authoritative structural unit with exact offsets into document Markdown."""

    __tablename__ = "external_source_sections"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "section_key", name="uq_external_source_section_key"
        ),
        CheckConstraint(
            "start_offset >= 0 AND end_offset >= start_offset",
            name="ck_external_source_sections_offsets",
        ),
        Index("ix_external_source_sections_source_tag", "source", "tag"),
        CheckConstraint(
            "source IN ('nlab', 'stacks', 'wikipedia')",
            name="ck_external_source_sections_source",
        ),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("external_source_documents.id", ondelete="CASCADE"), nullable=False
    )
    source: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    section_key: Mapped[str] = mapped_column(NulStrippingString(1024), nullable=False)
    kind: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    title: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    heading_path: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )
    parent_key: Mapped[str | None] = mapped_column(
        NulStrippingString(1024), nullable=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    tag: Mapped[str | None] = mapped_column(NulStrippingString(32), nullable=True)
    label: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    linked_section_keys: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )

    document: Mapped[ExternalSourceDocument] = relationship(back_populates="sections")


class ExternalSourceSearchChunk(UUIDPrimaryKeyMixin, Base):
    """Derived BM25 passage; never the authority for document structure."""

    __tablename__ = "external_source_search_chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "chunk_key", name="uq_external_source_chunk_key"
        ),
        Index("ix_external_source_chunks_source", "source"),
        CheckConstraint(
            "source IN ('nlab', 'stacks', 'wikipedia')",
            name="ck_external_source_chunks_source",
        ),
        Index(
            EXTERNAL_SOURCE_CHUNK_BM25_INDEX_NAME,
            "search_text",
            postgresql_using="bm25",
            postgresql_with={"text_config": "'english'"},
        ).ddl_if(dialect="postgresql"),
        Index(
            EXTERNAL_SOURCE_CHUNK_HNSW_INDEX_NAME,
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_ip_ops"},
        ).ddl_if(dialect="postgresql"),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("external_source_documents.id", ondelete="CASCADE"), nullable=False
    )
    source: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    chunk_key: Mapped[str] = mapped_column(NulStrippingString(1024), nullable=False)
    represented_section_keys: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )
    kind: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    heading_path: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )
    canonical_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    model_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    search_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    references_json: Mapped[list[dict[str, str]]] = mapped_column(
        NulStrippingJSON(), nullable=False
    )
    is_oversized: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    diagnostics: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )
    # Every background-indexed chunk carries the vector of its persisted model text.
    embedding: Mapped[object | None] = mapped_column(
        embedding_vector_type(), nullable=True
    )

    document: Mapped[ExternalSourceDocument] = relationship(back_populates="chunks")


class ExternalSourceLinkOccurrence(UUIDPrimaryKeyMixin, Base):
    """Persisted forward edge and its exact parser-owned source occurrence."""

    __tablename__ = "external_source_link_occurrences"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "ordinal", name="uq_external_source_link_occurrence_order"
        ),
        CheckConstraint(
            "start_offset >= 0 AND end_offset > start_offset",
            name="ck_external_source_link_occurrence_offsets",
        ),
        Index(
            "ix_external_source_link_occurrences_target",
            "target_source",
            "target_source_key",
            "target_section_key",
        ),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("external_source_documents.id", ondelete="CASCADE"), nullable=False
    )
    source: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    syntax: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    relation: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    raw_target: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    display_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    fragment: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    resolution_status: Mapped[str] = mapped_column(
        NulStrippingString(32), nullable=False
    )
    target_source: Mapped[str | None] = mapped_column(
        NulStrippingString(32), nullable=True
    )
    target_title: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    target_source_key: Mapped[str | None] = mapped_column(
        NulStrippingString(1024), nullable=True
    )
    target_section_key: Mapped[str | None] = mapped_column(
        NulStrippingString(1024), nullable=True
    )
    source_chunk_keys: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )

    document: Mapped[ExternalSourceDocument] = relationship(
        back_populates="link_occurrences"
    )


def normalize_external_sources(
    sources: "Sequence[ExternalSource | str] | None",
) -> tuple[ExternalSource, ...]:
    """Validate and de-duplicate a caller's ordered source selection."""

    values = sources or tuple(ExternalSource)
    return tuple(dict.fromkeys(ExternalSource(value) for value in values))
