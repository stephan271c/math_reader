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
    BigInteger,
    text,
    Uuid,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.db.types import (
    NulStrippingString,
    NulStrippingStringList,
    NulStrippingText,
    embedding_vector_type,
)
from doc_processing.retrieval.search_normalization import normalize_search_query

if TYPE_CHECKING:
    from collections.abc import Sequence


EXTERNAL_SOURCE_CHUNK_BM25_INDEX_NAME = (
    "ix_external_source_chunks_search_text_english_bm25"
)
EXTERNAL_SOURCE_CHUNK_HNSW_INDEX_NAME = "ix_external_source_chunks_embedding_hnsw"


def _markdown_content_hash(context: Any) -> str:
    markdown = str(context.get_current_parameters().get("markdown", ""))
    return sha256(markdown.encode("utf-8")).hexdigest()


def _normalized_title(context: Any) -> str:
    title = str(context.get_current_parameters().get("title", ""))
    return " ".join(normalize_search_query(title.replace("_", " ")).split())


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


class ExternalSourceSetting(Base):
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


class ExternalSourceSyncState(Base):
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
        CheckConstraint(
            "ownership_kind IS NULL OR ownership_kind IN ('queued', 'running')",
            name="ck_external_source_sync_states_ownership_kind",
        ),
    )

    source: Mapped[str] = mapped_column(NulStrippingString(32), primary_key=True)
    upstream_commit: Mapped[str | None] = mapped_column(
        NulStrippingString(256), nullable=True
    )
    completed_index_fingerprint: Mapped[str | None] = mapped_column(
        NulStrippingString(256), nullable=True
    )
    reconciliation_incomplete: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    next_run_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_successful_check_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_attempt_started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    ownership_kind: Mapped[str | None] = mapped_column(
        NulStrippingString(16), nullable=True
    )
    admission_preference_version: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    lease_token: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_error_code: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )


class ExternalSourceDocument(UUIDPrimaryKeyMixin, Base):
    """Canonical source and complete readable projection for one source item."""

    __tablename__ = "external_source_documents"
    __table_args__ = (
        UniqueConstraint(
            "source", "source_key", name="uq_external_source_document_key"
        ),
        Index(
            "uq_external_source_nlab_canonical_url",
            "canonical_url",
            unique=True,
            postgresql_where=text("source = 'nlab'"),
            sqlite_where=text("source = 'nlab'"),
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
    title: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    normalized_title: Mapped[str] = mapped_column(
        NulStrippingText(), default=_normalized_title, nullable=False
    )
    canonical_url: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    markdown: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    content_hash: Mapped[str] = mapped_column(
        NulStrippingString(64), default=_markdown_content_hash, nullable=False
    )
    index_fingerprint: Mapped[str] = mapped_column(
        NulStrippingString(256), default="pending-backfill", nullable=False
    )

    sections: Mapped[list["ExternalSourceSection"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )
    chunks: Mapped[list["ExternalSourceSearchChunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )
    reference_edges: Mapped[list["ExternalSourceReferenceEdge"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )
    nlab_aliases: Mapped[list["ExternalSourceNlabAlias"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )
    catalog_identities: Mapped[list["ExternalSourceCatalogIdentity"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )
    resolution_dependencies: Mapped[list["ExternalSourceResolutionDependency"]] = (
        relationship(
            back_populates="document",
            cascade="all, delete-orphan",
            passive_deletes=True,
        )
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
        Index("ix_external_source_sections_tag_document", "tag", "document_id"),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("external_source_documents.id", ondelete="CASCADE"), nullable=False
    )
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
    tag: Mapped[str | None] = mapped_column(NulStrippingString(32), nullable=True)
    label: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    linked_section_keys: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )

    document: Mapped[ExternalSourceDocument] = relationship(back_populates="sections")

    @property
    def content(self) -> str:
        """Resolve canonical section text from its parent snapshot."""

        return self.document.markdown[self.start_offset : self.end_offset]


class ExternalSourceSearchChunk(UUIDPrimaryKeyMixin, Base):
    """Derived BM25 passage; never the authority for document structure."""

    __tablename__ = "external_source_search_chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "chunk_key", name="uq_external_source_chunk_key"
        ),
        CheckConstraint(
            "start_offset >= 0 AND end_offset > start_offset",
            name="ck_external_source_chunks_offsets",
        ),
        Index(
            EXTERNAL_SOURCE_CHUNK_BM25_INDEX_NAME,
            "search_text",
            postgresql_using="bm25",
            postgresql_with={"text_config": "'english'"},
        ),
        Index(
            EXTERNAL_SOURCE_CHUNK_HNSW_INDEX_NAME,
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_ip_ops"},
        ),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("external_source_documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_key: Mapped[str] = mapped_column(NulStrippingString(1024), nullable=False)
    represented_section_keys: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )
    kind: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    heading_path: Mapped[list[str]] = mapped_column(
        NulStrippingStringList(), nullable=False
    )
    model_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    display_markdown: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    search_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    # Every background-indexed chunk carries the vector of its persisted model text.
    embedding: Mapped[object | None] = mapped_column(
        embedding_vector_type(), nullable=True
    )

    document: Mapped[ExternalSourceDocument] = relationship(back_populates="chunks")

    @property
    def canonical_text(self) -> str:
        """Resolve canonical chunk text from its parent snapshot."""

        return self.document.markdown[self.start_offset : self.end_offset]


class ExternalSourceReferenceEdge(UUIDPrimaryKeyMixin, Base):
    """Compact fetchable edge from one snapshot to another source identity."""

    __tablename__ = "external_source_reference_edges"
    __table_args__ = (
        Index(
            "uq_external_source_reference_edge_page",
            "document_id",
            "target_source",
            "target_source_key",
            unique=True,
            postgresql_where=text("target_section_key IS NULL"),
        ),
        Index(
            "uq_external_source_reference_edge_section",
            "document_id",
            "target_source",
            "target_source_key",
            "target_section_key",
            unique=True,
            postgresql_where=text("target_section_key IS NOT NULL"),
        ),
        Index("ix_external_source_reference_edges_document", "document_id"),
        Index(
            "ix_external_source_reference_edges_target",
            "target_source",
            "target_source_key",
        ),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("external_source_documents.id", ondelete="CASCADE"), nullable=False
    )
    target_source: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    target_source_key: Mapped[str] = mapped_column(
        NulStrippingString(1024), nullable=False
    )
    target_section_key: Mapped[str | None] = mapped_column(
        NulStrippingString(1024), nullable=True
    )

    document: Mapped[ExternalSourceDocument] = relationship(
        back_populates="reference_edges"
    )


class ExternalSourceNlabAlias(UUIDPrimaryKeyMixin, Base):
    """Compact nLab alias identity projected to its target page snapshot."""

    __tablename__ = "external_source_nlab_aliases"
    __table_args__ = (
        UniqueConstraint("document_id", "alias", name="uq_external_source_nlab_alias"),
        Index("ix_external_source_nlab_aliases_alias", "alias"),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("external_source_documents.id", ondelete="CASCADE"), nullable=False
    )
    alias: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)

    document: Mapped[ExternalSourceDocument] = relationship(
        back_populates="nlab_aliases"
    )


class ExternalSourceCatalogIdentity(UUIDPrimaryKeyMixin, Base):
    """Compact resolver candidate contributed by one admitted document."""

    __tablename__ = "external_source_catalog_identities"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "target_source",
            "lookup_kind",
            "scope_source_key",
            "lookup_hash",
            "target_source_key",
            "target_section_key",
            name="uq_external_source_catalog_identity",
        ),
        Index(
            "ix_external_source_catalog_identity_lookup",
            "target_source",
            "lookup_kind",
            "scope_source_key",
            "lookup_hash",
        ),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("external_source_documents.id", ondelete="CASCADE"), nullable=False
    )
    target_source: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    lookup_kind: Mapped[str] = mapped_column(NulStrippingString(16), nullable=False)
    lookup_identity: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    lookup_hash: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    scope_source_key: Mapped[str] = mapped_column(
        NulStrippingString(1024), default="", nullable=False
    )
    target_source_key: Mapped[str] = mapped_column(
        NulStrippingString(1024), nullable=False
    )
    target_title: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    target_section_key: Mapped[str] = mapped_column(
        NulStrippingString(1024), default="", nullable=False
    )

    document: Mapped[ExternalSourceDocument] = relationship(
        back_populates="catalog_identities"
    )


class ExternalSourceResolutionDependency(UUIDPrimaryKeyMixin, Base):
    """One catalog lookup whose candidates can change a document projection."""

    __tablename__ = "external_source_resolution_dependencies"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "target_source",
            "lookup_kind",
            "scope_source_key",
            "lookup_hash",
            name="uq_external_source_resolution_dependency",
        ),
        Index(
            "ix_external_source_resolution_dependency_lookup",
            "target_source",
            "lookup_kind",
            "scope_source_key",
            "lookup_hash",
        ),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("external_source_documents.id", ondelete="CASCADE"), nullable=False
    )
    target_source: Mapped[str] = mapped_column(NulStrippingString(32), nullable=False)
    lookup_kind: Mapped[str] = mapped_column(NulStrippingString(16), nullable=False)
    lookup_identity: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    lookup_hash: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    scope_source_key: Mapped[str] = mapped_column(
        NulStrippingString(1024), default="", nullable=False
    )

    document: Mapped[ExternalSourceDocument] = relationship(
        back_populates="resolution_dependencies"
    )


class ExternalSourceProjectionStale(Base):
    """Coalesced logical-key invalidation independent of replace cascades."""

    __tablename__ = "external_source_projection_stale"

    owner_source: Mapped[str] = mapped_column(NulStrippingString(32), primary_key=True)
    owner_source_key: Mapped[str] = mapped_column(
        NulStrippingString(1024), primary_key=True
    )
    generation: Mapped[int] = mapped_column(BigInteger, nullable=False)


class ExternalSourceProjectionGeneration(Base):
    """Singleton allocator for race-safe projection invalidation generations."""

    __tablename__ = "external_source_projection_generations"
    __table_args__ = (
        CheckConstraint("id = 1", name="ck_external_source_projection_generation_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    generation: Mapped[int] = mapped_column(BigInteger, nullable=False)


def normalize_external_sources(
    sources: "Sequence[ExternalSource | str] | None",
) -> tuple[ExternalSource, ...]:
    """Validate and de-duplicate a caller's ordered source selection."""

    values = sources or tuple(ExternalSource)
    return tuple(dict.fromkeys(ExternalSource(value) for value in values))
