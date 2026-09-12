"""ORM models for document identity, artifacts, alignment, and selection provenance.

These tables persist state shared by upload, OCR, selection resolution, RAG, and
chat. JSON columns stay close to the serialized boundary shapes they cache.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.db.types import (
    NulStrippingJSON,
    NulStrippingString,
    NulStrippingText,
)
from app.documents.enums import (
    DocumentChatAnchorSource,
    DocumentStatus,
    MetadataTaskStatus,
    RAGIndexingState,
    StatementExtractionProtocolProvenance,
)
from app.documents.progress import DocumentProcessingProgress
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload
from doc_processing.layout.artifacts.pdf_line_index import PdfLineIndexPayload

if TYPE_CHECKING:
    from app.projects.models import ProjectDocument
    from app.rag.models import DocumentChunk
    from app.statement_index.models import DocumentStatement


def statement_extraction_lease_is_active(
    *,
    status: DocumentStatus,
    celery_task_id: str | None,
    expires_at: datetime | None,
) -> bool:
    """Interpret persisted lease timestamps consistently across DB drivers."""

    if expires_at is not None and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    return (
        status == DocumentStatus.statements_pending
        and celery_task_id is not None
        and expires_at is not None
        and expires_at > datetime.now(UTC)
    )


def metadata_task_status_for_read(
    status: MetadataTaskStatus | None, expires_at: datetime | None
) -> MetadataTaskStatus | None:
    """Expose expired metadata ownership as retryable without mutating the task."""
    if status not in {"pending", "running"}:
        return status
    if expires_at is not None and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    if expires_at is None or expires_at <= datetime.now(UTC):
        return "failed"
    return status


class Document(UUIDPrimaryKeyMixin, Base):
    """Document identity and pipeline state.

    Large artifact bytes and OCR output live in the one-to-one
    ``DocumentArtifact`` row.
    """

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("id", "original_filename", name="uq_documents_id_filename"),
        Index("ix_documents_status", "status"),
        Index(
            "ix_documents_identity_simple_fts_gin",
            text(
                "to_tsvector('simple'::regconfig, regexp_replace(lower(((title::text || ' '::text) || original_filename::text) COLLATE \"default\"), '[^[:alnum:]]+'::text, ' '::text, 'g'::text))"
            ),
            postgresql_using="gin",
        ),
        Index(
            "ix_documents_filename_lower",
            text('lower(original_filename::text COLLATE "default")'),
        ),
        CheckConstraint(
            "(statement_extraction_task_id IS NULL) = "
            "(statement_extraction_lease_expires_at IS NULL)",
            name="ck_documents_statement_extraction_lease_pair",
        ),
        CheckConstraint(
            "statement_extraction_protocol IN "
            "('chat_completions', 'responses', 'mixed')",
            name="ck_documents_statement_extraction_protocol",
        ),
    )

    title: Mapped[str] = mapped_column(NulStrippingString(255), nullable=False)
    title_origin: Mapped[str] = mapped_column(
        NulStrippingString(16), default="user", server_default="user", nullable=False
    )
    search_metadata: Mapped["DocumentSearchMetadata | None"] = relationship(
        cascade="all, delete-orphan", uselist=False, passive_deletes=True
    )
    original_filename: Mapped[str] = mapped_column(
        NulStrippingString(255, collation="C"), nullable=False
    )
    media_type: Mapped[str] = mapped_column(
        NulStrippingString(255),
        nullable=False,
        default="application/pdf",
        server_default="application/pdf",
    )
    # Durable identity for one all-or-nothing processing lineage. Worker attempt
    # IDs and stage-specific ownership tokens are subordinate to this boundary.
    pipeline_generation_id: Mapped[UUID] = mapped_column(
        Uuid, default=uuid4, nullable=False
    )
    status: Mapped[DocumentStatus] = mapped_column(
        Enum(DocumentStatus, native_enum=False, length=32),
        default=DocumentStatus.uploaded,
        nullable=False,
    )
    processing_progress_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    # Statement extraction has a short renewable execution lease. The durable
    # statements_pending status alone cannot distinguish live work from an
    # interrupted task that the user should be allowed to resume.
    statement_extraction_task_id: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    statement_extraction_lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    # Secret-free queue admission retained only while statement work is pending.
    # Interrupted publication repair must reuse this exact symbolic model choice
    # instead of resolving a newer task default.
    statement_extraction_config_reference_json: Mapped[dict[str, Any] | None] = (
        mapped_column(NulStrippingJSON(), nullable=True)
    )
    # Final, generation-owned provenance projected from all completed chunk
    # results before their temporary checkpoints are removed.
    statement_extraction_protocol: Mapped[
        StatementExtractionProtocolProvenance | None
    ] = mapped_column(
        Enum(
            StatementExtractionProtocolProvenance,
            native_enum=False,
            length=32,
        ),
        nullable=True,
    )
    # A run token plus pipeline generation fences resumable embedding writes.
    rag_indexing_state: Mapped[RAGIndexingState | None] = mapped_column(
        Enum(RAGIndexingState, native_enum=False), nullable=True
    )
    rag_indexing_run_token: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    rag_embedding_plan_key: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )

    @property
    def processing_progress(self) -> DocumentProcessingProgress | None:
        """Validate optional persisted progress JSON before API serialization."""

        if self.processing_progress_json is None:
            return None
        return DocumentProcessingProgress.model_validate(self.processing_progress_json)

    @property
    def statement_extraction_active(self) -> bool:
        """Whether a current statement task owns an unexpired execution lease."""

        return statement_extraction_lease_is_active(
            status=self.status,
            celery_task_id=self.statement_extraction_task_id,
            expires_at=self.statement_extraction_lease_expires_at,
        )

    artifact: Mapped["DocumentArtifact | None"] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        uselist=False,
    )
    alignment_pages: Mapped[list["DocumentAlignmentPage"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )
    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )
    statements: Mapped[list["DocumentStatement"]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )
    statement_extraction_parts: Mapped[
        list["DocumentStatementExtractionCheckpoint"]
    ] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
    )
    project_links: Mapped[list["ProjectDocument"]] = relationship(
        back_populates="document"
    )


class DocumentSearchMetadata(Base):
    """Current OCR-owned identification terms and independent task provenance."""

    __tablename__ = "document_search_metadata"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'succeeded', 'failed')",
            name="ck_document_search_metadata_status",
        ),
        Index(
            "ix_document_search_metadata_simple_fts_gin",
            text(
                "to_tsvector('simple'::regconfig, regexp_replace(lower((((COALESCE(extracted_title, ''::character varying)::text || ' '::text) || key_terms::text) || ' '::text) || concepts::text), '[^[:alnum:]]+'::text, ' '::text, 'g'::text))"
            ),
            postgresql_using="gin",
        ),
    )
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    status: Mapped[MetadataTaskStatus] = mapped_column(
        NulStrippingString(16), nullable=False, default="pending"
    )
    source_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    source_generation_id: Mapped[UUID] = mapped_column(Uuid, nullable=False)
    attempt_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    extracted_title: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    key_terms: Mapped[list[str]] = mapped_column(
        NulStrippingJSON(), nullable=False, default=list
    )
    concepts: Mapped[list[str]] = mapped_column(
        NulStrippingJSON(), nullable=False, default=list
    )
    provenance: Mapped[dict[str, Any]] = mapped_column(
        NulStrippingJSON(), nullable=False, default=dict
    )
    error: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(UTC),
        onupdate=lambda: datetime.now(UTC),
    )


class DocumentArtifact(Base):
    """One-to-one artifact row for PDFs, OCR outputs, and annotations."""

    __tablename__ = "document_artifacts"

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    source_pdf: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    annotations_json: Mapped[dict[str, Any]] = mapped_column(
        NulStrippingJSON(),
        default=lambda: {
            "version": 1,
            "annotations": [],
            "deleted_annotation_ids": [],
        },
        nullable=False,
    )
    ocr_markdown: Mapped[str | None] = mapped_column(Text(), nullable=True)
    # JSON text preserves the exact provider strings, including escaped NULs
    # which PostgreSQL JSONB cannot represent. Normal document reads omit it.
    ocr_raw_result: Mapped[str | None] = mapped_column(
        Text(), nullable=True, deferred=True
    )
    ocr_blocks_json: Mapped[OcrBlocksPayload | None] = mapped_column(
        JSONB(), nullable=True
    )
    pdf_line_index_json: Mapped[PdfLineIndexPayload | None] = mapped_column(
        JSONB(), nullable=True
    )
    pdf_line_index_version: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    ocr_revision: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    annotation_revision: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    document: Mapped["Document"] = relationship(back_populates="artifact")


class DocumentStatementExtractionCheckpoint(Base):
    """Temporary generation-owned result for one paid extraction chunk.

    Raw paid responses are stored before validation. Successful normalization
    adds a ``NormalizedExtractionPayload``; raw-only rows cannot resume. These
    rows expire or are discarded after successful publication. They are not final
    app-valid statement-index payloads; app validation happens downstream only
    after all chunks are collected, enriched, and reference-resolved.
    """

    __tablename__ = "document_statement_extraction_parts"
    __table_args__ = (
        Index("ix_document_statement_extraction_parts_expiry", "expires_at"),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    pipeline_generation_id: Mapped[UUID] = mapped_column(
        Uuid,
        primary_key=True,
    )
    chunk_id: Mapped[str] = mapped_column(
        NulStrippingString(64),
        primary_key=True,
    )
    input_fingerprint: Mapped[str] = mapped_column(
        NulStrippingString(64), nullable=False
    )
    normalized_result_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    # JSON encoded as text preserves invalid provider escapes and escaped NULs.
    # Keep paid attempts even when no normalized result can be checkpointed.
    raw_responses: Mapped[str | None] = mapped_column(Text(), nullable=True)
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    document: Mapped["Document"] = relationship(
        back_populates="statement_extraction_parts"
    )


class DocumentTexSourceCheckpoint(Base):
    """Temporary generation-owned arXiv/TeX source input for statement work."""

    __tablename__ = "document_tex_source_checkpoints"
    __table_args__ = (Index("ix_document_tex_source_checkpoints_expiry", "expires_at"),)

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    pipeline_generation_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    source_archive: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    source_magic_type: Mapped[str] = mapped_column(
        NulStrippingString(32), nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )


class DocumentAlignmentPage(Base):
    """Persisted per-page alignment shard used by selection resolution.

    ``alignment_json`` is a stable shard payload; the pipeline generation owns
    the OCR/PDF inputs used to build it.
    """

    __tablename__ = "document_alignment_pages"

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    page_index: Mapped[int] = mapped_column(Integer, primary_key=True)
    alignment_version: Mapped[int] = mapped_column(Integer, nullable=False)
    pipeline_generation_id: Mapped[UUID] = mapped_column(Uuid, nullable=False)
    ocr_revision: Mapped[int] = mapped_column(Integer, nullable=False)
    alignment_build_id: Mapped[UUID] = mapped_column(
        Uuid, nullable=False, default=uuid4
    )
    alignment_json: Mapped[dict[str, Any]] = mapped_column(
        NulStrippingJSON(),
        nullable=False,
    )

    document: Mapped["Document"] = relationship(back_populates="alignment_pages")


class DocumentChatAnchor(UUIDPrimaryKeyMixin, Base):
    """Stored chat-to-document selection provenance.

    Submitted-selection rows are projection-only geometry. Stable thread anchors
    may additionally retain a short product preview.
    """

    __tablename__ = "document_chat_anchors"
    __table_args__ = (
        Index("ix_document_chat_anchors_document_id", "document_id"),
        Index("ix_document_chat_anchors_thread_id", "thread_id"),
        Index(
            "uq_document_chat_anchors_thread_anchor",
            "thread_id",
            unique=True,
            postgresql_where=text("source = 'thread_anchor'"),
        ),
        Index(
            "ix_document_chat_anchors_thread_document_submitted",
            "thread_id",
            "document_id",
            "id",
            postgresql_where=text(
                "source = 'submitted_selection' AND message_id IS NOT NULL"
            ),
        ),
        Index(
            "ix_document_chat_anchors_document_thread_anchor",
            "document_id",
            "id",
            postgresql_where=text("source = 'thread_anchor'"),
        ),
        Index(
            "uq_document_chat_anchors_submitted_selection_message_index",
            "thread_id",
            "message_id",
            "selection_index",
            unique=True,
            postgresql_where=text(
                "source = 'submitted_selection' AND message_id IS NOT NULL"
            ),
        ),
        CheckConstraint(
            "selection_index IS NULL OR selection_index >= 0",
            name="ck_document_chat_anchors_selection_index_nonnegative",
        ),
        CheckConstraint(
            "source != 'manual' OR selection_index IS NULL",
            name="ck_document_chat_anchors_manual_selection_index_null",
        ),
        CheckConstraint(
            "source != 'thread_anchor' OR selection_index IS NULL",
            name="ck_document_chat_anchors_thread_anchor_selection_index_null",
        ),
        CheckConstraint(
            "source != 'submitted_selection' "
            "OR (message_id IS NOT NULL AND selection_index IS NOT NULL)",
            name="ck_document_chat_anchors_linked_submitted_selection_index",
        ),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
    )
    thread_id: Mapped[UUID] = mapped_column(
        ForeignKey("chat_threads.id", ondelete="CASCADE"),
        nullable=False,
    )
    message_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("chat_messages.id", ondelete="CASCADE"),
        nullable=True,
    )
    selection_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source: Mapped[DocumentChatAnchorSource] = mapped_column(
        Enum(DocumentChatAnchorSource, native_enum=False, length=32),
        default=DocumentChatAnchorSource.manual,
        nullable=False,
    )
    selected_text: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    pages_json: Mapped[list[dict[str, Any]]] = mapped_column(
        NulStrippingJSON(), nullable=False
    )
