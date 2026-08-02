"""ORM models for document identity, artifacts, alignment, and selection provenance.

These tables persist state shared by upload, OCR, selection resolution, RAG, and
chat. JSON columns stay close to the serialized boundary shapes they cache.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Enum,
    ForeignKey,
    Index,
    Integer,
    JSON,
    LargeBinary,
    Text,
    DateTime,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import (
    NulStrippingJSON,
    NulStrippingString,
    NulStrippingText,
)
from app.documents.enums import (
    DocumentChatAnchorSource,
    DocumentStatus,
    RAGIndexingState,
)
from app.documents.progress import DocumentProcessingProgress
from doc_processing.extraction.contracts import NormalizedExtractionPayload
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload
from doc_processing.layout.artifacts.pdf_line_index import PdfLineIndexPayload

if TYPE_CHECKING:
    from app.projects.models import ProjectDocument
    from app.rag.models import DocumentChunk
    from app.statement_index.models import DocumentStatement


class Document(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Document identity and pipeline state.

    Large artifact bytes, OCR output, and source hashes live in the one-to-one
    ``DocumentArtifact`` row.
    """

    __tablename__ = "documents"
    __table_args__ = (
        Index("ix_documents_status", "status"),
        Index("ix_documents_checksum_sha256", "checksum_sha256"),
    )

    title: Mapped[str] = mapped_column(NulStrippingString(255), nullable=False)
    original_filename: Mapped[str] = mapped_column(
        NulStrippingString(255), nullable=False
    )
    file_size: Mapped[int] = mapped_column(Integer, nullable=False)
    # SHA-256 of the immutable original upload. Display/annotation copies must
    # not update this value because OCR/RAG provenance and duplicate detection
    # are tied to the original bytes only.
    checksum_sha256: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    # Durable identity for one all-or-nothing processing lineage. Worker attempt
    # IDs and stage-specific ownership tokens are subordinate to this boundary.
    pipeline_generation_id: Mapped[UUID] = mapped_column(
        Uuid, default=uuid4, nullable=False
    )
    # Deployments upgrading from pre-generation workers may still receive tasks
    # that lack the generation header. Only the migration-backfilled generation
    # accepts those deliveries; a fresh generation permanently closes the seam.
    accepts_legacy_pipeline_tasks: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    status: Mapped[DocumentStatus] = mapped_column(
        Enum(DocumentStatus, native_enum=False),
        default=DocumentStatus.uploaded,
        nullable=False,
    )
    processing_progress_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    # RAG execution is fenced independently from the overloaded public status.
    # The token identifies one admission for one OCR source generation; only its
    # active owner may checkpoint or publish a terminal result.
    rag_indexing_state: Mapped[RAGIndexingState | None] = mapped_column(
        Enum(RAGIndexingState, native_enum=False), nullable=True
    )
    rag_indexing_run_token: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    rag_indexing_owner_task_id: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    rag_indexing_celery_task_id: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    rag_indexing_dispatch_token: Mapped[UUID | None] = mapped_column(
        Uuid, nullable=True
    )
    rag_indexing_request_id: Mapped[str | None] = mapped_column(
        NulStrippingString(255), nullable=True
    )
    rag_indexing_source_ocr_markdown_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    rag_indexing_source_ocr_blocks_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    rag_indexing_source_pdf_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    rag_indexing_plan_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    rag_indexing_lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    @property
    def processing_progress(self) -> DocumentProcessingProgress | None:
        """Validate optional persisted progress JSON before API serialization."""

        if self.processing_progress_json is None:
            return None
        return DocumentProcessingProgress.model_validate(self.processing_progress_json)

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
    statement_extraction_parts: Mapped[list["DocumentStatementExtractionPart"]] = (
        relationship(
            back_populates="document",
            cascade="all, delete-orphan",
        )
    )
    project_links: Mapped[list["ProjectDocument"]] = relationship(
        back_populates="document"
    )


class DocumentArtifact(TimestampMixin, Base):
    """One-to-one artifact row for PDFs, OCR outputs, source hashes, and RAG data."""

    __tablename__ = "document_artifacts"

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    source_pdf: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    annotated_pdf: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    annotated_pdf_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    # Provider adapters admit these values before hashing. These two columns must
    # not apply another bind-time transformation that would invalidate the hashes.
    ocr_markdown: Mapped[str | None] = mapped_column(Text(), nullable=True)
    ocr_markdown_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    ocr_blocks_json: Mapped[OcrBlocksPayload | None] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=True,
    )
    ocr_blocks_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    source_pdf_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    pdf_line_index_json: Mapped[PdfLineIndexPayload | None] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=True,
    )
    pdf_line_index_version: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )
    pdf_line_index_source_pdf_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64),
        nullable=True,
    )
    rag_manifest_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    annotation_revision: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    document: Mapped["Document"] = relationship(back_populates="artifact")


class DocumentStatementExtractionPart(TimestampMixin, Base):
    """Stage-specific cache row for one normalized LLM extraction chunk.

    These rows store the per-chunk ``NormalizedExtractionPayload`` produced
    immediately after LLM completion normalization. They are not final
    app-valid statement-index payloads; app validation happens downstream only
    after all chunks are collected, enriched, and reference-resolved.
    """

    __tablename__ = "document_statement_extraction_parts"
    __table_args__ = (
        Index(
            "ix_document_statement_extraction_parts_document_run",
            "document_id",
            "run_key",
        ),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    run_key: Mapped[str] = mapped_column(
        NulStrippingString(64),
        primary_key=True,
    )
    chunk_id: Mapped[str] = mapped_column(
        NulStrippingString(64),
        primary_key=True,
    )
    source_start: Mapped[int] = mapped_column(Integer, nullable=False)
    source_end: Mapped[int] = mapped_column(Integer, nullable=False)
    source_text_sha256: Mapped[str] = mapped_column(
        NulStrippingString(64),
        nullable=False,
    )
    payload_json: Mapped[NormalizedExtractionPayload] = mapped_column(
        NulStrippingJSON(),
        nullable=False,
    )

    document: Mapped["Document"] = relationship(
        back_populates="statement_extraction_parts"
    )


class DocumentAlignmentPage(TimestampMixin, Base):
    """Persisted per-page alignment shard used by selection resolution.

    ``alignment_json`` is a stable shard payload; source hashes identify the
    OCR/PDF inputs used to build it.
    """

    __tablename__ = "document_alignment_pages"

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    page_index: Mapped[int] = mapped_column(Integer, primary_key=True)
    alignment_version: Mapped[int] = mapped_column(Integer, nullable=False)
    source_ocr_markdown_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    source_ocr_blocks_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    source_pdf_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    pdf_line_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    mapped_line_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    markdown_start_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    markdown_end_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    markdown_start_line: Mapped[int | None] = mapped_column(Integer, nullable=True)
    markdown_end_line: Mapped[int | None] = mapped_column(Integer, nullable=True)
    confidence: Mapped[str | None] = mapped_column(
        NulStrippingString(32), nullable=True
    )
    alignment_json: Mapped[dict[str, Any]] = mapped_column(
        NulStrippingJSON(),
        nullable=False,
    )

    document: Mapped["Document"] = relationship(back_populates="alignment_pages")


class DocumentChatAnchor(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Stored chat-to-document selection provenance.

    ``pages_json`` and ``source_offsets_json`` keep API selection shapes so an
    anchor can be rehydrated without rerunning selection resolution.
    """

    __tablename__ = "document_chat_anchors"
    __table_args__ = (
        Index("ix_document_chat_anchors_document_id", "document_id"),
        Index("ix_document_chat_anchors_thread_id", "thread_id"),
        Index(
            "uq_document_chat_anchors_submitted_selection_message_index",
            "thread_id",
            "message_id",
            "selection_index",
            unique=True,
            sqlite_where=text(
                "source = 'submitted_selection' AND message_id IS NOT NULL"
            ),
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
            "source != 'submitted_selection' "
            "OR message_id IS NULL "
            "OR selection_index IS NOT NULL",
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
        ForeignKey("chat_messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    selection_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source: Mapped[DocumentChatAnchorSource] = mapped_column(
        Enum(DocumentChatAnchorSource, native_enum=False),
        default=DocumentChatAnchorSource.manual,
        nullable=False,
    )
    selected_text: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    pages_json: Mapped[list[dict[str, Any]]] = mapped_column(
        NulStrippingJSON(), nullable=False
    )
    source_offsets_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
    sentence_indices_json: Mapped[list[int] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
