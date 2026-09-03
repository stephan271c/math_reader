"""Persisted product identity for imported arXiv documents."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index
from sqlalchemy.orm import Mapped, mapped_column, validates

from app.db.base import Base
from app.db.types import NulStrippingString, NulStrippingText
from doc_processing.arxiv import ArxivIdentifier, normalize_arxiv_identifier


class ArxivDocumentSource(Base):
    """One-to-one exact-version arXiv identity for a project document.

    URLs and decomposed identifier parts are deterministic projections and are
    intentionally exposed only as Python properties, not persisted columns.
    """

    __tablename__ = "arxiv_document_sources"

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    arxiv_id: Mapped[str] = mapped_column(NulStrippingString(72), nullable=False)

    @validates("arxiv_id")
    def _validate_exact_arxiv_id(self, _key: str, value: str) -> str:
        identifier = normalize_arxiv_identifier(value)
        if identifier.requested_version is None:
            raise ValueError("Persisted arXiv identity requires an exact version.")
        return identifier.requested_id

    @property
    def identifier(self) -> ArxivIdentifier:
        identifier = normalize_arxiv_identifier(self.arxiv_id)
        if identifier.requested_version is None:
            raise ValueError("Persisted arXiv identity requires an exact version.")
        return identifier

    @property
    def base_id(self) -> str:
        return self.identifier.base_id

    @property
    def version(self) -> int:
        version = self.identifier.requested_version
        assert version is not None
        return version

    @property
    def abstract_url(self) -> str:
        return self.identifier.abstract_url

    @property
    def pdf_url(self) -> str:
        return self.identifier.pdf_url

    @property
    def source_url(self) -> str:
        return self.identifier.source_url


class ArxivReadSnapshot(Base):
    """One immutable complete Markdown projection of an exact paper version."""

    __tablename__ = "arxiv_read_snapshots"
    __table_args__ = (
        CheckConstraint(
            "renderer IN ('official', 'ar5iv')",
            name="ck_arxiv_read_snapshots_renderer",
        ),
        CheckConstraint(
            "char_length(content_hash) = 64",
            name="ck_arxiv_read_snapshots_content_hash_length",
        ),
        CheckConstraint(
            "last_read_at >= fetched_at",
            name="ck_arxiv_read_snapshots_read_after_fetch",
        ),
        Index("ix_arxiv_read_snapshots_last_read_at", "last_read_at"),
    )

    versioned_arxiv_id: Mapped[str] = mapped_column(
        NulStrippingString(72), primary_key=True
    )
    title: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    markdown: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    content_hash: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    renderer: Mapped[str] = mapped_column(NulStrippingString(16), nullable=False)
    converter_fingerprint: Mapped[str] = mapped_column(
        NulStrippingString(128), nullable=False
    )
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    last_read_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )

    @validates("versioned_arxiv_id")
    def _validate_versioned_arxiv_id(self, _key: str, value: str) -> str:
        identifier = normalize_arxiv_identifier(value)
        if identifier.requested_version is None or identifier.requested_id != value:
            raise ValueError("arXiv read snapshot requires a canonical exact version.")
        return value


class ArxivReadSnapshotChatReference(Base):
    """Retention pin from one durable assistant artifact to its read snapshot."""

    __tablename__ = "arxiv_read_snapshot_chat_references"
    __table_args__ = (
        Index(
            "ix_arxiv_read_snapshot_chat_references_snapshot",
            "versioned_arxiv_id",
        ),
    )

    message_id: Mapped[UUID] = mapped_column(
        ForeignKey("chat_messages.id", ondelete="CASCADE"), primary_key=True
    )
    versioned_arxiv_id: Mapped[str] = mapped_column(
        ForeignKey("arxiv_read_snapshots.versioned_arxiv_id", ondelete="RESTRICT"),
        primary_key=True,
    )
