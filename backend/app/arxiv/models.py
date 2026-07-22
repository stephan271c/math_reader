"""Persisted arXiv identity, source acquisition, and TeX-derived provenance."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import CheckConstraint, ForeignKey, Integer, LargeBinary
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin
from app.db.types import NulStrippingJSON, NulStrippingString, NulStrippingText


class ArxivDocumentSource(TimestampMixin, Base):
    """One-to-one exact-version arXiv provenance for a created document."""

    __tablename__ = "arxiv_document_sources"
    __table_args__ = (
        CheckConstraint(
            "(source_fetch_status = 'downloaded' AND source_archive IS NOT NULL "
            "AND source_size IS NOT NULL AND source_sha256 IS NOT NULL "
            "AND source_magic_type IN ('gzip_tar', 'tar', 'gzip_tex', 'tex')) OR "
            "(source_fetch_status IN ('unavailable', 'transient_failure') "
            "AND source_archive IS NULL AND source_size IS NULL "
            "AND source_sha256 IS NULL AND source_magic_type IS NULL)",
            name="ck_arxiv_sources_complete_downloaded_payload",
        ),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )
    base_id: Mapped[str] = mapped_column(NulStrippingString(64), nullable=False)
    requested_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    resolved_arxiv_id: Mapped[str] = mapped_column(
        NulStrippingString(72), nullable=False
    )
    resolved_version: Mapped[int] = mapped_column(Integer, nullable=False)
    abstract_url: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    pdf_url: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    source_url: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    metadata_title: Mapped[str | None] = mapped_column(
        NulStrippingText(), nullable=True
    )
    license_uri: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    source_fetch_status: Mapped[str] = mapped_column(
        NulStrippingString(32), nullable=False
    )
    source_fetch_diagnostic: Mapped[str] = mapped_column(
        NulStrippingString(255), nullable=False
    )
    source_archive: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    source_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_magic_type: Mapped[str | None] = mapped_column(
        NulStrippingString(32), nullable=True
    )
    source_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )

    tex_extraction_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
    tex_extraction_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    tex_extractor_version: Mapped[str | None] = mapped_column(
        NulStrippingString(128), nullable=True
    )
    aux_compilation_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
    aux_compilation_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    aux_compiler_version: Mapped[str | None] = mapped_column(
        NulStrippingString(128), nullable=True
    )
    reconciliation_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
    reconciliation_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )
    matcher_version: Mapped[str | None] = mapped_column(
        NulStrippingString(128), nullable=True
    )
