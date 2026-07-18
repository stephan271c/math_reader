"""SQLAlchemy storage for the app-owned statement index.

Rows mirror sanitized resolved-statement payloads. Statement identity is stable
within a document by `(document_id, statement_index)`, while region JSON columns
store canonical app-region payloads for mechanical hydration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import ForeignKey, Index, Integer, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import (
    NulStrippingIntegerList,
    NulStrippingJSON,
    NulStrippingString,
    NulStrippingStringList,
    NulStrippingText,
)
from app.documents.regions import AppLineRegionPayload, AppPdfRegionPayload
from app.statement_index.names import (
    STATEMENT_LABEL_MAX_CHARS,
    STATEMENT_TYPE_MAX_CHARS,
)

if TYPE_CHECKING:
    from app.documents.models import Document


class DocumentStatement(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Persisted app-visible statement plus source spans and graph pointers."""

    __tablename__ = "document_statements"
    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "statement_index",
            name="uq_document_statements_document_statement_index",
        ),
        Index(
            "ix_document_statements_markdown_offsets",
            "document_id",
            "markdown_start_offset",
            "markdown_end_offset",
        ),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    statement_index: Mapped[int] = mapped_column(Integer, nullable=False)
    statement_type: Mapped[str | None] = mapped_column(
        NulStrippingString(STATEMENT_TYPE_MAX_CHARS), nullable=True
    )
    author_label: Mapped[str | None] = mapped_column(
        NulStrippingString(STATEMENT_LABEL_MAX_CHARS), nullable=True
    )
    system_number: Mapped[str | None] = mapped_column(
        NulStrippingString(STATEMENT_LABEL_MAX_CHARS), nullable=True
    )
    statement_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    proof_text: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)

    markdown_start_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    markdown_end_offset: Mapped[int | None] = mapped_column(Integer, nullable=True)
    markdown_start_line: Mapped[int | None] = mapped_column(Integer, nullable=True)
    markdown_end_line: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_start_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_end_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_indices_json: Mapped[list[int] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
    pdf_regions_json: Mapped[list[AppPdfRegionPayload] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
    line_regions_json: Mapped[list[AppLineRegionPayload] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )

    proof_markdown_start_offset: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    proof_markdown_end_offset: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    proof_markdown_start_line: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    proof_markdown_end_line: Mapped[int | None] = mapped_column(Integer, nullable=True)
    proof_page_start_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    proof_page_end_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    proof_page_indices_json: Mapped[list[int] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
    proof_pdf_regions_json: Mapped[list[AppPdfRegionPayload] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
    proof_line_regions_json: Mapped[list[AppLineRegionPayload] | None] = mapped_column(
        NulStrippingJSON(), nullable=True
    )
    equations: Mapped[list[str] | None] = mapped_column(
        NulStrippingStringList(), nullable=True
    )
    references: Mapped[list[int] | None] = mapped_column(
        "references", NulStrippingIntegerList(), nullable=True, quote=True
    )
    used_by: Mapped[list[int] | None] = mapped_column(
        NulStrippingIntegerList(), nullable=True
    )
    source_resolved_statements_sha256: Mapped[str | None] = mapped_column(
        NulStrippingString(64), nullable=True
    )

    document: Mapped["Document"] = relationship(back_populates="statements")
    labels: Mapped[list["DocumentStatementLabel"]] = relationship(
        back_populates="statement",
        cascade="all, delete-orphan",
    )


class DocumentStatementLabel(TimestampMixin, Base):
    """Normalized label row used for statement name and mention lookup."""

    __tablename__ = "document_statement_labels"
    __table_args__ = (
        Index(
            "ix_document_statement_labels_lookup",
            "document_id",
            "normalized_type",
            "normalized_label",
        ),
    )

    document_statement_id: Mapped[UUID] = mapped_column(
        ForeignKey("document_statements.id", ondelete="CASCADE"),
        primary_key=True,
    )
    label_kind: Mapped[str] = mapped_column(NulStrippingString(32), primary_key=True)
    normalized_type: Mapped[str] = mapped_column(
        NulStrippingString(STATEMENT_TYPE_MAX_CHARS), primary_key=True
    )
    normalized_label: Mapped[str] = mapped_column(
        NulStrippingString(STATEMENT_LABEL_MAX_CHARS), primary_key=True
    )
    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )

    statement: Mapped["DocumentStatement"] = relationship(back_populates="labels")
