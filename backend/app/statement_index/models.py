"""Compact SQLAlchemy authority for the published statement index."""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import CheckConstraint, ForeignKey, Index, Integer, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.db.types import NulStrippingString, NulStrippingText
from app.statement_index.names import (
    STATEMENT_LABEL_MAX_CHARS,
    STATEMENT_TYPE_MAX_CHARS,
)

if TYPE_CHECKING:
    from app.documents.models import Document


class DocumentStatement(UUIDPrimaryKeyMixin, Base):
    """Product text and its accepted Markdown ranges."""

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
        CheckConstraint(
            "length(trim(statement_type)) > 0",
            name="ck_document_statements_statement_type_nonempty",
        ),
        CheckConstraint(
            "length(trim(system_number)) > 0",
            name="ck_document_statements_system_number_nonempty",
        ),
        CheckConstraint(
            "markdown_start_offset >= 0 AND "
            "markdown_start_offset < markdown_end_offset",
            name="ck_doc_statements_markdown_offsets",
        ),
        CheckConstraint(
            "((proof_text IS NULL AND proof_markdown_start_offset IS NULL "
            "AND proof_markdown_end_offset IS NULL) OR "
            "(proof_text IS NOT NULL AND proof_markdown_start_offset IS NOT NULL "
            "AND proof_markdown_end_offset IS NOT NULL "
            "AND proof_markdown_start_offset >= 0 "
            "AND proof_markdown_start_offset < proof_markdown_end_offset))",
            name="ck_doc_statements_proof_markdown_offsets",
        ),
    )

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    statement_index: Mapped[int] = mapped_column(Integer, nullable=False)
    statement_type: Mapped[str] = mapped_column(
        NulStrippingString(STATEMENT_TYPE_MAX_CHARS), nullable=False
    )
    author_label: Mapped[str | None] = mapped_column(
        NulStrippingString(STATEMENT_LABEL_MAX_CHARS), nullable=True
    )
    system_number: Mapped[str] = mapped_column(
        NulStrippingString(STATEMENT_LABEL_MAX_CHARS), nullable=False
    )
    statement_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    proof_text: Mapped[str | None] = mapped_column(NulStrippingText(), nullable=True)
    markdown_start_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    markdown_end_offset: Mapped[int] = mapped_column(Integer, nullable=False)
    proof_markdown_start_offset: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    proof_markdown_end_offset: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )

    document: Mapped["Document"] = relationship(back_populates="statements")
    labels: Mapped[list["DocumentStatementLabel"]] = relationship(
        back_populates="statement", cascade="all, delete-orphan"
    )
    outgoing_edges: Mapped[list["DocumentStatementEdge"]] = relationship(
        foreign_keys="DocumentStatementEdge.source_statement_id",
        back_populates="source_statement",
        cascade="all, delete-orphan",
    )
    incoming_edges: Mapped[list["DocumentStatementEdge"]] = relationship(
        foreign_keys="DocumentStatementEdge.target_statement_id",
        back_populates="target_statement",
        viewonly=True,
    )


class DocumentStatementLabel(Base):
    """Normalized label whose document authority comes from its statement."""

    __tablename__ = "document_statement_labels"
    __table_args__ = (
        Index(
            "ix_document_statement_labels_lookup",
            "normalized_type",
            "normalized_label",
        ),
    )

    document_statement_id: Mapped[UUID] = mapped_column(
        ForeignKey("document_statements.id", ondelete="CASCADE"), primary_key=True
    )
    label_kind: Mapped[str] = mapped_column(NulStrippingString(32), primary_key=True)
    normalized_type: Mapped[str] = mapped_column(
        NulStrippingString(STATEMENT_TYPE_MAX_CHARS), primary_key=True
    )
    normalized_label: Mapped[str] = mapped_column(
        NulStrippingString(STATEMENT_LABEL_MAX_CHARS), primary_key=True
    )
    statement: Mapped["DocumentStatement"] = relationship(back_populates="labels")


class DocumentStatementEdge(Base):
    """Ordered normalized reference edge; incoming links are its inverse query."""

    __tablename__ = "document_statement_edges"
    __table_args__ = (
        UniqueConstraint(
            "source_statement_id",
            "ordinal",
            name="uq_document_statement_edges_source_ordinal",
        ),
        Index("ix_document_statement_edges_target", "target_statement_id"),
        CheckConstraint(
            "ordinal >= 0", name="ck_document_statement_edges_ordinal_nonnegative"
        ),
    )

    source_statement_id: Mapped[UUID] = mapped_column(
        ForeignKey("document_statements.id", ondelete="CASCADE"), primary_key=True
    )
    target_statement_id: Mapped[UUID] = mapped_column(
        ForeignKey("document_statements.id", ondelete="CASCADE"), primary_key=True
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    source_statement: Mapped["DocumentStatement"] = relationship(
        foreign_keys=[source_statement_id], back_populates="outgoing_edges"
    )
    target_statement: Mapped["DocumentStatement"] = relationship(
        foreign_keys=[target_statement_id], back_populates="incoming_edges"
    )
