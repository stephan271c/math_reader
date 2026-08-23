"""Persisted product identity for imported arXiv documents."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, validates

from app.db.base import Base
from app.db.types import NulStrippingString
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
