"""Project membership models for documents and chat threads.

Projects own their chat threads, while documents are shared app records linked
through membership rows so a document can belong to multiple projects.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.db.types import NulStrippingString

if TYPE_CHECKING:
    from app.chat.models import ChatThread
    from app.documents.models import Document


class Project(UUIDPrimaryKeyMixin, Base):
    """Workspace grouping project chat threads and document memberships."""

    __tablename__ = "projects"
    __table_args__ = (UniqueConstraint("name", name="uq_project_name"),)

    name: Mapped[str] = mapped_column(NulStrippingString(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    document_links: Mapped[list["ProjectDocument"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
    )
    chat_threads: Mapped[list["ChatThread"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
    )


class ProjectDocument(Base):
    """Project/document membership row that does not imply exclusive ownership."""

    __tablename__ = "project_documents"
    __table_args__ = (
        UniqueConstraint(
            "project_id", "original_filename", name="uq_project_documents_filename"
        ),
        ForeignKeyConstraint(
            ["document_id", "original_filename"],
            ["documents.id", "documents.original_filename"],
            name="fk_project_documents_document_filename",
            ondelete="CASCADE",
            onupdate="CASCADE",
        ),
    )

    project_id: Mapped[UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_id: Mapped[UUID] = mapped_column(
        primary_key=True,
    )
    original_filename: Mapped[str] = mapped_column(
        NulStrippingString(255, collation="C"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    project: Mapped["Project"] = relationship(back_populates="document_links")
    document: Mapped["Document"] = relationship(back_populates="project_links")
