from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import NulStrippingString

if TYPE_CHECKING:
    from app.chat.models import ChatThread
    from app.documents.models import Document


class Project(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "projects"
    __table_args__ = (UniqueConstraint("name", name="uq_project_name"),)

    name: Mapped[str] = mapped_column(NulStrippingString(255), nullable=False)

    document_links: Mapped[list["ProjectDocument"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
    )
    chat_threads: Mapped[list["ChatThread"]] = relationship(
        back_populates="project",
        cascade="all, delete-orphan",
    )


class ProjectDocument(TimestampMixin, Base):
    __tablename__ = "project_documents"
    __table_args__ = (
        UniqueConstraint("project_id", "document_id", name="uq_project_document"),
    )

    project_id: Mapped[object] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_id: Mapped[object] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )

    project: Mapped["Project"] = relationship(back_populates="document_links")
    document: Mapped["Document"] = relationship(back_populates="project_links")
