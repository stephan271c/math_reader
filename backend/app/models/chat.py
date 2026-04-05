from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import JSON, Enum, ForeignKey, Index, String, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.models.enums import ChatMessageRole, ChatRunStatus, ChatRunType

if TYPE_CHECKING:
    from app.models.document import Document
    from app.models.project import Project


class ChatThread(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "chat_threads"
    __table_args__ = (Index("ix_chat_threads_project_id", "project_id"),)

    project_id: Mapped[object] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)

    project: Mapped["Project"] = relationship(back_populates="threads")
    document_links: Mapped[list["ThreadDocument"]] = relationship(
        back_populates="thread",
        cascade="all, delete-orphan",
    )
    messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="thread",
        cascade="all, delete-orphan",
    )
    runs: Mapped[list["ChatRun"]] = relationship(
        back_populates="thread",
        cascade="all, delete-orphan",
    )


class ThreadDocument(TimestampMixin, Base):
    __tablename__ = "thread_documents"
    __table_args__ = (UniqueConstraint("thread_id", "document_id", name="uq_thread_document"),)

    thread_id: Mapped[object] = mapped_column(
        ForeignKey("chat_threads.id", ondelete="CASCADE"),
        primary_key=True,
    )
    document_id: Mapped[object] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    )

    thread: Mapped["ChatThread"] = relationship(back_populates="document_links")
    document: Mapped["Document"] = relationship(back_populates="thread_links")


class ChatMessage(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "chat_messages"
    __table_args__ = (Index("ix_chat_messages_thread_id_created_at", "thread_id", "created_at"),)

    thread_id: Mapped[object] = mapped_column(ForeignKey("chat_threads.id", ondelete="CASCADE"), nullable=False)
    role: Mapped[ChatMessageRole] = mapped_column(
        Enum(ChatMessageRole, native_enum=False),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    selection_payload: Mapped[dict[str, Any] | None] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=True,
    )
    selection_context: Mapped[dict[str, Any] | None] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=True,
    )

    thread: Mapped["ChatThread"] = relationship(back_populates="messages")


class ChatRun(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "chat_runs"
    __table_args__ = (Index("ix_chat_runs_thread_id_created_at", "thread_id", "created_at"),)

    thread_id: Mapped[object] = mapped_column(ForeignKey("chat_threads.id", ondelete="CASCADE"), nullable=False)
    user_message_id: Mapped[object | None] = mapped_column(ForeignKey("chat_messages.id", ondelete="SET NULL"), nullable=True)
    assistant_message_id: Mapped[object | None] = mapped_column(
        ForeignKey("chat_messages.id", ondelete="SET NULL"),
        nullable=True,
    )
    run_type: Mapped[ChatRunType] = mapped_column(Enum(ChatRunType, native_enum=False), nullable=False)
    status: Mapped[ChatRunStatus] = mapped_column(
        Enum(ChatRunStatus, native_enum=False),
        nullable=False,
        default=ChatRunStatus.running,
    )
    checkpoint_key: Mapped[str] = mapped_column(String(255), nullable=False)
    request_payload: Mapped[dict[str, Any] | None] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        nullable=True,
    )
    error_text: Mapped[str | None] = mapped_column(Text, nullable=True)

    thread: Mapped["ChatThread"] = relationship(back_populates="runs")
    user_message: Mapped["ChatMessage | None"] = relationship(foreign_keys=[user_message_id])
    assistant_message: Mapped["ChatMessage | None"] = relationship(foreign_keys=[assistant_message_id])
