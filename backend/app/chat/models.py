"""Persisted chat thread and visible message rows."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, UUIDPrimaryKeyMixin
from app.db.types import NulStrippingJSON, NulStrippingString, NulStrippingText
from app.chat.enums import ChatMessageRole
from app.chat.search_projection import CHAT_MESSAGE_SEARCH_TEXT_FTS_GIN_INDEX_NAME

if TYPE_CHECKING:
    from app.documents.models import DocumentChatAnchor
    from app.projects.models import Project


class ChatThread(UUIDPrimaryKeyMixin, Base):
    """Project-owned conversation whose messages and anchors delete with it."""

    __tablename__ = "chat_threads"
    __table_args__ = (
        Index("ix_chat_threads_project_id", "project_id"),
        CheckConstraint(
            "trim(title) <> ''",
            name="ck_chat_threads_title_not_blank",
        ),
    )

    project_id: Mapped[UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    title: Mapped[str] = mapped_column(NulStrippingString(255), nullable=False)
    canonical_revision: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )
    stable_anchor_initialized: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default="false",
    )
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("CURRENT_TIMESTAMP"),
        onupdate=func.now(),
        nullable=False,
    )

    project: Mapped["Project"] = relationship(back_populates="chat_threads")
    messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="thread",
        cascade="all, delete-orphan",
        order_by="ChatMessage.canonical_index",
    )
    chat_anchors: Mapped[list["DocumentChatAnchor"]] = relationship(
        "DocumentChatAnchor",
        cascade="all, delete-orphan",
    )


class ChatThreadCreationRequest(UUIDPrimaryKeyMixin, Base):
    """Durable project-scoped receipt for one idempotent thread creation.

    The opaque client key is stored only as a SHA-256 digest. Receipts survive
    thread deletion so replay cannot create a replacement conversation under a
    previously consumed key. Deleting the owning project removes its receipts.
    """

    __tablename__ = "chat_thread_creation_requests"
    __table_args__ = (
        UniqueConstraint(
            "project_id",
            "idempotency_key_digest",
            name="uq_chat_thread_creation_requests_project_key",
        ),
        Index("ix_chat_thread_creation_requests_thread_id", "thread_id"),
    )

    project_id: Mapped[UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    idempotency_key_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    thread_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("chat_threads.id", ondelete="SET NULL"),
        nullable=True,
    )


class ChatMessage(UUIDPrimaryKeyMixin, Base):
    """Persisted visible human or assistant message."""

    __tablename__ = "chat_messages"
    __table_args__ = (
        Index("ix_chat_messages_thread_id", "thread_id"),
        Index("ix_chat_messages_turn_id", "turn_id"),
        Index(
            CHAT_MESSAGE_SEARCH_TEXT_FTS_GIN_INDEX_NAME,
            text("to_tsvector('simple'::regconfig, search_text)"),
            postgresql_using="gin",
        ),
    )

    thread_id: Mapped[UUID] = mapped_column(
        ForeignKey("chat_threads.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[ChatMessageRole] = mapped_column(
        Enum(ChatMessageRole, native_enum=False, length=16),
        nullable=False,
    )
    parts_json: Mapped[dict[str, Any]] = mapped_column(
        NulStrippingJSON(),
        nullable=False,
    )
    search_text: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    canonical_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    # Selects the input checkpoint for the human turn's current canonical branch.
    input_checkpoint_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # turn_id groups the human prompt and assistant answer in one replayable turn.
    turn_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)

    thread: Mapped["ChatThread"] = relationship(back_populates="messages")
