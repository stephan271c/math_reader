"""Persisted chat thread and message rows.

Visible conversation history and generated context sidecars share the message
table so turn ordering, deletion, and thread ownership stay in one boundary.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import Boolean, Enum, ForeignKey, Index, String, UniqueConstraint, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import NulStrippingJSON, NulStrippingString, NulStrippingText
from app.chat.enums import ChatMessageRole

if TYPE_CHECKING:
    from app.documents.models import DocumentChatAnchor
    from app.projects.models import Project


class ChatThread(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Project-owned conversation whose messages and anchors delete with it."""

    __tablename__ = "chat_threads"
    __table_args__ = (Index("ix_chat_threads_project_id", "project_id"),)

    project_id: Mapped[UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"),
        nullable=False,
    )
    title: Mapped[str] = mapped_column(NulStrippingString(255), nullable=False)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )

    project: Mapped["Project"] = relationship(back_populates="chat_threads")
    messages: Mapped[list["ChatMessage"]] = relationship(
        back_populates="thread",
        cascade="all, delete-orphan",
        order_by="ChatMessage.created_at",
    )
    chat_anchors: Mapped[list["DocumentChatAnchor"]] = relationship(
        "DocumentChatAnchor",
        cascade="all, delete-orphan",
    )


class ChatThreadCreationRequest(UUIDPrimaryKeyMixin, TimestampMixin, Base):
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


class ChatMessage(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Persisted chat row for a visible message or generated context sidecar."""

    __tablename__ = "chat_messages"
    __table_args__ = (
        Index("ix_chat_messages_thread_id", "thread_id"),
        Index("ix_chat_messages_thread_created_at", "thread_id", "created_at"),
        Index("ix_chat_messages_turn_id", "turn_id"),
        Index(
            "ix_chat_messages_context_human",
            "thread_id",
            "context_human_message_id",
        ),
        Index("ix_chat_messages_context_event", "thread_id", "context_event"),
    )

    thread_id: Mapped[UUID] = mapped_column(
        ForeignKey("chat_threads.id", ondelete="CASCADE"),
        nullable=False,
    )
    role: Mapped[ChatMessageRole] = mapped_column(
        Enum(ChatMessageRole, native_enum=False),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(NulStrippingText(), nullable=False)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
    )
    # Private human-owned replay state. Public history never serializes this
    # field, and ordinary ORM reads do not load it until the snapshot cutover.
    turn_context_json: Mapped[dict[str, Any] | None] = mapped_column(
        NulStrippingJSON(),
        nullable=True,
        deferred=True,
    )
    # turn_id groups the human prompt, generated context, and assistant answer
    # that belong to one replayable chat turn.
    turn_id: Mapped[UUID | None] = mapped_column(Uuid, nullable=True)
    is_generated_context: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )
    context_event: Mapped[str | None] = mapped_column(
        NulStrippingString(64),
        nullable=True,
    )
    context_human_message_id: Mapped[UUID | None] = mapped_column(
        ForeignKey("chat_messages.id", ondelete="CASCADE"),
        nullable=True,
    )

    thread: Mapped["ChatThread"] = relationship(back_populates="messages")
