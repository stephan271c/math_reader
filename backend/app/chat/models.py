from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import Boolean, Enum, ForeignKey, Index, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.db.types import NulStrippingJSON, NulStrippingString, NulStrippingText
from app.chat.enums import ChatMessageRole

if TYPE_CHECKING:
    from app.documents.models import DocumentChatAnchor
    from app.projects.models import Project


class ChatThread(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "chat_threads"
    __table_args__ = (Index("ix_chat_threads_project_id", "project_id"),)

    project_id: Mapped[object] = mapped_column(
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


class ChatMessage(UUIDPrimaryKeyMixin, TimestampMixin, Base):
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

    thread_id: Mapped[object] = mapped_column(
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
    turn_id: Mapped[object | None] = mapped_column(Uuid, nullable=True)
    is_generated_context: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )
    context_event: Mapped[str | None] = mapped_column(
        NulStrippingString(64),
        nullable=True,
    )
    context_human_message_id: Mapped[object | None] = mapped_column(
        ForeignKey("chat_messages.id", ondelete="CASCADE"),
        nullable=True,
    )

    thread: Mapped["ChatThread"] = relationship(back_populates="messages")


def generated_context_fields_from_metadata(
    metadata_json: dict[str, Any] | None,
) -> dict[str, object | None]:
    if (
        not isinstance(metadata_json, dict)
        or metadata_json.get("generated_context") is not True
    ):
        return {
            "is_generated_context": False,
            "context_event": None,
            "context_human_message_id": None,
        }

    event_name = metadata_json.get("context_event")
    human_message_id = metadata_json.get("human_message_id")
    parsed_human_message_id: UUID | None = None
    if isinstance(human_message_id, str):
        try:
            parsed_human_message_id = UUID(human_message_id)
        except ValueError:
            parsed_human_message_id = None
    return {
        "is_generated_context": True,
        "context_event": event_name if isinstance(event_name, str) else None,
        "context_human_message_id": parsed_human_message_id,
    }
