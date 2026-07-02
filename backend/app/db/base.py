"""Shared SQLAlchemy base classes and app-wide persistence mixins."""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import DateTime, Uuid, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base whose metadata is populated by importing app.db.models."""


class TimestampMixin:
    """Server-managed creation and update timestamps for mutable ORM records."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


class UUIDPrimaryKeyMixin:
    """App-generated UUID primary key for tables without natural composite keys."""

    id: Mapped[object] = mapped_column(Uuid, primary_key=True, default=uuid4)
