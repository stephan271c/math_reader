"""Shared SQLAlchemy base classes and app-wide persistence mixins."""

from uuid import UUID, uuid4

from sqlalchemy import Uuid
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base whose metadata is populated by importing app.db.models."""


class UUIDPrimaryKeyMixin:
    """App-generated UUID primary key for tables without natural composite keys."""

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
