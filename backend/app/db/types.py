"""SQLAlchemy types that enforce database-specific storage contracts."""

from typing import Any

from sqlalchemy import JSON, Integer, String, Text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.types import TypeDecorator, TypeEngine

from app.core.config import get_settings
from app.db.sanitization import strip_nul_chars

try:
    from pgvector.sqlalchemy import Vector
except ImportError:  # pragma: no cover
    Vector = None


def embedding_vector_type() -> TypeEngine[object]:
    """Return the vector storage type, with JSON fallback for SQLite tests."""

    dimensions = get_settings().pgvector_dimensions
    if Vector is None:
        return JSON(none_as_null=True)
    return Vector(dimensions).with_variant(JSON(none_as_null=True), "sqlite")


class NulStrippingString(TypeDecorator[str]):
    """String column that strips NUL characters before binding."""

    impl = String
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        return strip_nul_chars(value)


class NulStrippingText(TypeDecorator[str]):
    """Text column that strips NUL characters before binding."""

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        return strip_nul_chars(value)


class NulStrippingJSON(TypeDecorator[Any]):
    """JSON/JSONB column that recursively strips NUL characters before binding."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Any) -> TypeEngine[Any]:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(JSONB())
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        return strip_nul_chars(value)


class NulStrippingStringList(TypeDecorator[list[str]]):
    """String-list column stored as PostgreSQL ARRAY or JSON in SQLite tests."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Any) -> TypeEngine[Any]:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(ARRAY(Text()))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        return strip_nul_chars(value)


class NulStrippingIntegerList(TypeDecorator[list[int]]):
    """Integer-list column stored as PostgreSQL ARRAY or JSON in SQLite tests."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect: Any) -> TypeEngine[Any]:
        if dialect.name == "postgresql":
            return dialect.type_descriptor(ARRAY(Integer()))
        return dialect.type_descriptor(JSON())

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        return strip_nul_chars(value)
