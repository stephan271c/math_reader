"""SQLAlchemy types that enforce database-specific storage contracts."""

from typing import Any

from sqlalchemy import JSON, Integer, String, Text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.types import TypeDecorator, TypeEngine

from app.db.sanitization import strip_nul_chars

try:
    from pgvector.sqlalchemy import Vector
except ImportError:  # pragma: no cover
    Vector = None


PRODUCTION_EMBEDDING_DIMENSIONS = 1024


class EmbeddingStorageConfigurationError(RuntimeError):
    """Configured embedding output cannot fit the deployed physical schema."""


def validate_production_embedding_dimensions(configured_dimensions: int) -> None:
    """Fail a serving/worker process before it can admit incompatible work."""

    if configured_dimensions != PRODUCTION_EMBEDDING_DIMENSIONS:
        raise EmbeddingStorageConfigurationError(
            "Configured pgvector_dimensions must match the fixed production "
            f"embedding width ({PRODUCTION_EMBEDDING_DIMENSIONS})."
        )


def embedding_vector_type() -> TypeEngine[object]:
    """Return the fixed production vector type, with a SQLite JSON fallback.

    The physical PostgreSQL schema is not deployment configuration. Embedding
    providers must satisfy this one storage dimension before a write is admitted.
    """

    if Vector is None:
        return JSON(none_as_null=True)
    return Vector(PRODUCTION_EMBEDDING_DIMENSIONS).with_variant(
        JSON(none_as_null=True), "sqlite"
    )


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
