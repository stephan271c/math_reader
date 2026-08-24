"""SQLAlchemy types that enforce database-specific storage contracts."""

from typing import Any

from sqlalchemy import Integer, String, Text
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from pgvector.sqlalchemy import Vector
from sqlalchemy.types import TypeDecorator, TypeEngine

from app.db.sanitization import strip_nul_chars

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
    """Return the fixed production PostgreSQL vector type.

    The physical PostgreSQL schema is not deployment configuration. Embedding
    providers must satisfy this one storage dimension before a write is admitted.
    """

    return Vector(PRODUCTION_EMBEDDING_DIMENSIONS)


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
    """JSONB column that recursively strips NUL characters before binding."""

    impl = JSONB
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        return strip_nul_chars(value)


class NulStrippingStringList(TypeDecorator[list[str]]):
    """String-list column stored as a PostgreSQL text ARRAY."""

    impl = ARRAY(Text())
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        return strip_nul_chars(value)


class NulStrippingIntegerList(TypeDecorator[list[int]]):
    """Integer-list column stored as a PostgreSQL integer ARRAY."""

    impl = ARRAY(Integer())
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: Any) -> Any:
        return strip_nul_chars(value)
