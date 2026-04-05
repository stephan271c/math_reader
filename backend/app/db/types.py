from sqlalchemy import JSON
from sqlalchemy.types import TypeEngine

from app.core.config import get_settings

try:
    from pgvector.sqlalchemy import Vector
except ImportError:  # pragma: no cover
    Vector = None


def embedding_vector_type() -> TypeEngine[object]:
    dimensions = get_settings().pgvector_dimensions
    if Vector is None:
        return JSON()
    return Vector(dimensions).with_variant(JSON(), "sqlite")

