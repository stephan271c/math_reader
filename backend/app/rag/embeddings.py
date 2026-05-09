from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.core.config import get_settings


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    model_name = get_settings().embedding_model_name
    return SentenceTransformer(model_name)


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = _load_model()
    embeddings = model.encode(texts, convert_to_numpy=True)
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    model = _load_model()
    embedding = model.encode(query, convert_to_numpy=True)
    return embedding.tolist()
