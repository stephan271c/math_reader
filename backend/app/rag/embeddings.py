"""SentenceTransformer embedding helpers for RAG indexing and retrieval."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from app.core.config import get_settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


def _create_sentence_transformer(model_name: str) -> SentenceTransformer:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


@lru_cache(maxsize=1)
def _load_model_cached(model_name: str) -> SentenceTransformer:
    """Cache the most recently used process-local embedding model."""

    return _create_sentence_transformer(model_name)


def _load_model(model_name: str | None = None) -> SentenceTransformer:
    resolved_model_name = (
        get_settings().embedding_model_name if model_name is None else model_name
    )
    return _load_model_cached(resolved_model_name)


def embed_texts(
    texts: list[str],
    *,
    model_name: str | None = None,
) -> list[list[float]]:
    """Embed persisted chunk text for vector storage."""

    model = _load_model(model_name)
    embeddings = model.encode(texts, convert_to_numpy=True)
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """Embed a user query, applying the configured model-bundled query prompt."""

    model = _load_model()
    prompt_name = get_settings().embedding_query_prompt_name
    prompt_name = prompt_name.strip() if prompt_name is not None else None
    # Sentence Transformers prompt_name selects a model-bundled prompt. Custom
    # free-form prompts use prompt= instead; Harrier recommends query-only prompts.
    if prompt_name:
        embedding = model.encode(
            query,
            prompt_name=prompt_name,
            convert_to_numpy=True,
        )
    else:
        embedding = model.encode(query, convert_to_numpy=True)
    return embedding.tolist()
