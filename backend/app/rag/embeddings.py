from __future__ import annotations

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.core.config import get_settings


def _normalize_model_name(model_name: str | None = None) -> str:
    if model_name is None:
        return get_settings().embedding_model_name
    return model_name


@lru_cache(maxsize=1)
def _load_model_cached(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def _load_model(model_name: str | None = None) -> SentenceTransformer:
    return _load_model_cached(_normalize_model_name(model_name))


def embed_texts(
    texts: list[str],
    *,
    model_name: str | None = None,
) -> list[list[float]]:
    model = _load_model(model_name) if model_name is not None else _load_model()
    embeddings = model.encode(texts, convert_to_numpy=True)
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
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
