from __future__ import annotations

from app.core.config import Settings
from doc_processing.retrieval.contracts import RAGChunkingConfig


def app_rag_chunking_config(settings: Settings) -> RAGChunkingConfig:
    return RAGChunkingConfig(
        max_chars=settings.app_rag_chunk_max_chars,
        min_chunk_chars=settings.app_rag_min_chunk_chars,
    )
