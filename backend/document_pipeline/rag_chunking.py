from __future__ import annotations

from .contracts import RAGChunkingConfig
from .paths import DocumentWorkspace


def run_rag_chunking(workspace: DocumentWorkspace, config: RAGChunkingConfig) -> None:
    raise NotImplementedError("RAG chunking is not implemented yet.")
