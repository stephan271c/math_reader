from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class RAGChunkingConfig:
    max_chars: int = 4_000
    min_chunk_chars: int = 1_000
