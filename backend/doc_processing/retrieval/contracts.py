from __future__ import annotations

from dataclasses import dataclass

_DEFAULT_MODEL = "GLM-5"


@dataclass(slots=True)
class RAGChunkingConfig:
    model: str = _DEFAULT_MODEL
    max_chars: int = 4_000
    min_chunk_chars: int = 1_000
