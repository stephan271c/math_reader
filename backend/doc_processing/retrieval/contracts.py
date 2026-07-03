from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class RAGChunkingConfig:
    """Validated chunking limits recorded in the RAG chunking manifest."""

    max_chars: int = 4_000
    min_chunk_chars: int = 1_000

    def __post_init__(self) -> None:
        self._validate_int("max_chars", self.max_chars)
        self._validate_int("min_chunk_chars", self.min_chunk_chars)
        if self.max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if self.min_chunk_chars < 0:
            raise ValueError("min_chunk_chars must be non-negative")

    @staticmethod
    def _validate_int(field_name: str, value: int) -> None:
        if type(value) is not int:
            raise TypeError(f"{field_name} must be an int")

    def to_manifest_config(self) -> dict[str, int]:
        """Return the stable config payload stored with generated chunks."""

        return {
            "max_chars": self.max_chars,
            "min_chunk_chars": self.min_chunk_chars,
        }
