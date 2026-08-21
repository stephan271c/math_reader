"""Persistence-independent contracts for parsed external external-source material."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class ExternalSourceEvidence:
    """Exact source evidence retained independently of mutable upstream data."""

    source: Literal["nlab", "stacks", "wikipedia", "arxiv"]
    article_id: str
    upstream_source_key: str
    title: str
    canonical_url: str
    section_label_or_tag: str | None
    exact_model_visible_text: str
    result_kind: Literal["search", "fetch"]
    renderer: Literal["official", "ar5iv"] | None = None


@dataclass(frozen=True, slots=True)
class ExternalSourceSection:
    """One authoritative structural record backed by exact projection offsets."""

    key: str
    kind: str
    title: str
    heading_path: tuple[str, ...]
    parent_key: str | None
    ordinal: int
    start_offset: int
    end_offset: int
    content: str
    tag: str | None = None
    label: str | None = None
    linked_section_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("section key must not be blank")
        if self.start_offset < 0 or self.end_offset < self.start_offset:
            raise ValueError("section offsets must form a non-negative span")
        if self.ordinal < 0:
            raise ValueError("section ordinal must be non-negative")


@dataclass(frozen=True, slots=True)
class ParsedExternalSourceDocument:
    """A complete source document plus its structural reading projection."""

    source: str
    source_key: str
    title: str
    canonical_url: str
    raw_source: str
    markdown: str
    sections: tuple[ExternalSourceSection, ...]

    def __post_init__(self) -> None:
        if not self.source or not self.source_key:
            raise ValueError("external source and source_key must not be blank")
        keys = [section.key for section in self.sections]
        if len(keys) != len(set(keys)):
            raise ValueError(
                "external-source section keys must be unique within a document"
            )
        for section in self.sections:
            if (
                self.markdown[section.start_offset : section.end_offset]
                != section.content
            ):
                raise ValueError(
                    f"section {section.key!r} content does not match its offsets"
                )

    @property
    def readable_markdown(self) -> str:
        """Alias that makes the projection's storage purpose explicit."""

        return self.markdown


@dataclass(frozen=True, slots=True)
class ExternalSourceChunkingConfig:
    """Soft passage targets; they are never hard content validity limits."""

    soft_min_chars: int = 600
    soft_max_chars: int = 10_000

    def __post_init__(self) -> None:
        if type(self.soft_min_chars) is not int or type(self.soft_max_chars) is not int:
            raise TypeError("external-source chunk character targets must be integers")
        if self.soft_min_chars < 0:
            raise ValueError("soft_min_chars must be non-negative")
        if self.soft_max_chars <= 0:
            raise ValueError("soft_max_chars must be positive")
        if self.soft_min_chars > self.soft_max_chars:
            raise ValueError("soft_min_chars cannot exceed soft_max_chars")


@dataclass(frozen=True, slots=True)
class ExternalSourceSearchChunk:
    """A source-derived lexical discovery passage, not article structure."""

    chunk_key: str
    represented_section_keys: tuple[str, ...]
    kind: str
    heading_path: tuple[str, ...]
    canonical_text: str
    search_text: str
    is_oversized: bool = False
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.chunk_key or not self.represented_section_keys:
            raise ValueError("search chunks require a key and represented sections")
        if not self.canonical_text.strip():
            raise ValueError("search chunk canonical_text must not be blank")
        if not self.search_text.strip():
            raise ValueError("search chunk search_text must not be blank")

    @property
    def stable_chunk_key(self) -> str:
        """Storage-oriented alias for the public chunk identity."""

        return self.chunk_key
