"""Persistence-independent contracts for parsed external external-source material."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class ExternalSourceCatalogLookup:
    """One exact resolver lookup tier used for targeted invalidation."""

    target_source: Literal["nlab", "stacks", "wikipedia"]
    lookup_kind: Literal["exact", "normalized"]
    lookup_identity: str
    scope_source_key: str | None = None


@dataclass(frozen=True, slots=True)
class ExternalSourceCatalogIdentity:
    """One target tuple contributed to a resolver catalog lookup."""

    lookup: ExternalSourceCatalogLookup
    target_source_key: str
    target_title: str
    target_section_key: str | None = None


@dataclass(frozen=True, slots=True)
class ExternalSourceReference:
    """Resolved structural target retained inside the local reference graph."""

    source: Literal["nlab", "stacks", "wikipedia"]
    article: str
    title: str
    section_key: str | None = None

    def __post_init__(self) -> None:
        if not self.article.strip():
            raise ValueError("external-source reference article must not be blank")
        if not self.title.strip():
            raise ValueError("external-source reference title must not be blank")
        if self.section_key is not None and not self.section_key.strip():
            raise ValueError("external-source reference section_key must not be blank")


@dataclass(frozen=True, slots=True)
class ExternalSourceReadReference:
    """Stable model-facing location in locally stored article Markdown."""

    source: Literal["nlab", "stacks", "wikipedia"]
    article: str
    offset: int = 1

    def __post_init__(self) -> None:
        if not self.article.strip():
            raise ValueError("external-source read article must not be blank")
        if type(self.offset) is not int or self.offset < 1:
            raise ValueError("external-source read offset must be a positive integer")


@dataclass(frozen=True, slots=True)
class ExternalSourceLinkOccurrence:
    """One parser-owned link occurrence with exact projection offsets."""

    ordinal: int
    start_offset: int
    end_offset: int
    syntax: str
    relation: Literal["reference", "include", "redirect_alias", "external"]
    raw_target: str
    display_text: str
    fragment: str | None = None
    self_document: bool = False
    resolution_status: Literal["unresolved", "resolved", "ambiguous", "external"] = (
        "unresolved"
    )
    target_source_key: str | None = None
    target: ExternalSourceReference | None = None

    def __post_init__(self) -> None:
        if (
            self.ordinal < 0
            or self.start_offset < 0
            or self.end_offset <= self.start_offset
        ):
            raise ValueError("external-source link occurrence has an invalid span")
        if not self.raw_target.strip():
            raise ValueError("external-source link target must not be blank")
        if self.self_document and self.fragment is None:
            raise ValueError("self-document links require a nonblank fragment")
        if self.resolution_status == "resolved" and self.target is None:
            raise ValueError("resolved external-source links require a target")
        if self.target is not None and self.resolution_status != "resolved":
            raise ValueError("only resolved external-source links may expose a target")


@dataclass(frozen=True, slots=True)
class ExternalSourceEvidence:
    """Explicit model-visible and canonical evidence projections."""

    source: Literal["nlab", "stacks", "wikipedia", "arxiv"]
    article_id: str
    upstream_source_key: str
    title: str
    canonical_url: str
    section_label_or_tag: str | None
    exact_model_visible_text: str
    canonical_text: str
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
    heading_start_offset: int | None = None
    tag: str | None = None
    label: str | None = None
    explicit_proof_owner_labels: tuple[str, ...] | None = None
    linked_section_keys: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("section key must not be blank")
        if self.start_offset < 0 or self.end_offset < self.start_offset:
            raise ValueError("section offsets must form a non-negative span")
        if self.heading_start_offset is not None and not (
            self.start_offset <= self.heading_start_offset < self.end_offset
        ):
            raise ValueError("section heading offset must lie within its source span")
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
    link_occurrences: tuple[ExternalSourceLinkOccurrence, ...] = ()
    resolution_dependencies: tuple[ExternalSourceCatalogLookup, ...] = ()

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
        previous_end = -1
        for occurrence in self.link_occurrences:
            if occurrence.end_offset > len(self.markdown):
                raise ValueError("external-source link occurrence exceeds projection")
            if occurrence.start_offset < previous_end:
                raise ValueError("external-source link occurrences must not overlap")
            previous_end = occurrence.end_offset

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
    model_text: str
    search_text: str
    start_offset: int
    end_offset: int
    references: tuple[ExternalSourceReference, ...] = ()
    is_oversized: bool = False
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.chunk_key or not self.represented_section_keys:
            raise ValueError("search chunks require a key and represented sections")
        if not self.canonical_text.strip():
            raise ValueError("search chunk canonical_text must not be blank")
        if not self.model_text.strip():
            raise ValueError("search chunk model_text must not be blank")
        if not self.search_text.strip():
            raise ValueError("search chunk search_text must not be blank")
        if self.start_offset < 0 or self.end_offset <= self.start_offset:
            raise ValueError("search chunk offsets must form a positive span")

    @property
    def stable_chunk_key(self) -> str:
        """Storage-oriented alias for the public chunk identity."""

        return self.chunk_key
