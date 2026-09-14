"""Persistence-independent contracts for parsed external external-source material."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.external_sources.citations import CITABLE_EXTERNAL_SOURCES

EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS = 50_000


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
class ExternalSourceIdentitySection:
    """Content-free structural facts that may contribute catalog identities."""

    key: str
    title: str | None = None
    tag: str | None = None
    label: str | None = None


@dataclass(frozen=True, slots=True)
class ExternalSourceIdentityProjection:
    """Persistence-independent catalog contribution discovered from one source."""

    source: str
    source_key: str
    title: str
    sections: tuple[ExternalSourceIdentitySection, ...] = ()
    nlab_aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.source.strip() or not self.source_key.strip():
            raise ValueError("external-source identity projection requires a source")
        if not self.title.strip():
            raise ValueError("external-source identity projection requires a title")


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
    """A source-native resource name and suggested document-relative line."""

    source: Literal["nlab", "stacks", "wikipedia"]
    reference: str
    start_line: int = 1

    def __post_init__(self) -> None:
        if not self.reference.strip():
            raise ValueError("external-source read reference must not be blank")
        if type(self.start_line) is not int or self.start_line < 1:
            raise ValueError("external-source first line must be a positive integer")


@dataclass(frozen=True, slots=True)
class ExternalSourceLinkedReadReference:
    """A titled graph target paired with its exact readable location."""

    title: str
    reference: ExternalSourceReadReference

    def __post_init__(self) -> None:
        if not self.title.strip():
            raise ValueError("external-source linked title must not be blank")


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
    """Explicit model-visible, canonical, and presentation projections.

    Fetch previews may contain complete persisted semantic chunks around an exact
    line read. ``exact_model_visible_text`` keeps LF-normalized model output and
    its possible omission marker; ``canonical_text`` retains the exact raw source
    span, excluding that marker, described by the canonical offsets.
    """

    source: Literal["nlab", "stacks", "wikipedia", "arxiv"]
    article_id: str
    upstream_source_key: str
    title: str
    canonical_url: str
    section_label_or_tag: str | None
    exact_model_visible_text: str
    canonical_text: str
    display_markdown: str
    result_kind: Literal["search", "fetch"]
    source_ref: str | None = None
    start_offset: int | None = None
    end_offset: int | None = None
    canonical_source_length: int | None = None
    renderer: Literal["official", "ar5iv"] | None = None

    def __post_init__(self) -> None:
        if not self.display_markdown.strip():
            raise ValueError("external-source display Markdown must not be blank")
        if (
            len(self.display_markdown)
            > EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS
        ):
            raise ValueError("external-source display Markdown exceeds its limit")
        if self.source not in CITABLE_EXTERNAL_SOURCES:
            return
        if self.source_ref is None or not self.source_ref.strip():
            raise ValueError("local external-source evidence requires a source_ref")
        if (
            type(self.start_offset) is not int
            or type(self.end_offset) is not int
            or type(self.canonical_source_length) is not int
            or not 0
            <= self.start_offset
            < self.end_offset
            <= self.canonical_source_length
        ):
            raise ValueError("local external-source evidence requires a positive span")
        if len(self.canonical_text) != self.end_offset - self.start_offset:
            raise ValueError(
                "local external-source canonical text must match its exact span"
            )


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
    identity_projection: ExternalSourceIdentityProjection | None = None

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

    soft_min_chars: int = 1_000
    soft_max_chars: int = 4_000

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
    display_markdown: str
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
        if not self.display_markdown.strip():
            raise ValueError("search chunk display_markdown must not be blank")
        if not self.search_text.strip():
            raise ValueError("search chunk search_text must not be blank")
        if self.start_offset < 0 or self.end_offset <= self.start_offset:
            raise ValueError("search chunk offsets must form a positive span")

    @property
    def stable_chunk_key(self) -> str:
        """Storage-oriented alias for the public chunk identity."""

        return self.chunk_key
