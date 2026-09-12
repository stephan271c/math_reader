"""Model-content and durable-evidence projection for arXiv research tools."""

from __future__ import annotations

from datetime import date
from typing import Final, Literal, TypedDict

from app.arxiv.research import (
    ArxivHtmlResponseError,
    ArxivHtmlUnavailableError,
    ArxivMetadataResponseError,
    ArxivMetadataUnavailableError,
    ArxivRendererIdentityError,
    ArxivResearchRateLimitedError,
    ArxivReadWindow,
    ArxivReadPositionError,
    ArxivResearchService,
    ArxivResearchServiceError,
    ArxivResponseTooLargeError,
)
from app.chat.agent.tool.types import (
    ExternalSourceToolArtifact,
    ExternalReadSourceToolArtifact,
    ReadSourceModelContent,
    external_source_artifact_entry,
)
from app.external_sources.contracts import ExternalSourceEvidence
from app.chat.virtual_paths import external_virtual_path
from doc_processing.arxiv.research import (
    ArxivAtomParseError,
    ArxivHtmlConversionError,
    ArxivMetadataResult,
    ArxivResearchContractError,
)


ARXIV_SEARCH_RESULT_LIMIT: Final = 5


class ArxivSearchModelResult(TypedDict):
    source: Literal["arxiv"]
    reference: str
    file_path: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published: str
    updated: str


class ArxivSearchModelContent(TypedDict):
    results: list[ArxivSearchModelResult]


def arxiv_tool_error_message(
    error: ArxivResearchContractError | ArxivResearchServiceError,
) -> str:
    """Return bounded model guidance without exposing upstream error details."""

    if isinstance(error, ArxivResearchRateLimitedError):
        return (
            "arXiv is rate limited. Try again later, or use a local or external source."
        )
    if isinstance(
        error,
        (
            ArxivMetadataUnavailableError,
            ArxivMetadataResponseError,
            ArxivAtomParseError,
        ),
    ):
        return (
            "arXiv metadata is temporarily unavailable. Try again later, or use "
            "a local or external source."
        )
    if isinstance(error, ArxivResponseTooLargeError):
        return (
            "The arXiv response exceeded the safe size limit. Narrow the search "
            "or use another source."
        )
    if isinstance(error, ArxivRendererIdentityError):
        return (
            "The arXiv paper text could not be verified. Use the search abstract "
            "or another source."
        )
    if isinstance(
        error,
        (ArxivHtmlUnavailableError, ArxivHtmlResponseError, ArxivHtmlConversionError),
    ):
        return (
            "Readable arXiv paper text is unavailable. Use its search abstract or "
            "another source."
        )
    if isinstance(error, ArxivReadPositionError):
        return str(error)
    if isinstance(error, ArxivResearchContractError):
        return (
            "The arXiv request is invalid. Copy file_path from search_arxiv. "
            "Correct search filters or choose a valid zero-based read_file "
            "offset; restart at offset 0."
        )
    return (
        "arXiv is temporarily unavailable. Try again later, or use a local or "
        "external source."
    )


async def search_arxiv_impl(
    *,
    service: ArxivResearchService,
    query: str,
    authors: tuple[str, ...],
    categories: tuple[str, ...],
    submitted_from: date | None,
    submitted_until: date | None,
) -> tuple[ArxivSearchModelContent, ExternalSourceToolArtifact]:
    """Search official metadata and separate model JSON from durable evidence."""

    from doc_processing.arxiv.research import ArxivSearchQuery

    results = await service.search(
        ArxivSearchQuery(
            query=query,
            authors=authors,
            categories=categories,
            submitted_from=submitted_from,
            submitted_until=submitted_until,
            limit=ARXIV_SEARCH_RESULT_LIMIT,
        )
    )
    return (
        {"results": [_search_model_result(result) for result in results]},
        {
            "entries": [
                external_source_artifact_entry(
                    ExternalSourceEvidence(
                        source="arxiv",
                        article_id=result.versioned_arxiv_id,
                        upstream_source_key=result.versioned_arxiv_id,
                        title=result.title,
                        canonical_url=result.canonical_abstract_url,
                        section_label_or_tag=None,
                        exact_model_visible_text=result.abstract,
                        canonical_text=result.abstract,
                        display_markdown=result.abstract,
                        result_kind="search",
                        renderer=None,
                    )
                )
                for result in results
            ]
        },
    )


async def arxiv_read_impl(
    *,
    service: ArxivResearchService,
    reference: str,
    offset: int = 1,
    limit: int = 200,
) -> tuple[ReadSourceModelContent, ExternalReadSourceToolArtifact]:
    """Read the metadata-resolved current paper and retain exact provenance."""

    result = await service.read_current(
        reference,
        offset=offset,
        limit=limit,
    )
    return _read_model_content(result), {
        "kind": "external",
        "entries": [
            external_source_artifact_entry(
                ExternalSourceEvidence(
                    source="arxiv",
                    article_id=result.versioned_arxiv_id,
                    upstream_source_key=result.versioned_arxiv_id,
                    title=result.title,
                    canonical_url=(
                        f"https://arxiv.org/abs/{result.versioned_arxiv_id}"
                    ),
                    section_label_or_tag=None,
                    exact_model_visible_text=result.text,
                    canonical_text=result.canonical_text,
                    display_markdown=(
                        result.canonical_text
                        if result.canonical_text.strip()
                        else "(Blank source lines)"
                    ),
                    result_kind="fetch",
                    renderer=result.renderer.value,
                )
            )
        ],
    }


def _search_model_result(result: ArxivMetadataResult) -> ArxivSearchModelResult:
    return {
        "source": "arxiv",
        "reference": result.versioned_arxiv_id,
        "file_path": external_virtual_path("arxiv", result.versioned_arxiv_id),
        "title": result.title,
        "authors": list(result.authors),
        "abstract": result.abstract,
        "categories": list(result.categories),
        "published": result.published.isoformat(),
        "updated": result.updated.isoformat(),
    }


def _read_model_content(result: ArxivReadWindow) -> ReadSourceModelContent:
    return {
        "source": "arxiv",
        "title": result.title,
        "text": result.text,
        "next_offset": result.next_offset,
    }


__all__ = [
    "ArxivSearchModelContent",
    "ArxivSearchModelResult",
    "arxiv_tool_error_message",
    "arxiv_read_impl",
    "search_arxiv_impl",
]
