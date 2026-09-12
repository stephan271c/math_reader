"""Chat-facing adapter over local external-source retrieval and line reading.

Model-visible reads use source-native names and document-relative line offsets.
Artifact identities and retrieval diagnostics stay behind this boundary.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import quote, quote_plus, unquote_plus, urlsplit

from sqlalchemy import Select, select
from sqlalchemy.exc import (
    InterfaceError,
    OperationalError,
)
from sqlalchemy.exc import (
    TimeoutError as SQLAlchemyTimeoutError,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.catalog import stored_reference_catalog
from app.external_sources.citations import (
    CITABLE_EXTERNAL_SOURCES,
    ExternalSourceCitationRefAllocator,
    validate_local_external_source_locator,
)
from app.external_sources.contracts import (
    EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
    ExternalSourceEvidence,
    ExternalSourceLinkedReadReference,
    ExternalSourceReadReference,
    ExternalSourceReference,
)
from app.external_sources.display_markdown import (
    _markdown_inline_code_spans,
    render_external_source_display_markdown,
)
from app.external_sources.errors import (
    ExternalSourceInputError,
    ExternalSourceInvariantError,
    ExternalSourceNotFoundError,
    ExternalSourceUnavailableError,
)
from app.external_sources.models import (
    ExternalSource,
    ExternalSourceDocument,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
)
from app.external_sources.parsing import parse_external_source_file
from app.external_sources.read_limits import (
    EXTERNAL_SOURCE_READ_DEFAULT_LIMIT,
    EXTERNAL_SOURCE_READ_MAX_LIMIT,
)
from app.external_sources.references import (
    resolve_document_links,
)
from app.external_sources.retrieval import (
    ExternalSourceRetrievalService,
    ExternalSourceSearchResult,
    select_stacks_tagged_section,
    stacks_tag_url,
)
from app.external_sources.wikipedia import required_wikipedia_article_path
from app.line_window import LineWindow, render_line_window
from app.rag.embeddings import EmbeddingRuntime

EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS = 10_000
_DISPLAY_MARKDOWN_OMITTED_MARKER = (
    "Preview omitted because the first formatted block exceeds the display limit."
)
_MARKDOWN_FENCE_RE = re.compile(r"^[ \t]{0,3}(?P<marker>`{3,}|~{3,})")
_RENDERER_FENCE_LABEL_RE = re.compile(r"\*(?:Code example|Diagram|TeX definition):\*")
ExternalSourceServiceSource = Literal["nlab", "stacks", "wikipedia"]
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ExternalSourceDiagnosticContext:
    """Bounded request correlation safe to attach to source diagnostics."""

    request_id: str | None = None
    project_id: str | None = None
    thread_id: str | None = None
    turn_id: str | None = None
    tool_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class ExternalSourceSearchItem:
    source_ref: str | None
    reference: ExternalSourceReadReference
    title: str
    text: str
    linked_articles: tuple[ExternalSourceLinkedReadReference, ...] = ()


@dataclass(frozen=True, slots=True)
class ExternalSourceSearchGroup:
    source: ExternalSourceServiceSource
    status: Literal["success", "no_results", "error"]
    results: tuple[ExternalSourceSearchItem, ...]


@dataclass(frozen=True, slots=True)
class ExternalSourceSearchResponse:
    groups: tuple[ExternalSourceSearchGroup, ...]
    evidence: tuple[ExternalSourceEvidence, ...]


@dataclass(frozen=True, slots=True)
class ExternalSourceFetchResponse:
    source: ExternalSourceServiceSource
    title: str
    text: str
    next_offset: int | None
    evidence: ExternalSourceEvidence
    source_ref: str | None


async def search_external_sources(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    query: str,
    sources: tuple[ExternalSourceServiceSource, ...],
    limit_per_source: int,
    settings: Settings | None = None,
    embedding_runtime: EmbeddingRuntime | None = None,
    diagnostic_context: ExternalSourceDiagnosticContext | None = None,
    source_ref_allocator: ExternalSourceCitationRefAllocator | None = None,
) -> ExternalSourceSearchResponse:
    """Search sources in isolated sessions so one source failure stays local."""

    allocator = source_ref_allocator or ExternalSourceCitationRefAllocator()
    groups: list[ExternalSourceSearchGroup] = []
    evidence: list[ExternalSourceEvidence] = []
    for source_name in sources:
        try:
            raw_results, items = await _search_external_source(
                session_factory=session_factory,
                query=query,
                source_name=source_name,
                limit_per_source=limit_per_source,
                settings=settings,
                embedding_runtime=embedding_runtime,
                source_ref_allocator=allocator,
            )
            result_evidence = tuple(
                _search_evidence(
                    result,
                    source_ref=item.source_ref,
                )
                for result, item in zip(raw_results, items, strict=True)
            )
        except ExternalSourceUnavailableError as exc:
            _log_external_source_exception(
                exc,
                source=source_name,
                operation="search",
                diagnostic_context=diagnostic_context,
            )
            groups.append(
                ExternalSourceSearchGroup(
                    source=source_name,
                    status="error",
                    results=(),
                )
            )
            continue
        except ExternalSourceInvariantError as exc:
            _log_external_source_exception(
                exc,
                source=source_name,
                operation="search",
                diagnostic_context=diagnostic_context,
            )
            raise
        except Exception as exc:
            _log_external_source_exception(
                exc,
                source=source_name,
                operation="search",
                diagnostic_context=diagnostic_context,
            )
            raise
        groups.append(
            ExternalSourceSearchGroup(
                source=source_name,
                status="success" if items else "no_results",
                results=items,
            )
        )
        evidence.extend(result_evidence)
    return ExternalSourceSearchResponse(groups=tuple(groups), evidence=tuple(evidence))


async def _search_external_source(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    query: str,
    source_name: ExternalSourceServiceSource,
    limit_per_source: int,
    settings: Settings | None,
    embedding_runtime: EmbeddingRuntime | None,
    source_ref_allocator: ExternalSourceCitationRefAllocator,
) -> tuple[list[ExternalSourceSearchResult], tuple[ExternalSourceSearchItem, ...]]:
    """Search and project one source behind the storage-availability boundary."""

    try:
        async with session_factory() as session:
            raw_results = await ExternalSourceRetrievalService(
                session,
                settings=settings,
                embedding_runtime=embedding_runtime,
            ).search(
                query,
                sources=(ExternalSource(source_name),),
                limit_per_source=limit_per_source,
            )
            refs = (
                source_ref_allocator.reserve(len(raw_results))
                if source_name in CITABLE_EXTERNAL_SOURCES
                else (None,) * len(raw_results)
            )
            items = await _search_items(session, raw_results, refs)
            await session.commit()
            return raw_results, items
    except _TEMPORARY_STORAGE_ERRORS as exc:
        raise ExternalSourceUnavailableError(
            "External-source storage is temporarily unavailable."
        ) from exc


async def fetch_external_source(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    source: ExternalSourceServiceSource,
    reference: str,
    offset: int = 1,
    limit: int = EXTERNAL_SOURCE_READ_DEFAULT_LIMIT,
    diagnostic_context: ExternalSourceDiagnosticContext | None = None,
    source_ref_allocator: ExternalSourceCitationRefAllocator | None = None,
) -> ExternalSourceFetchResponse:
    """Read a one-indexed line window from one locally stored article."""

    try:
        return await _fetch_external_source(
            session_factory=session_factory,
            source=source,
            reference=reference,
            offset=offset,
            limit=limit,
            source_ref_allocator=(
                source_ref_allocator or ExternalSourceCitationRefAllocator()
            ),
        )
    except (ExternalSourceInputError, ExternalSourceNotFoundError):
        # Model-supplied exact-reference mistakes are expected tool feedback, not
        # an operational incident. The registered tool translates them safely.
        raise
    except _TEMPORARY_STORAGE_ERRORS as exc:
        unavailable = ExternalSourceUnavailableError(
            "External-source storage is temporarily unavailable."
        ).with_traceback(exc.__traceback__)
        unavailable.__cause__ = exc
        _log_external_source_exception(
            unavailable,
            source=source,
            operation="fetch",
            diagnostic_context=diagnostic_context,
        )
        raise unavailable from exc
    except Exception as exc:
        _log_external_source_exception(
            exc,
            source=source,
            operation="fetch",
            diagnostic_context=diagnostic_context,
        )
        raise


async def _fetch_external_source(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    source: ExternalSourceServiceSource,
    reference: str,
    offset: int,
    limit: int,
    source_ref_allocator: ExternalSourceCitationRefAllocator,
) -> ExternalSourceFetchResponse:
    """Perform one exact read; the public wrapper owns error classification."""

    if type(limit) is not int or not 1 <= limit <= EXTERNAL_SOURCE_READ_MAX_LIMIT:
        raise ExternalSourceInputError(
            f"External-source limit must be between 1 and {EXTERNAL_SOURCE_READ_MAX_LIMIT}."
        )

    if type(offset) is not int or offset < 1:
        raise ExternalSourceInputError(
            "External-source offset must be a positive one-based line; restart at 1."
        )
    if not isinstance(reference, str) or not reference.strip():
        raise ExternalSourceInputError(
            "Copy an exact source/reference pair from search_external_sources."
        )
    try:
        source_value = ExternalSource(source)
    except ValueError as exc:
        raise ExternalSourceInputError(
            "Copy the matching source/reference pair from search_external_sources."
        ) from exc
    async with session_factory() as session:
        document_query = select(ExternalSourceDocument)
        if source_value is ExternalSource.STACKS:
            document_query = document_query.options(
                selectinload(ExternalSourceDocument.sections)
            )
        # Reads intentionally resolve current content; updates between calls may
        # shift continuation positions. This call uses one loaded representation.
        document = await _resolve_read_document(
            session, document_query, source=source_value, reference=reference
        )
        if document is None:
            raise ExternalSourceNotFoundError(
                "Article not found in the selected source. Copy the exact matching "
                "source/reference pair from search_external_sources and retry."
            )
        if not document.markdown.strip():
            raise ExternalSourceUnavailableError(
                "The article has no readable text. Use another search result or try later."
            )

        window = _read_markdown_lines(document.markdown, offset=offset, limit=limit)
        source_ref = (
            source_ref_allocator.reserve(1)[0]
            if source_value in CITABLE_EXTERNAL_SOURCES
            else None
        )
        start_offset, end_offset = _line_window_character_span(
            document.markdown,
            start_line=offset,
            end_line=window.end_line,
            truncated_by=window.truncated_by,
            canonical_text=window.canonical_text,
        )
        tagged_section = (
            select_stacks_tagged_section(
                document,
                source_span=(start_offset, end_offset),
            )
            if source_value is ExternalSource.STACKS
            else None
        )
        tag = tagged_section.tag if tagged_section is not None else None
        canonical_url = stacks_tag_url(tag) if tag else document.canonical_url
        if source_ref is not None:
            validate_local_external_source_locator(
                source=source_value.value,
                canonical_url=canonical_url,
                start_offset=start_offset,
                end_offset=end_offset,
                canonical_source_length=len(document.markdown),
            )
        canonical_text = document.markdown[start_offset:end_offset]
        # The model uses LF-normalized source lines, including any omission marker.
        # Keep the raw span separately so CRLF evidence remains exact without
        # expanding the already-bounded model output after rendering.
        model_text = window.text
        rendered_display_markdown = (
            await _render_fetch_display_markdown(
                session,
                document=document,
                source=source_value,
                start_offset=start_offset,
                canonical_text=canonical_text,
            )
            if source_ref is not None
            else canonical_text
        )
        display_markdown = _bounded_display_markdown(
            rendered_display_markdown
            if rendered_display_markdown.strip()
            else "(Blank source lines)",
            max_code_points=EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
        )
        evidence = ExternalSourceEvidence(
            source=source_value.value,  # type: ignore[arg-type]
            article_id=encode_article_id(source_value, document.source_key),
            upstream_source_key=document.source_key,
            title=document.title,
            canonical_url=canonical_url,
            section_label_or_tag=tag,
            exact_model_visible_text=model_text,
            canonical_text=canonical_text,
            display_markdown=display_markdown,
            result_kind="fetch",
            source_ref=source_ref,
            start_offset=start_offset if source_ref is not None else None,
            end_offset=end_offset if source_ref is not None else None,
            canonical_source_length=(
                len(document.markdown) if source_ref is not None else None
            ),
        )
        await session.commit()
        return ExternalSourceFetchResponse(
            source=source_value.value,  # type: ignore[arg-type]
            title=document.title,
            text=model_text,
            next_offset=window.next_offset,
            evidence=evidence,
            source_ref=source_ref,
        )


async def read_local_source_markdown(
    *,
    session_factory: async_sessionmaker[AsyncSession],
    source: ExternalSource,
    reference: str,
) -> str | None:
    """Read one exact stored article, without retrieval or citation side effects."""

    try:
        async with session_factory() as session:
            document = await _resolve_read_document(
                session,
                select(ExternalSourceDocument),
                source=source,
                reference=reference,
            )
            return document.markdown if document is not None else None
    except _TEMPORARY_STORAGE_ERRORS as exc:
        raise ExternalSourceUnavailableError(
            "External-source storage is temporarily unavailable."
        ) from exc


async def _resolve_read_document(
    session: AsyncSession,
    document_query: Select[tuple[ExternalSourceDocument]],
    *,
    source: ExternalSource,
    reference: str,
) -> ExternalSourceDocument | None:
    """Resolve unique native identities, never display-title or alias matches."""

    scoped = document_query.where(ExternalSourceDocument.source == source.value)
    if source is ExternalSource.NLAB:
        canonical_url = "https://ncatlab.org/nlab/show/" + quote_plus(reference)
        return await session.scalar(
            scoped.where(ExternalSourceDocument.canonical_url == canonical_url)
        )
    if source is ExternalSource.WIKIPEDIA:
        try:
            source_key = required_wikipedia_article_path(reference.replace(" ", "_"))
        except ValueError as exc:
            raise ExternalSourceInputError(
                "Wikipedia reference must be a canonical article title; copy the "
                "source/reference pair from search_external_sources."
            ) from exc
        return await session.scalar(
            scoped.where(ExternalSourceDocument.source_key == source_key)
        )
    document = await session.scalar(
        scoped.where(ExternalSourceDocument.source_key == reference)
    )
    if document is not None:
        return document
    # Stacks tags are source-owned unique identities in the existing catalog.
    # A tag locates its containing chapter; offset always remains chapter-relative.
    if re.fullmatch(r"[0-9A-Z]{4}", reference):
        return (
            (
                await session.execute(
                    scoped.join(ExternalSourceSection).where(
                        ExternalSourceSection.tag == reference
                    )
                )
            )
            .unique()
            .scalar_one_or_none()
        )
    return None


def _native_read_reference(source: str, source_key: str, canonical_url: str) -> str:
    if source == "nlab":
        return unquote_plus(urlsplit(canonical_url).path.removeprefix("/nlab/show/"))
    if source == "wikipedia":
        return source_key.replace("_", " ")
    return source_key


def encode_article_id(source: ExternalSource | str, source_key: str) -> str:
    source_value = ExternalSource(source)
    source_name = source_value.value
    if source_value is ExternalSource.WIKIPEDIA:
        try:
            source_key = required_wikipedia_article_path(source_key)
        except ValueError as exc:
            raise ExternalSourceInputError(
                "External-source public identity is invalid."
            ) from exc
    elif not source_key.strip():
        raise ExternalSourceInputError("External-source public identity is invalid.")
    return f"{source_name}:{quote(source_key, safe='-._~')}"


async def _search_items(
    session: AsyncSession,
    results: list[ExternalSourceSearchResult],
    source_refs: tuple[str | None, ...],
) -> tuple[ExternalSourceSearchItem, ...]:
    """Project graph targets to directly readable article line locations."""

    internal_references = tuple(
        dict.fromkeys(
            reference for result in results for reference in result.references
        )
    )
    reference_locations = await _read_reference_locations(
        session,
        internal_references,
    )
    items: list[ExternalSourceSearchItem] = []
    for result, source_ref in zip(results, source_refs, strict=True):
        items.append(
            ExternalSourceSearchItem(
                source_ref=source_ref,
                reference=ExternalSourceReadReference(
                    source=result.source.value,  # type: ignore[arg-type]
                    reference=_native_read_reference(
                        result.source.value, result.source_key, result.canonical_url
                    ),
                    offset=result.offset,
                ),
                title=result.title,
                text=result.model_text[:EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS],
                linked_articles=tuple(
                    dict.fromkeys(
                        ExternalSourceLinkedReadReference(
                            title=reference.title,
                            reference=location,
                        )
                        for reference in result.references
                        if (location := reference_locations.get(reference)) is not None
                    )
                ),
            )
        )
    return tuple(items)


def _search_evidence(
    result: ExternalSourceSearchResult,
    *,
    source_ref: str | None,
) -> ExternalSourceEvidence:
    if source_ref is not None:
        validate_local_external_source_locator(
            source=result.source.value,
            canonical_url=result.canonical_url,
            start_offset=result.start_offset,
            end_offset=result.end_offset,
            canonical_source_length=result.canonical_source_length,
        )
        if len(result.canonical_text) != result.end_offset - result.start_offset:
            raise ExternalSourceInvariantError(
                "External-source search text does not match its canonical span."
            )
    return ExternalSourceEvidence(
        source=result.source.value,  # type: ignore[arg-type]
        article_id=encode_article_id(result.source, result.source_key),
        upstream_source_key=result.source_key,
        title=result.title,
        canonical_url=result.canonical_url,
        section_label_or_tag=result.section_tag,
        exact_model_visible_text=result.model_text[
            :EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS
        ],
        canonical_text=result.canonical_text,
        display_markdown=_bounded_search_display_markdown(result.display_markdown),
        result_kind="search",
        source_ref=source_ref,
        start_offset=result.start_offset if source_ref is not None else None,
        end_offset=result.end_offset if source_ref is not None else None,
        canonical_source_length=(
            result.canonical_source_length if source_ref is not None else None
        ),
    )


async def _render_fetch_display_markdown(
    session: AsyncSession,
    *,
    document: ExternalSourceDocument,
    source: ExternalSource,
    start_offset: int,
    canonical_text: str,
) -> str:
    """Project presentation context without widening the exact fetch evidence.

    Local fetches deliberately have asymmetric projections: ``canonical_text`` and
    the evidence offsets describe only the model-visible line window, while the
    preview reuses every persisted semantic chunk intersecting that exact span.
    The fragment renderer is reserved for intentionally unindexed/no-overlap text.
    """

    end_offset = start_offset + len(canonical_text)
    overlapping_chunks = (
        await session.execute(
            select(
                ExternalSourceSearchChunk.chunk_key,
                ExternalSourceSearchChunk.display_markdown,
            )
            .where(
                ExternalSourceSearchChunk.document_id == document.id,
                ExternalSourceSearchChunk.start_offset < end_offset,
                start_offset < ExternalSourceSearchChunk.end_offset,
            )
            .order_by(
                ExternalSourceSearchChunk.start_offset.asc(),
                ExternalSourceSearchChunk.end_offset.asc(),
                ExternalSourceSearchChunk.chunk_key.asc(),
                ExternalSourceSearchChunk.id.asc(),
            )
        )
    ).all()
    if overlapping_chunks:
        for _chunk_key, display_markdown in overlapping_chunks:
            if not display_markdown.strip():
                raise ExternalSourceInvariantError(
                    "Overlapping external-source chunk has blank display Markdown."
                )
        # A blank line is an explicit Markdown block boundary. Keep each stored
        # projection intact because table chunks may carry synthetic header context.
        return "\n\n".join(
            display_markdown for _chunk_key, display_markdown in overlapping_chunks
        )

    if source is ExternalSource.WIKIPEDIA:
        return render_external_source_display_markdown(
            source.value,
            canonical_text,
            start_offset,
        )

    stacks_tags = (
        {
            section.label: section.tag
            for section in document.sections
            if section.label is not None and section.tag is not None
        }
        if source is ExternalSource.STACKS
        else None
    )
    parsed = parse_external_source_file(
        source.value,
        document.source_key,
        document.markdown,
        title=document.title,
        canonical_url=document.canonical_url,
        stacks_tags=stacks_tags,
    )
    resolved = (
        resolve_document_links(parsed, await stored_reference_catalog(session))
        if parsed.link_occurrences
        else parsed
    )
    return render_external_source_display_markdown(
        source.value,
        canonical_text,
        start_offset,
        resolved.link_occurrences,
    )


def _bounded_search_display_markdown(value: str) -> str:
    """Apply the public search bound to emitted display Markdown."""

    return _bounded_display_markdown(
        value,
        max_code_points=EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS,
    )


def _bounded_display_markdown(value: str, *, max_code_points: int) -> str:
    """Bound the renderer's small Markdown surface at a safe output boundary."""

    if type(max_code_points) is not int or max_code_points <= 0:
        raise ValueError("display Markdown bound must be a positive integer")
    if len(value) <= max_code_points:
        return value
    boundary = max_code_points
    for start, end in _markdown_protected_spans(value):
        if start < boundary < end:
            boundary = start
            break
    bounded = value[:boundary].rstrip()
    if bounded.strip():
        return bounded
    if len(_DISPLAY_MARKDOWN_OMITTED_MARKER) <= max_code_points:
        return _DISPLAY_MARKDOWN_OMITTED_MARKER
    return "…"


def _markdown_protected_spans(value: str) -> tuple[tuple[int, int], ...]:
    fences = _markdown_fence_spans(value)
    inline_code = _markdown_inline_code_spans(value, blocked=fences)
    code = tuple(sorted((*fences, *inline_code)))
    math = _markdown_math_spans(value, blocked=code)
    return tuple(sorted((*code, *math)))


def _markdown_fence_spans(value: str) -> tuple[tuple[int, int], ...]:
    spans: list[tuple[int, int]] = []
    opening_start: int | None = None
    opening_character = ""
    opening_length = 0
    preceding_renderer_label_start: int | None = None
    offset = 0
    for line in value.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        match = _MARKDOWN_FENCE_RE.match(content)
        if match is not None:
            marker = match.group("marker")
            if opening_start is None:
                opening_start = (
                    preceding_renderer_label_start
                    if preceding_renderer_label_start is not None
                    else offset
                )
                opening_character = marker[0]
                opening_length = len(marker)
            elif (
                marker[0] == opening_character
                and len(marker) >= opening_length
                and not content[match.end() :].strip()
            ):
                spans.append((opening_start, offset + len(line)))
                opening_start = None
                opening_character = ""
                opening_length = 0
        if content:
            preceding_renderer_label_start = (
                offset if _RENDERER_FENCE_LABEL_RE.fullmatch(content.strip()) else None
            )
        offset += len(line)
    if opening_start is not None:
        spans.append((opening_start, len(value)))
    return tuple(spans)


def _markdown_math_spans(
    value: str,
    *,
    blocked: tuple[tuple[int, int], ...],
) -> tuple[tuple[int, int], ...]:
    spans: list[tuple[int, int]] = []
    blocked_index = 0
    position = 0
    while position < len(value):
        while blocked_index < len(blocked) and blocked[blocked_index][1] <= position:
            blocked_index += 1
        if blocked_index < len(blocked) and blocked[blocked_index][0] <= position:
            position = blocked[blocked_index][1]
            blocked_index += 1
            continue
        if value[position] != "$" or _is_markdown_escaped(value, position):
            position += 1
            continue
        run_length = 2 if value.startswith("$$", position) else 1
        closing = _matching_dollar_delimiter(
            value,
            position + run_length,
            run_length=run_length,
            blocked=blocked,
            blocked_index=blocked_index,
        )
        if closing is None:
            position += run_length
            continue
        spans.append((position, closing))
        position = closing
    return tuple(spans)


def _matching_dollar_delimiter(
    value: str,
    start: int,
    *,
    run_length: int,
    blocked: tuple[tuple[int, int], ...],
    blocked_index: int,
) -> int | None:
    delimiter = "$" * run_length
    position = start
    while (candidate := value.find(delimiter, position)) >= 0:
        while blocked_index < len(blocked) and blocked[blocked_index][1] <= candidate:
            blocked_index += 1
        if blocked_index < len(blocked) and blocked[blocked_index][0] <= candidate:
            position = blocked[blocked_index][1]
            blocked_index += 1
            continue
        after = candidate + run_length
        if run_length == 1 and (
            (candidate > 0 and value[candidate - 1] == "$")
            or (after < len(value) and value[after] == "$")
        ):
            position = after
            continue
        if not _is_markdown_escaped(value, candidate):
            return after
        position = after
    return None


def _is_markdown_escaped(value: str, position: int) -> bool:
    backslashes = 0
    cursor = position - 1
    while cursor >= 0 and value[cursor] == "\\":
        backslashes += 1
        cursor -= 1
    return backslashes % 2 == 1


def _line_window_character_span(
    markdown: str,
    *,
    start_line: int,
    end_line: int,
    truncated_by: Literal["line_limit", "total_chars"] | None,
    canonical_text: str,
) -> tuple[int, int]:
    """Translate normalized display lines to an exact raw-source character span."""

    raw_lines = markdown.splitlines(keepends=True)
    selected = raw_lines[start_line - 1 : end_line]
    if not selected:
        raise ExternalSourceInvariantError(
            "External-source line window does not select canonical source text."
        )
    start_offset = sum(len(line) for line in raw_lines[: start_line - 1])
    normalized_full_window = "\n".join(
        line[: len(line) - _line_separator_length(line)] for line in selected
    )
    if truncated_by == "total_chars" and canonical_text != normalized_full_window:
        # The only partially consumed source line is the first selected line.
        end_offset = start_offset + len(canonical_text)
    else:
        raw_window = "".join(selected)
        trailing_separator_length = _line_separator_length(selected[-1])
        end_offset = start_offset + len(raw_window) - trailing_separator_length
    if end_offset == start_offset:
        # A selected blank line is still exact evidence; retain its line separator.
        end_offset += _line_separator_length(selected[-1])
    if not start_offset < end_offset <= len(markdown):
        raise ExternalSourceInvariantError(
            "External-source line window has an invalid canonical source span."
        )
    return start_offset, end_offset


def _line_separator_length(line: str) -> int:
    if line.endswith("\r\n"):
        return 2
    if line.endswith(("\n", "\r")):
        return 1
    return 0


async def _read_reference_locations(
    session: AsyncSession,
    references: tuple[ExternalSourceReference, ...],
) -> dict[ExternalSourceReference, ExternalSourceReadReference]:
    if not references:
        return {}
    sources = {reference.source for reference in references}
    articles = {reference.article for reference in references}
    documents = list(
        await session.scalars(
            select(ExternalSourceDocument)
            .where(
                ExternalSourceDocument.source.in_(sources),
                ExternalSourceDocument.source_key.in_(articles),
            )
            .options(selectinload(ExternalSourceDocument.sections))
        )
    )
    documents_by_key = {
        (document.source, document.source_key): document for document in documents
    }
    locations: dict[ExternalSourceReference, ExternalSourceReadReference] = {}
    for reference in references:
        document = documents_by_key.get((reference.source, reference.article))
        if document is None:
            continue
        character_offset = 0
        if reference.section_key is not None:
            section = next(
                (
                    item
                    for item in document.sections
                    if item.section_key == reference.section_key
                ),
                None,
            )
            if section is None:
                continue
            character_offset = section.start_offset
        locations[reference] = ExternalSourceReadReference(
            source=reference.source,
            reference=_native_read_reference(
                document.source, document.source_key, document.canonical_url
            ),
            offset=_markdown_line_offset(document.markdown, character_offset),
        )
    return locations


def _markdown_line_offset(markdown: str, character_offset: int) -> int:
    return markdown.count("\n", 0, character_offset) + 1


def _read_markdown_lines(markdown: str, *, offset: int, limit: int) -> LineWindow:
    lines = markdown.splitlines()
    total_lines = len(lines)
    if offset > total_lines:
        raise ExternalSourceInputError(
            f"External-source offset {offset} is beyond the article "
            f"({total_lines} lines total). Choose a one-based offset from 1 to "
            f"{total_lines}, or restart at 1."
        )

    return render_line_window(lines, offset=offset, limit=limit)


_TEMPORARY_STORAGE_ERRORS = (
    InterfaceError,
    OperationalError,
    SQLAlchemyTimeoutError,
)


class _ExternalSourceDiagnosticError(RuntimeError):
    """Safe terminal exception used by the source diagnostic logger."""


def _log_external_source_exception(
    exc: Exception,
    *,
    source: str,
    operation: Literal["search", "fetch"],
    diagnostic_context: ExternalSourceDiagnosticContext | None,
) -> None:
    """Log one correlated failure without formatting dependency exception text."""

    context = diagnostic_context or ExternalSourceDiagnosticContext()
    diagnostic = _ExternalSourceDiagnosticError(
        "External-source operation failed; exception text was suppressed."
    )
    error_type = _bounded_diagnostic_value(type(exc).__name__)
    cause_type = (
        _bounded_diagnostic_value(type(exc.__cause__).__name__)
        if exc.__cause__ is not None
        else "-"
    )
    logger.exception(
        "External-source operation failed. source=%s operation=%s error_type=%s "
        "cause_type=%s request_id=%s project_id=%s thread_id=%s turn_id=%s "
        "tool_call_id=%s error_types=%s stack=%s",
        _bounded_diagnostic_value(source),
        operation,
        error_type,
        cause_type,
        _bounded_diagnostic_value(context.request_id),
        _bounded_diagnostic_value(context.project_id),
        _bounded_diagnostic_value(context.thread_id),
        _bounded_diagnostic_value(context.turn_id),
        _bounded_diagnostic_value(context.tool_call_id),
        ">".join(
            _bounded_diagnostic_value(type(item).__name__)
            for item in _exception_chain(exc)
        ),
        _sanitized_traceback(exc),
        exc_info=(type(diagnostic), diagnostic, None),
    )


def _bounded_diagnostic_value(value: object | None) -> str:
    if value is None:
        return "-"
    return str(value)[:160]


def _sanitized_traceback(exc: Exception) -> str:
    """Retain bounded chained code locations without messages or source lines."""

    remaining_frames = 20
    segments: list[str] = []
    for item in _exception_chain(exc):
        frames: list[str] = []
        traceback = item.__traceback__
        while traceback is not None and remaining_frames > 0:
            frame = traceback.tb_frame
            module_name = _bounded_diagnostic_value(frame.f_globals.get("__name__"))
            function_name = _bounded_diagnostic_value(frame.f_code.co_name)
            frames.append(f"{module_name}.{function_name}:{traceback.tb_lineno}")
            remaining_frames -= 1
            traceback = traceback.tb_next
        type_name = _bounded_diagnostic_value(type(item).__name__)
        segments.append(f"{type_name}[{'>'.join(frames) or '-'}]")
        if remaining_frames == 0:
            break
    return "|".join(segments) or "-"


def _exception_chain(exc: Exception) -> tuple[BaseException, ...]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(chain) < 8:
        chain.append(current)
        seen.add(id(current))
        if current.__cause__ is not None:
            current = current.__cause__
        elif not current.__suppress_context__:
            current = current.__context__
        else:
            current = None
    return tuple(chain)


__all__ = [
    "ExternalSourceFetchResponse",
    "ExternalSourceDiagnosticContext",
    "ExternalSourceInputError",
    "ExternalSourceInvariantError",
    "ExternalSourceNotFoundError",
    "ExternalSourceSearchResponse",
    "ExternalSourceUnavailableError",
    "encode_article_id",
    "fetch_external_source",
    "read_local_source_markdown",
    "search_external_sources",
]
