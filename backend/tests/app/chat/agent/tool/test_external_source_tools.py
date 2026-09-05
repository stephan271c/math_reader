from __future__ import annotations

import logging
from dataclasses import replace
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock
from urllib.parse import unquote_plus, urlsplit
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db import models as _db_models  # noqa: F401 - registers ORM relationships
from app.chat.agent.tool.external_sources import (
    external_source_read_impl,
    external_source_search_impl,
)
from app.chat.agent.tool.types import external_source_artifact_entry
from app.core.config import Settings
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.catalog import stored_reference_catalog
from app.external_sources.citations import ExternalSourceCitationRefAllocator
from app.external_sources.contracts import (
    EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
    ExternalSourceChunkingConfig,
    ExternalSourceEvidence,
    ExternalSourceReadReference,
    ExternalSourceReference,
)
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSource,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
)
from app.external_sources.read_limits import EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS
from app.external_sources.parsing import parse_nlab_document, parse_stacks_document
from app.external_sources.display_markdown import (
    render_external_source_display_markdown,
)
from app.external_sources.references import resolve_document_links
from app.external_sources.repository import (
    ExternalSourceRepository,
)
from app.external_sources.retrieval import (
    ExternalSourceMatchKind,
    ExternalSourceRetrievalInvariantError,
    ExternalSourceRetrievalService,
    ExternalSourceSearchResult,
    _project_bm25_result,
)
from app.external_sources.errors import (
    ExternalSourceInvariantError,
    ExternalSourceUnavailableError,
)
from app.external_sources.service import (
    EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS,
    ExternalSourceDiagnosticContext,
    ExternalSourceHandleError,
    ExternalSourceNotFoundError,
    encode_article_id,
    _line_window_character_span,
    _markdown_fence_spans,
    _markdown_math_spans,
    _markdown_protected_spans,
    _render_fetch_display_markdown,
    _bounded_display_markdown,
    _bounded_search_display_markdown,
    _search_items,
)
from app.rag.embeddings import EmbeddingModelCache, EmbeddingModelFactory


class _UnitSessionContext:
    def __init__(self, session: AsyncSession | None = None) -> None:
        self.session = session or AsyncMock(spec=AsyncSession)

    async def __aenter__(self) -> AsyncSession:
        return self.session

    async def __aexit__(self, *_args: object) -> None:
        return None


def _unit_session_factory() -> _UnitSessionContext:
    return _UnitSessionContext()


def _unit_session_factory_for(session: AsyncSession):
    return lambda: _UnitSessionContext(session)


def _result(*, source: ExternalSource, public_key: str) -> ExternalSourceSearchResult:
    del public_key
    canonical_text = "Exact [[source|source-derived]] passage."
    return ExternalSourceSearchResult(
        source=source,
        source_rank=1,
        match_kind=ExternalSourceMatchKind.BM25,
        source_key="internal/path.tex",
        section_tag="Z0HT" if source is ExternalSource.STACKS else None,
        title="Exact title",
        canonical_url=(
            "https://stacks.math.columbia.edu/tag/Z0HT"
            if source is ExternalSource.STACKS
            else "https://ncatlab.org/nlab/show/Exact+title"
        ),
        chunk_key="private-chunk-id",
        section_keys=("private-section-key",),
        kind="lemma",
        heading_path=("Private heading",),
        offset=7,
        canonical_text=canonical_text,
        model_text="Exact source-derived passage.",
        display_markdown="Exact **source-derived** passage.",
        start_offset=0,
        end_offset=len(canonical_text),
        canonical_source_length=len(canonical_text),
        document_id=uuid4(),
        content_hash="a" * 64,
    )


def _native_reference(document: ExternalSourceDocument) -> str:
    if document.source == "nlab":
        return unquote_plus(
            urlsplit(document.canonical_url).path.removeprefix("/nlab/show/")
        )
    return document.source_key


def _stored_search_chunk(
    document: ExternalSourceDocument,
    *,
    chunk_key: str,
    start_offset: int,
    end_offset: int,
    display_markdown: str,
    kind: str = "paragraph",
) -> ExternalSourceSearchChunk:
    return ExternalSourceSearchChunk(
        document=document,
        chunk_key=chunk_key,
        represented_section_keys=[],
        kind=kind,
        heading_path=[],
        model_text=document.markdown[start_offset:end_offset],
        display_markdown=display_markdown,
        search_text=chunk_key,
        start_offset=start_offset,
        end_offset=end_offset,
        embedding=None,
    )


async def test_search_items_preserve_ordered_model_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = replace(
        _result(source=ExternalSource.NLAB, public_key="42"),
        source_key="pages/42/content.md",
        chunk_key="first",
    )
    duplicate = replace(first, chunk_key="duplicate")
    location = ExternalSourceReadReference(
        source="nlab",
        reference="pages/42/content.md",
        offset=1,
    )

    async def locations(_session, references):
        return dict.fromkeys(references, location)

    monkeypatch.setattr(
        "app.external_sources.service._read_reference_locations", locations
    )

    items = await _search_items(
        AsyncMock(spec=AsyncSession),
        [first, duplicate],
        ("source-1", "source-2"),
    )

    assert [item.text for item in items] == [first.model_text, duplicate.model_text]


def test_fetch_line_window_span_preserves_crlf_and_truncated_prefixes() -> None:
    markdown = "first\r\nsecond\r\nthird"

    assert _line_window_character_span(
        markdown,
        start_line=1,
        end_line=2,
        truncated_by="line_limit",
        canonical_text="first\nsecond",
    ) == (0, 13)
    assert _line_window_character_span(
        markdown,
        start_line=2,
        end_line=2,
        truncated_by="total_chars",
        canonical_text="sec",
    ) == (7, 10)


def test_markdown_fence_scanner_uses_line_state_for_renderer_labels() -> None:
    class PrefixSliceRejectingString(str):
        def __getitem__(self, key: int | slice) -> str:
            if isinstance(key, slice) and key.start is None:
                raise AssertionError("fence labels must not rescan a text prefix")
            return super().__getitem__(key)

    labels = ("*Code example:*", "*Diagram:*", "*TeX definition:*")
    parts: list[str] = []
    expected: list[tuple[int, int]] = []
    offset = 0
    for index in range(250):
        line_ending = "\r\n" if index % 2 else "\n"
        label = labels[index % len(labels)]
        if index % 4 == 3:
            prefix = f"{label}{line_ending}ordinary line{line_ending}"
            owned_label_length = 0
        else:
            blank_line = line_ending if index % 5 == 0 else ""
            prefix = f"  {label}  {line_ending}{blank_line}"
            owned_label_length = len(prefix)
        fence = f"```tex{line_ending}body {index}{line_ending}```{line_ending}"
        parts.extend((prefix, fence))
        fence_start = offset + len(prefix)
        expected.append(
            (
                fence_start - owned_label_length,
                fence_start + len(fence),
            )
        )
        offset += len(prefix) + len(fence)

    markdown = PrefixSliceRejectingString("".join(parts))

    assert _markdown_fence_spans(markdown) == tuple(expected)


def test_markdown_math_scanner_advances_through_ordered_code_spans() -> None:
    class CountingBlockedSpans(tuple[tuple[int, int], ...]):
        accessed_indices: list[int]

        def __new__(cls, spans: list[tuple[int, int]]):
            instance = super().__new__(cls, spans)
            instance.accessed_indices = []
            return instance

        def __iter__(self):
            raise AssertionError("ordered blocked spans must not be rescanned")

        def __getitem__(self, index: int):
            self.accessed_indices.append(index)
            return super().__getitem__(index)

    parts = ["$before "]
    blocked_spans: list[tuple[int, int]] = []
    offset = len(parts[0])
    for index in range(250):
        code = f"`protected ${index}$`"
        parts.append(code)
        blocked_spans.append((offset, offset + len(code)))
        offset += len(code)
        separator = f" ordinary \\$ {index} "
        parts.append(separator)
        offset += len(separator)
    parts.append("after$")
    markdown = "".join(parts)
    blocked = CountingBlockedSpans(blocked_spans)

    assert _markdown_math_spans(markdown, blocked=blocked) == ((0, len(markdown)),)
    assert len(blocked.accessed_indices) < 12 * len(blocked_spans)
    assert set(blocked.accessed_indices) == set(range(len(blocked_spans)))


def test_markdown_protected_scanner_keeps_code_dollars_inert() -> None:
    inline = "`inline $5 and $$display$$`"
    fence = "```tex\n$fenced$ and $$also fenced$$\n```\n"
    markdown = f"{inline}\n{fence}$real$ and $$display$$"
    inline_end = len(inline)
    fence_start = inline_end + 1
    fence_end = fence_start + len(fence)
    real_start = fence_end
    display_start = markdown.index("$$display$$", real_start)

    assert _markdown_protected_spans(markdown) == (
        (0, inline_end),
        (fence_start, fence_end),
        (real_start, real_start + len("$real$")),
        (display_start, display_start + len("$$display$$")),
    )


def test_search_display_bound_does_not_slice_through_math() -> None:
    prose = "ordinary 100% prose "
    prefix = prose + "x" * (EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS - len(prose) - 3)
    display = f"{prefix}$abcdef$ trailing"

    bounded = _bounded_search_display_markdown(display)

    assert bounded == prefix
    assert len(bounded) <= EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS


@pytest.mark.parametrize("delimiter", ["$", "$$"])
def test_search_display_bound_retreats_before_complete_math(delimiter: str) -> None:
    prefix = "x" * (EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS - 2)
    display = f"{prefix}{delimiter}abcdef{delimiter} trailing"

    bounded = _bounded_search_display_markdown(display)

    assert bounded == prefix


def test_search_display_bound_marks_oversized_leading_math() -> None:
    display = f"${'x' * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS}$ trailing"

    bounded = _bounded_search_display_markdown(display)

    assert "Preview omitted" in bounded
    assert len(bounded) <= EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS


@pytest.mark.parametrize(
    "source",
    [
        "\\unknown{" + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS) + "}",
        "\\unknown{before ````` "
        + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS)
        + " after}",
    ],
)
def test_search_display_bound_does_not_slice_renderer_tex_fallback(source: str) -> None:
    display = render_external_source_display_markdown("stacks", source)
    assert len(display) > EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS

    bounded = _bounded_search_display_markdown(display)

    assert "Preview omitted" in bounded
    assert "`" not in bounded


def test_search_display_bound_does_not_slice_ordinary_inline_code() -> None:
    prefix = "Visible preview. "
    code = "`" + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS) + "`"

    bounded = _bounded_search_display_markdown(prefix + code)

    assert bounded == prefix.rstrip()


def test_search_display_bound_ignores_escaped_literal_before_inline_code() -> None:
    prefix = r"Visible escaped \` literal. "
    code = "`" + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS) + "`"

    bounded = _bounded_search_display_markdown(prefix + code)

    assert bounded == prefix.rstrip()


def test_search_display_bound_accepts_escaped_looking_inline_closer() -> None:
    prefix = "Visible preview. "
    code = "`" + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS) + r"\`"

    bounded = _bounded_search_display_markdown(prefix + code)

    assert bounded == prefix.rstrip()


def test_search_display_bound_protects_tex_fallback_after_escaped_backtick() -> None:
    prefix = r"Visible escaped \` literal. "
    source = r"\unknown{" + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS) + "}"
    fallback = render_external_source_display_markdown("stacks", source)
    assert fallback.startswith("`")

    bounded = _bounded_search_display_markdown(prefix + fallback)

    assert bounded == prefix.rstrip()


def test_search_display_bound_keeps_code_dollars_inert_for_following_math() -> None:
    code = "`price is $5` "
    prose = "x" * (EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS - len(code) - 10)
    display = code + prose + "$formula crossing the bound$"

    bounded = _bounded_search_display_markdown(display)

    assert bounded == (code + prose).rstrip()


def test_search_display_bound_keeps_dollars_in_code_inert_after_escaped_tick() -> None:
    prefix = r"Escaped \` literal and `price is $5` "
    prose = "x" * (EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS - len(prefix) - 10)
    display = prefix + prose + "$formula crossing the bound$"

    bounded = _bounded_search_display_markdown(display)

    assert bounded == (prefix + prose).rstrip()


@pytest.mark.parametrize(
    ("prefix", "protected"),
    [
        ("$math$ ", "`code`"),
        ("`code` ", "$math$"),
    ],
)
def test_search_display_bound_preserves_adjacent_code_and_math(
    prefix: str, protected: str
) -> None:
    filler = "x" * (
        EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS - len(prefix) - len(protected) + 1
    )

    bounded = _bounded_search_display_markdown(prefix + filler + protected)

    assert bounded == (prefix + filler).rstrip()


def test_search_display_bound_keeps_inline_code_ending_at_bound() -> None:
    code = "`complete`"
    prefix = "x" * (EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS - len(code))

    bounded = _bounded_search_display_markdown(prefix + code + " trailing")

    assert bounded == prefix + code


def test_fetch_display_bound_does_not_slice_inline_code() -> None:
    fetch_bound = EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS
    prefix = r"Visible fetch preview with escaped \` literal. "
    code = "`` " + ("x" * fetch_bound) + "` ``"

    bounded = _bounded_display_markdown(prefix + code, max_code_points=fetch_bound)

    assert bounded == prefix.rstrip()


def test_search_display_bound_replaces_labeled_leading_fallback() -> None:
    source = (
        "\\begin{verbatim}"
        + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS)
        + "\\end{verbatim}"
    )
    display = render_external_source_display_markdown("stacks", source)
    assert display.startswith("*Code example:*\n```tex")

    bounded = _bounded_search_display_markdown(display)

    assert "Preview omitted" in bounded
    assert "Code example" not in bounded


def test_search_display_bound_retreats_before_long_tilde_fence() -> None:
    prefix = "Visible preview.\n\n"
    fence = "~~~~~tex\n" + ("x" * EXTERNAL_SOURCE_SEARCH_RESULT_MAX_CHARS) + "\n~~~~~"

    bounded = _bounded_search_display_markdown(prefix + fence)

    assert bounded == prefix.rstrip()


def test_fetch_preview_limit_matches_line_window_public_contract() -> None:
    assert EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS == (
        EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS
    )


async def test_fetch_display_projection_composes_persisted_chunk_rows() -> None:
    document = ExternalSourceDocument(
        source="nlab",
        source_key="page.md",
        title="Page",
        canonical_url="https://ncatlab.org/nlab/show/Page",
        markdown="exact",
        sections=[],
    )
    session = AsyncMock(spec=AsyncSession)
    session.execute.return_value = SimpleNamespace(
        all=lambda: [("first", "FIRST"), ("second", "SECOND")]
    )

    display = await _render_fetch_display_markdown(
        session,
        document=document,
        source=ExternalSource.NLAB,
        start_offset=1,
        canonical_text="xac",
    )

    assert display == "FIRST\n\nSECOND"


async def test_fetch_display_projection_rejects_blank_persisted_chunk() -> None:
    document = ExternalSourceDocument(
        source="nlab",
        source_key="page.md",
        title="Page",
        canonical_url="https://ncatlab.org/nlab/show/Page",
        markdown="exact",
        sections=[],
    )
    session = AsyncMock(spec=AsyncSession)
    session.execute.return_value = SimpleNamespace(all=lambda: [("corrupt", "  ")])

    with pytest.raises(ExternalSourceInvariantError, match="blank display Markdown"):
        await _render_fetch_display_markdown(
            session,
            document=document,
            source=ExternalSource.NLAB,
            start_offset=0,
            canonical_text="exact",
        )


async def test_search_propagates_missing_chunk_invariant_as_fatal(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def fake_search(self, _query, *, sources, limit_per_source):
        del self, limit_per_source
        if sources == (ExternalSource.NLAB,):
            raise ExternalSourceRetrievalInvariantError("missing indexed chunk")
        return []

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", fake_search)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )
    with caplog.at_level(logging.ERROR, logger="app.external_sources.service"):
        with pytest.raises(
            ExternalSourceRetrievalInvariantError, match="missing indexed"
        ):
            await external_source_search_impl(
                session_factory=_unit_session_factory,  # type: ignore[arg-type]
                query="synthetic query",
                sources=("nlab", "stacks"),
            )

    failure_records = [
        record
        for record in caplog.records
        if record.name == "app.external_sources.service"
        and record.levelno == logging.ERROR
    ]
    assert len(failure_records) == 1
    assert "error_type=ExternalSourceRetrievalInvariantError" in caplog.text


async def test_search_isolates_declared_unavailability_with_minimal_status(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    healthy = _result(source=ExternalSource.STACKS, public_key="Z0HT")
    provider_calls = 0

    class _TransientThenHealthyModel:
        def encode(self, _value, **_kwargs):
            nonlocal provider_calls
            provider_calls += 1
            if provider_calls == 1:
                raise ConnectionResetError("private provider endpoint")
            return SimpleNamespace(tolist=lambda: [0.25, 0.75])

    async def fake_search_source(self, *, query, query_vec, source, limit):
        del self, query, query_vec, limit
        assert source is ExternalSource.STACKS
        return [healthy]

    settings = Settings(
        _env_file=None,
        pgvector_dimensions=2,
        embedding_query_prompt_name="",
    )
    embedding_runtime = EmbeddingModelCache(
        settings,
        model_factory=cast(
            EmbeddingModelFactory,
            lambda *_args: _TransientThenHealthyModel(),
        ),
    )

    monkeypatch.setattr(
        ExternalSourceRetrievalService,
        "_search_source",
        fake_search_source,
    )
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )

    with caplog.at_level(logging.ERROR, logger="app.external_sources.service"):
        content, artifact = await external_source_search_impl(
            session_factory=_unit_session_factory,  # type: ignore[arg-type]
            query="synthetic query",
            sources=("nlab", "stacks"),
            settings=settings,
            embedding_runtime=embedding_runtime,
            diagnostic_context=ExternalSourceDiagnosticContext(
                request_id="req-1918",
                project_id="project-1918",
                thread_id="thread-1918",
                turn_id="turn-1918",
                tool_call_id="tool-1918",
            ),
        )

    assert content["sources"][0] == {
        "source": "nlab",
        "status": "error",
        "results": [],
    }
    healthy_group = content["sources"][1]
    assert healthy_group["source"] == "stacks"
    assert healthy_group["status"] == "success"
    result = healthy_group["results"][0]
    assert result["title"] == "Exact title"
    assert result["text"] == "Exact source-derived passage."
    assert result["linked_articles"] == []
    assert result["source_ref"] == "ext_001"
    assert result["reference"] == "internal/path.tex"
    assert result["source"] == "stacks"
    assert len(artifact["entries"]) == 1
    failure_records = [
        record
        for record in caplog.records
        if record.name == "app.external_sources.service"
        and record.levelno == logging.ERROR
    ]
    assert len(failure_records) == 1
    assert "error_type=ExternalSourceUnavailableError" in caplog.text
    assert "request_id=req-1918" in caplog.text
    assert "tool_call_id=tool-1918" in caplog.text
    assert (
        "error_types=ExternalSourceUnavailableError>"
        "EmbeddingTemporarilyUnavailableError>ConnectionResetError"
    ) in caplog.text
    assert "test_external_source_tools.encode" in caplog.text
    assert "private provider endpoint" not in caplog.text
    assert provider_calls == 2


async def test_local_search_refs_are_unique_across_tool_calls_and_match_artifacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_search(self, _query, *, sources, limit_per_source):
        del self, limit_per_source
        return [_result(source=sources[0], public_key="unused")]

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", fake_search)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )
    allocator = ExternalSourceCitationRefAllocator()

    first_content, first_artifact = await external_source_search_impl(
        session_factory=_unit_session_factory,  # type: ignore[arg-type]
        query="sheaf",
        sources=("nlab",),
        source_ref_allocator=allocator,
    )
    second_content, second_artifact = await external_source_search_impl(
        session_factory=_unit_session_factory,  # type: ignore[arg-type]
        query="descent",
        sources=("stacks",),
        source_ref_allocator=allocator,
    )

    assert first_content["sources"][0]["results"][0]["source_ref"] == "ext_001"
    assert second_content["sources"][0]["results"][0]["source_ref"] == "ext_002"
    assert first_artifact["entries"][0]["source_ref"] == "ext_001"
    assert second_artifact["entries"][0]["source_ref"] == "ext_002"
    assert first_artifact["entries"][0]["start_offset"] == 0
    assert first_artifact["entries"][0]["end_offset"] == len(
        first_artifact["entries"][0]["canonical_text"]
    )


@pytest.mark.parametrize("failure_type", (FileNotFoundError, PermissionError))
async def test_search_keeps_non_transient_embedding_os_failures_fatal(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure_type: type[OSError],
) -> None:
    failure = failure_type("private local model path")

    class _DefectiveModel:
        def encode(self, _value, **_kwargs):
            raise failure

    settings = Settings(_env_file=None, embedding_query_prompt_name="")
    embedding_runtime = EmbeddingModelCache(
        settings,
        model_factory=cast(
            EmbeddingModelFactory,
            lambda *_args: _DefectiveModel(),
        ),
    )
    search_source = AsyncMock(return_value=[])
    monkeypatch.setattr(
        ExternalSourceRetrievalService,
        "_search_source",
        search_source,
    )
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )
    with caplog.at_level(logging.ERROR, logger="app.external_sources.service"):
        with pytest.raises(failure_type) as exc_info:
            await external_source_search_impl(
                session_factory=_unit_session_factory,  # type: ignore[arg-type]
                query="synthetic query",
                sources=("nlab", "stacks"),
                settings=settings,
                embedding_runtime=embedding_runtime,
            )

    assert exc_info.value is failure
    assert search_source.await_count == 0
    assert "error_type=" + failure_type.__name__ in caplog.text
    assert "private local model path" not in caplog.text


async def test_search_diagnostics_follow_implicit_exception_context(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def provider_context_lookup() -> None:
        diagnostic = "private provider context"
        raise RuntimeError(diagnostic)

    async def fake_search(self, _query, *, sources, limit_per_source):
        del self, sources, limit_per_source
        try:
            provider_context_lookup()
        except RuntimeError:
            raise ExternalSourceUnavailableError("External source is unavailable.")

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", fake_search)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )
    with caplog.at_level(logging.ERROR, logger="app.external_sources.service"):
        content, _artifact = await external_source_search_impl(
            session_factory=_unit_session_factory,  # type: ignore[arg-type]
            query="synthetic query",
            sources=("nlab",),
        )

    assert content["sources"][0] == {
        "source": "nlab",
        "status": "error",
        "results": [],
    }
    assert "error_types=ExternalSourceUnavailableError>RuntimeError" in caplog.text
    assert "provider_context_lookup" in caplog.text
    assert "private provider context" not in caplog.text


@pytest.mark.parametrize("reference", ("", "   "))
async def test_missing_read_reference_is_recoverable_without_error_log(
    caplog: pytest.LogCaptureFixture,
    reference: str,
) -> None:
    with caplog.at_level(logging.ERROR, logger="app.external_sources.service"):
        with pytest.raises(ExternalSourceHandleError):
            await external_source_read_impl(
                session_factory=object(),  # type: ignore[arg-type]
                source="nlab",
                reference=reference,
            )

    assert not [
        record
        for record in caplog.records
        if record.name == "app.external_sources.service"
        and record.levelno == logging.ERROR
    ]


async def test_read_wrong_source_returns_corrective_feedback_then_retry_succeeds(
    session_factory: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
) -> None:
    document = ExternalSourceDocument(
        id=uuid4(),
        source="stacks",
        source_key="duplicate.tex",
        title="Duplicate",
        canonical_url="https://stacks.math.columbia.edu/",
        markdown="text",
        content_hash="a" * 64,
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    with caplog.at_level(logging.ERROR, logger="app.external_sources.service"):
        with pytest.raises(ExternalSourceNotFoundError, match="source.*reference"):
            await external_source_read_impl(
                session_factory=session_factory,
                source="nlab",
                reference=_native_reference(document),
            )
        content, _ = await external_source_read_impl(
            session_factory=session_factory,
            source="stacks",
            reference=_native_reference(document),
        )

    assert content["text"] == "text"
    assert not caplog.records


async def test_fetch_zero_exact_rows_remains_expected_not_found(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = AsyncMock(spec=AsyncSession)
    document = ExternalSourceDocument(
        id=uuid4(),
        source="nlab",
        source_key="pages/stale.md",
        title="Stale",
        canonical_url="https://ncatlab.org/nlab/show/Stale",
        markdown="text",
        content_hash="a" * 64,
        sections=[],
    )
    session.scalar.return_value = None

    with caplog.at_level(logging.ERROR, logger="app.external_sources.service"):
        with pytest.raises(ExternalSourceNotFoundError):
            await external_source_read_impl(
                session_factory=_unit_session_factory_for(session),  # type: ignore[arg-type]
                source=document.source,
                reference=_native_reference(document),
            )

    assert not [
        record
        for record in caplog.records
        if record.name == "app.external_sources.service"
        and record.levelno == logging.ERROR
    ]


@pytest.mark.parametrize("missing_section", (False, True))
async def test_search_omits_transitionally_stale_reference_projection(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    missing_section: bool,
) -> None:
    reference = ExternalSourceReference(
        source="nlab",
        article="pages/missing-target.md",
        title="Private target title",
        section_key="heading:missing" if missing_section else None,
    )
    result = replace(
        _result(source=ExternalSource.NLAB, public_key="unused"),
        references=(reference,),
    )
    session = AsyncMock(spec=AsyncSession)
    session.scalars.return_value = (
        [
            SimpleNamespace(
                source="nlab",
                source_key=reference.article,
                markdown="Lead.",
                sections=[],
            )
        ]
        if missing_section
        else []
    )

    async def fake_search(self, _query, *, sources, limit_per_source):
        del self, sources, limit_per_source
        return [result]

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", fake_search)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )

    with caplog.at_level(logging.ERROR, logger="app.external_sources.service"):
        content, _artifact = await external_source_search_impl(
            session_factory=_unit_session_factory_for(session),  # type: ignore[arg-type]
            query="synthetic query",
            sources=("nlab",),
        )

    assert content["sources"][0]["status"] == "success"
    assert content["sources"][0]["results"][0]["linked_articles"] == []
    assert not [
        record
        for record in caplog.records
        if record.name == "app.external_sources.service"
        and record.levelno == logging.ERROR
    ]
    assert "missing-target" not in caplog.text
    assert "Private target title" not in caplog.text


@pytest.mark.parametrize(
    ("source", "renderer", "renderer_expected"),
    [
        ("nlab", None, False),
        ("stacks", None, False),
        ("wikipedia", None, False),
        ("arxiv", None, True),
        ("arxiv", "official", True),
        ("arxiv", "ar5iv", True),
    ],
)
def test_source_evidence_has_one_exact_artifact_projection(
    source: str,
    renderer: str | None,
    renderer_expected: bool,
) -> None:
    is_located = source in {"nlab", "stacks"}
    canonical_text = "Exact source text $x$."
    canonical_length = len(canonical_text)
    evidence = ExternalSourceEvidence(
        source=source,  # type: ignore[arg-type]
        article_id=f"{source}:article",
        upstream_source_key="upstream-key",
        title="Exact title",
        canonical_url="https://example.test/exact",
        section_label_or_tag="section",
        exact_model_visible_text=canonical_text,
        canonical_text=canonical_text,
        display_markdown=canonical_text,
        result_kind="fetch",
        source_ref="ext_001" if is_located else None,
        start_offset=0 if is_located else None,
        end_offset=canonical_length if is_located else None,
        canonical_source_length=canonical_length if is_located else None,
        renderer=renderer,  # type: ignore[arg-type]
    )

    projected = external_source_artifact_entry(evidence)

    assert projected == {
        "source": source,
        "article_id": f"{source}:article",
        "upstream_source_key": "upstream-key",
        "title": "Exact title",
        "canonical_url": "https://example.test/exact",
        "section_label_or_tag": "section",
        "exact_model_visible_text": "Exact source text $x$.",
        "canonical_text": "Exact source text $x$.",
        "display_markdown": "Exact source text $x$.",
        "result_kind": "fetch",
        **(
            {
                "source_ref": "ext_001",
                "start_offset": 0,
                "end_offset": canonical_length,
                "canonical_source_length": canonical_length,
            }
            if is_located
            else {}
        ),
        **({"renderer": renderer} if renderer_expected else {}),
    }


def test_artifact_handles_remain_internal_canonical_identifiers() -> None:
    source_key = "pages/fixture-sheaf.md"
    article_id = encode_article_id(ExternalSource.NLAB, source_key)

    assert article_id == "nlab:pages%2Ffixture-sheaf.md"
    wikipedia_path = "Fixture_Zeta_widget_(fixture)"
    wikipedia_article_id = encode_article_id("wikipedia", wikipedia_path)
    assert wikipedia_article_id == "wikipedia:Fixture_Zeta_widget_%28fixture%29"


async def test_external_source_search_serializes_direct_read_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stacks = _result(source=ExternalSource.STACKS, public_key="Z0HT")

    class FakeSearchResponse:
        groups = (
            type(
                "Group",
                (),
                {
                    "source": "stacks",
                    "status": "success",
                    "results": (
                        type(
                            "Item",
                            (),
                            {
                                "reference": ExternalSourceReadReference(
                                    source="stacks",
                                    reference=stacks.source_key,
                                    offset=7,
                                ),
                                "title": stacks.title,
                                "text": stacks.model_text,
                                "linked_articles": (),
                                "source_ref": "ext_001",
                            },
                        )(),
                    ),
                },
            )(),
            type(
                "Group",
                (),
                {"source": "nlab", "status": "no_results", "results": ()},
            )(),
        )
        evidence = (
            ExternalSourceEvidence(
                source="stacks",
                article_id="stacks:Z0HT",
                upstream_source_key=stacks.source_key,
                title=stacks.title,
                canonical_url=stacks.canonical_url,
                section_label_or_tag="Z0HT",
                exact_model_visible_text=stacks.model_text,
                canonical_text=stacks.canonical_text,
                display_markdown=stacks.display_markdown,
                result_kind="search",
                source_ref="ext_001",
                start_offset=stacks.start_offset,
                end_offset=stacks.end_offset,
                canonical_source_length=stacks.canonical_source_length,
            ),
        )

    async def fake_search_external_sources(**_kwargs):
        return FakeSearchResponse()

    monkeypatch.setattr(
        "app.chat.agent.tool.external_sources.search_external_sources",
        fake_search_external_sources,
    )
    content, artifact = await external_source_search_impl(
        session_factory=object(),  # type: ignore[arg-type]
        query="descent",
        sources=("stacks", "nlab"),
    )

    result = content["sources"][0]["results"][0]
    assert result["title"] == "Exact title"
    assert result["text"] == "Exact source-derived passage."
    assert result["linked_articles"] == []
    assert result["source_ref"] == "ext_001"
    assert content["sources"][1] == {
        "source": "nlab",
        "status": "no_results",
        "results": [],
    }
    assert result["reference"] == "internal/path.tex"
    assert result["source"] == "stacks"
    assert result["offset"] == 7
    assert "read_ref" not in result
    assert artifact["entries"][0]["canonical_url"] == stacks.canonical_url
    assert artifact["entries"][0]["exact_model_visible_text"] == stacks.model_text
    assert artifact["entries"][0]["canonical_text"] == stacks.canonical_text


@pytest.mark.parametrize("source", ("nlab", "stacks", "wikipedia"))
async def test_external_source_read_continues_and_seeks_with_changed_limits(
    session_factory: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
    source: str,
) -> None:
    document = ExternalSourceDocument(
        source=source,
        source_key="pages/fixture-sheaf.md",
        title="Sheaf",
        canonical_url=(
            "https://stacks.math.columbia.edu/"
            if source == "stacks"
            else "https://ncatlab.org/nlab/show/Fixture+sheaf"
        ),
        markdown=(
            "First [line](https://example.test/raw).\n"
            "Second line.\nThird line.\nFourth line."
        ),
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    allocator = ExternalSourceCitationRefAllocator()
    first, first_artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=document.source,
        reference=_native_reference(document),
        limit=2,
        source_ref_allocator=allocator,
    )
    second, second_artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=document.source,
        reference=_native_reference(document),
        offset=first["next_offset"],
        limit=2,
        source_ref_allocator=allocator,
    )

    assert first["text"] == ("First [line](https://example.test/raw).\nSecond line.")
    assert first["next_offset"] == 3
    assert second["text"] == "Third line.\nFourth line."
    assert second["next_offset"] is None
    assert first_artifact["entries"][0]["exact_model_visible_text"] == first["text"]
    assert second_artifact["entries"][0]["exact_model_visible_text"] == second["text"]
    assert first_artifact["entries"][0]["canonical_text"] == (
        "First [line](https://example.test/raw).\nSecond line."
    )
    assert second_artifact["entries"][0]["canonical_text"] == (
        "Third line.\nFourth line."
    )
    first_entry = first_artifact["entries"][0]
    second_entry = second_artifact["entries"][0]
    expected_keys = {"source", "title", "text", "next_offset"}
    if source == "wikipedia":
        assert "source_ref" not in first_entry
        assert "source_ref" not in second_entry
    else:
        expected_keys.add("source_ref")
        assert first["source_ref"] == first_entry["source_ref"] == "ext_001"
        assert second["source_ref"] == second_entry["source_ref"] == "ext_002"
    assert set(first) == set(second) == expected_keys
    assert first["source"] == second["source"] == source
    assert first_artifact["kind"] == second_artifact["kind"] == "external"
    if source != "wikipedia":
        assert (first_entry["start_offset"], first_entry["end_offset"]) == (
            0,
            len("First [line](https://example.test/raw).\nSecond line."),
        )
        assert (
            document.markdown[second_entry["start_offset"] : second_entry["end_offset"]]
            == "Third line.\nFourth line."
        )
        assert first_entry["canonical_source_length"] == len(document.markdown)
    assert first_entry["display_markdown"] == (
        "First [line](https://example.test/raw).\nSecond line."
    )
    assert "raw must not be fetched" not in str(first)

    forward, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
        offset=4,
        limit=1,
    )
    backward, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
        offset=2,
        limit=1,
    )
    assert forward["text"] == "Fourth line."
    assert forward["next_offset"] is None
    assert backward["text"] == "Second line."
    assert backward["next_offset"] == 3

    with caplog.at_level(logging.ERROR, logger="app.external_sources.service"):
        with pytest.raises(ExternalSourceHandleError, match="4 lines total"):
            await external_source_read_impl(
                session_factory=session_factory,
                source=document.source,
                reference=_native_reference(document),
                offset=5,
            )
    assert not [
        record
        for record in caplog.records
        if record.name == "app.external_sources.service"
        and record.levelno == logging.ERROR
    ]


@pytest.mark.parametrize("source", ("nlab", "stacks", "wikipedia"))
async def test_read_uses_current_content_when_updates_shift_continuation_positions(
    session_factory: async_sessionmaker[AsyncSession],
    source: str,
) -> None:
    document = ExternalSourceDocument(
        source=source,
        source_key="current/article",
        title="Current article",
        canonical_url=(
            "https://stacks.math.columbia.edu/"
            if source == "stacks"
            else "https://ncatlab.org/nlab/show/Current+article"
        ),
        markdown="One.\nTwo.\nThree.\nFour.",
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    first, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
        limit=2,
    )
    assert first["next_offset"] == 3

    async with session_factory() as session:
        stored = await session.get(ExternalSourceDocument, document.id)
        assert stored is not None
        stored.markdown = "Inserted.\nOne.\nTwo changed.\nThree.\nFour."
        stored.content_hash = "b" * 64
        await session.commit()

    continued, artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
        offset=first["next_offset"],
        limit=2,
    )
    assert continued["text"] == "Two changed.\nThree."
    assert continued["next_offset"] == 5
    assert artifact["entries"][0]["canonical_text"] == continued["text"]

    async with session_factory() as session:
        stored = await session.get(ExternalSourceDocument, document.id)
        assert stored is not None
        stored.markdown = "Current only line."
        stored.content_hash = "c" * 64
        await session.commit()

    with pytest.raises(ExternalSourceHandleError, match="1 lines total"):
        await external_source_read_impl(
            session_factory=session_factory,
            source=source,
            reference=_native_reference(document),
            offset=continued["next_offset"],
        )
    restarted, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
    )
    assert restarted["text"] == "Current only line."
    assert restarted["next_offset"] is None


@pytest.mark.parametrize(
    ("source", "source_key", "reference", "canonical_url"),
    (
        (
            "nlab",
            "pages/42/content.md",
            "Café's sheaves (∞)/section",
            "https://ncatlab.org/nlab/show/Caf%C3%A9%27s+sheaves+%28%E2%88%9E%29%2Fsection",
        ),
        (
            "stacks",
            "chapters/Café's sheaves (∞).tex",
            "chapters/Café's sheaves (∞).tex",
            "https://stacks.math.columbia.edu/",
        ),
        (
            "wikipedia",
            "Café's_sheaves_(∞)/section",
            "Café's sheaves (∞)/section",
            "https://en.wikipedia.org/wiki/Caf%C3%A9%27s_sheaves_%28%E2%88%9E%29/section",
        ),
    ),
)
async def test_direct_native_reference_stays_stable_when_display_title_changes(
    session_factory: async_sessionmaker[AsyncSession],
    source: str,
    source_key: str,
    reference: str,
    canonical_url: str,
) -> None:
    document = ExternalSourceDocument(
        source=source,
        source_key=source_key,
        title="Unrelated display title",
        canonical_url=canonical_url,
        markdown="Exact native article.",
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()
    first, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=reference,
    )
    assert first["title"] == "Unrelated display title"
    assert first["text"] == "Exact native article."

    async with session_factory() as session:
        stored = await session.get(ExternalSourceDocument, document.id)
        assert stored is not None
        stored.title = "New display title"
        await session.commit()

    second, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=reference,
    )
    assert second["title"] == "New display title"
    assert second["text"] == first["text"]


async def test_nlab_page_name_cannot_be_shadowed_by_another_pages_mirror_path(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    shadowing = ExternalSourceDocument(
        source="nlab",
        source_key="pages/42/content.md",
        title="Mirror-backed page",
        canonical_url="https://ncatlab.org/nlab/show/Ordinary+page",
        markdown="The ordinary page.",
        sections=[],
    )
    canonical = ExternalSourceDocument(
        source="nlab",
        source_key="pages/99/content.md",
        title="Page with a path-shaped name",
        canonical_url="https://ncatlab.org/nlab/show/pages%2F42%2Fcontent.md",
        markdown="The page whose canonical name looks like a path.",
        sections=[],
    )
    async with session_factory() as session:
        session.add_all([shadowing, canonical])
        await session.commit()

    content, artifact = await external_source_read_impl(
        session_factory=session_factory,
        source="nlab",
        reference="pages/42/content.md",
    )
    assert content["text"] == canonical.markdown
    assert artifact["entries"][0]["upstream_source_key"] == canonical.source_key

    ordinary, _ = await external_source_read_impl(
        session_factory=session_factory,
        source="nlab",
        reference="Ordinary page",
    )
    assert ordinary["text"] == shadowing.markdown

    with pytest.raises(ExternalSourceNotFoundError, match="source.*reference"):
        await external_source_read_impl(
            session_factory=session_factory,
            source="nlab",
            reference="pages/99/content.md",
        )


async def test_read_native_identity_does_not_resolve_duplicate_display_titles(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    documents = [
        ExternalSourceDocument(
            source=source,
            source_key=key,
            title="Coinciding display title",
            canonical_url=url,
            markdown=text,
            sections=[],
        )
        for source, key, url, text in (
            (
                "nlab",
                "pages/one.md",
                "https://ncatlab.org/nlab/show/One",
                "First nLab.",
            ),
            (
                "nlab",
                "pages/two.md",
                "https://ncatlab.org/nlab/show/Two",
                "Second nLab.",
            ),
            ("stacks", "pages/one.md", "https://stacks.math.columbia.edu/", "Stacks."),
            ("wikipedia", "One", "https://en.wikipedia.org/wiki/Synthetic_fixture_one", "Wikipedia."),
        )
    ]
    async with session_factory() as session:
        session.add_all(documents)
        await session.commit()

    for source, reference, text in (
        ("nlab", "One", "First nLab."),
        ("nlab", "Two", "Second nLab."),
        ("stacks", "pages/one.md", "Stacks."),
        ("wikipedia", "One", "Wikipedia."),
    ):
        content, _ = await external_source_read_impl(
            session_factory=session_factory,
            source=source,
            reference=reference,
        )
        assert content["text"] == text
        assert content["source"] == source

    with pytest.raises(ExternalSourceNotFoundError, match="source.*reference"):
        await external_source_read_impl(
            session_factory=session_factory,
            source="nlab",
            reference="Coinciding display title",
        )


async def test_stacks_fetch_keeps_exact_mid_math_read_and_uses_complete_chunk(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = r"""\section{Results}\label{section-results}
\begin{lemma}\label{lemma-balance}
The statement begins before the requested window.
\end{lemma}
\begin{proof}
$$
x = y
$$
The proof ends after the requested window.
\end{proof}
Afterward.
"""
    parsed = parse_stacks_document(
        "balance.tex",
        source,
        tags={"section-results": "ZA00", "lemma-balance": "ZA01"},
    )
    chunks = build_external_source_chunks(
        parsed,
        config=ExternalSourceChunkingConfig(
            soft_min_chars=0,
            soft_max_chars=120,
        ),
    )
    semantic_chunk = next(
        chunk
        for chunk in chunks
        if "The statement begins" in chunk.canonical_text
        and "The proof ends" in chunk.canonical_text
    )
    async with session_factory() as session, session.begin():
        stored = await ExternalSourceRepository(session).replace_document(
            parsed, chunks
        )

    offset = source.splitlines().index("x = y") + 1
    content, artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=stored.source,
        reference=_native_reference(stored),
        offset=offset,
        limit=2,
    )

    entry = artifact["entries"][0]
    exact_canonical = "x = y\n$$"
    assert content["text"] == exact_canonical
    assert content["next_offset"] is not None
    assert entry["exact_model_visible_text"] == content["text"]
    assert entry["canonical_text"] == exact_canonical
    assert source[entry["start_offset"] : entry["end_offset"]] == exact_canonical
    assert entry["display_markdown"] == semantic_chunk.display_markdown
    assert entry["display_markdown"].count("$$") == 2
    assert "The statement begins" in entry["display_markdown"]
    assert "The proof ends" in entry["display_markdown"]
    assert entry["canonical_url"].endswith("/tag/ZA01")
    assert entry["section_label_or_tag"] == "ZA01"


async def test_external_source_read_composes_overlapping_chunks_in_source_order(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    markdown = "first canonical\nnon-searchable bridge\nsecond canonical\nafter"
    document = ExternalSourceDocument(
        source="nlab",
        source_key="pages/two-chunks.md",
        title="Two chunks",
        canonical_url="https://ncatlab.org/nlab/show/Two+chunks",
        markdown=markdown,
        sections=[],
    )
    first_end = len("first canonical")
    second_start = markdown.index("second canonical")
    document.chunks = [
        _stored_search_chunk(
            document,
            chunk_key="first",
            start_offset=0,
            end_offset=first_end,
            display_markdown="FIRST PREVIEW",
        ),
        _stored_search_chunk(
            document,
            chunk_key="second",
            start_offset=second_start,
            end_offset=second_start + len("second canonical"),
            display_markdown="SECOND PREVIEW",
        ),
    ]
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    content, artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=document.source,
        reference=_native_reference(document),
        limit=3,
    )

    entry = artifact["entries"][0]
    exact_canonical = "first canonical\nnon-searchable bridge\nsecond canonical"
    assert entry["display_markdown"] == "FIRST PREVIEW\n\nSECOND PREVIEW"
    assert entry["display_markdown"].count("FIRST PREVIEW") == 1
    assert entry["display_markdown"].count("SECOND PREVIEW") == 1
    assert entry["canonical_text"] == exact_canonical
    assert entry["end_offset"] - entry["start_offset"] == len(exact_canonical)
    assert entry["exact_model_visible_text"] == content["text"]


async def test_external_source_read_uses_stored_paginated_table_header(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    markdown = "Intro.\n| row-a | value |\nOutro."
    document = ExternalSourceDocument(
        source="nlab",
        source_key="pages/table-page.md",
        title="Table page",
        canonical_url="https://ncatlab.org/nlab/show/Table+page",
        markdown=markdown,
        sections=[],
    )
    row_start = markdown.index("| row-a")
    stored_display = "| name | result |\n|---|---|\n| row-a | value |"
    document.chunks = [
        _stored_search_chunk(
            document,
            chunk_key="table:part:2",
            start_offset=row_start,
            end_offset=row_start + len("| row-a | value |"),
            display_markdown=stored_display,
            kind="table",
        )
    ]
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    _content, artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=document.source,
        reference=_native_reference(document),
        offset=2,
        limit=1,
    )

    entry = artifact["entries"][0]
    assert entry["canonical_text"] == "| row-a | value |"
    assert "| name | result |" not in entry["canonical_text"]
    assert entry["display_markdown"] == stored_display


async def test_stacks_fetch_uses_persisted_tagged_proof_owner() -> None:
    document = ExternalSourceDocument(
        id=uuid4(),
        source="stacks",
        source_key="proof.tex",
        title="Proof",
        canonical_url="https://stacks.math.columbia.edu/",
        markdown="statement\nproof",
        content_hash="a" * 64,
        sections=[
            ExternalSourceSection(
                section_key="tag:Z0AA",
                kind="section",
                title="Section",
                heading_path=[],
                parent_key=None,
                ordinal=0,
                start_offset=0,
                end_offset=15,
                tag="Z0AA",
                linked_section_keys=[],
            ),
            ExternalSourceSection(
                section_key="tag:Z0HT",
                kind="tagged_statement",
                title="Lemma",
                heading_path=[],
                parent_key="tag:Z0AA",
                ordinal=1,
                start_offset=0,
                end_offset=9,
                tag="Z0HT",
                linked_section_keys=["tag:Z0HT:proof"],
            ),
            ExternalSourceSection(
                section_key="tag:Z0HT:proof",
                kind="proof",
                title="Proof",
                heading_path=[],
                parent_key="tag:Z0AA",
                ordinal=2,
                start_offset=10,
                end_offset=15,
                tag=None,
                linked_section_keys=["tag:Z0HT"],
            ),
        ],
    )
    session = AsyncMock(spec=AsyncSession)
    session.scalar.return_value = document
    session.execute.return_value = SimpleNamespace(all=lambda: [])

    _content, artifact = await external_source_read_impl(
        session_factory=_unit_session_factory_for(session),  # type: ignore[arg-type]
        source=document.source,
        reference=_native_reference(document),
        offset=2,
        limit=1,
    )

    evidence = artifact["entries"][0]
    assert evidence["canonical_url"] == ("https://stacks.math.columbia.edu/tag/Z0HT")
    assert evidence["section_label_or_tag"] == "Z0HT"


async def test_stacks_fetch_with_unrelated_tags_uses_document_fallback() -> None:
    document_url = "https://stacks.math.columbia.edu/"
    document = ExternalSourceDocument(
        id=uuid4(),
        source="stacks",
        source_key="ambiguous.tex",
        title="Ambiguous",
        canonical_url=document_url,
        markdown="first\nsecond",
        content_hash="a" * 64,
        sections=[
            ExternalSourceSection(
                section_key="tag:Z0AA",
                kind="tagged_statement",
                title="First",
                heading_path=[],
                parent_key=None,
                ordinal=0,
                start_offset=0,
                end_offset=5,
                tag="Z0AA",
                linked_section_keys=[],
            ),
            ExternalSourceSection(
                section_key="tag:Z0BB",
                kind="tagged_statement",
                title="Second",
                heading_path=[],
                parent_key=None,
                ordinal=1,
                start_offset=6,
                end_offset=12,
                tag="Z0BB",
                linked_section_keys=[],
            ),
        ],
    )
    session = AsyncMock(spec=AsyncSession)
    session.scalar.return_value = document
    session.execute.return_value = SimpleNamespace(all=lambda: [])

    _content, artifact = await external_source_read_impl(
        session_factory=_unit_session_factory_for(session),  # type: ignore[arg-type]
        source=document.source,
        reference=_native_reference(document),
        limit=2,
    )

    evidence = artifact["entries"][0]
    assert evidence["canonical_url"] == document_url
    assert evidence["section_label_or_tag"] is None


async def test_external_source_read_locator_preserves_crlf_source_span(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    markdown = "first\r\nsecond\r\nthird"
    document = ExternalSourceDocument(
        source="stacks",
        source_key="crlf.tex",
        title="CRLF",
        canonical_url="https://stacks.math.columbia.edu/tag/Z0AA",
        markdown=markdown,
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    content, artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=document.source,
        reference=_native_reference(document),
        limit=2,
    )

    entry = artifact["entries"][0]
    assert content["text"] == "first\nsecond"
    assert entry["canonical_text"] == "first\r\nsecond"
    assert entry["exact_model_visible_text"] == content["text"]
    assert (
        markdown[entry["start_offset"] : entry["end_offset"]]
        == (entry["canonical_text"])
    )
    assert (entry["start_offset"], entry["end_offset"]) == (0, 13)
    assert entry["canonical_source_length"] == len(markdown)


@pytest.mark.parametrize("source", ("nlab", "stacks", "wikipedia"))
@pytest.mark.parametrize("line_count", (1000, 1001))
async def test_crlf_size_boundary_bounds_model_text_and_preserves_canonical_evidence(
    session_factory: async_sessionmaker[AsyncSession],
    source: str,
    line_count: int,
) -> None:
    lines = ["x" * 49] * line_count
    document = ExternalSourceDocument(
        source=source,
        source_key="crlf-boundary/article",
        title="CRLF boundary",
        canonical_url=(
            "https://stacks.math.columbia.edu/"
            if source == "stacks"
            else "https://ncatlab.org/nlab/show/CRLF+boundary"
        ),
        markdown="\r\n".join(lines),
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    content, artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
        limit=2000,
    )
    entry = artifact["entries"][0]
    assert content["text"] == "\n".join(lines[:1000])
    assert len(content["text"]) == EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS - 1
    assert entry["exact_model_visible_text"] == content["text"]
    assert entry["canonical_text"] == "\r\n".join(lines[:1000])
    assert len(entry["canonical_text"]) > EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS
    assert content["next_offset"] == (1001 if line_count > 1000 else None)
    if source != "wikipedia":
        assert (
            document.markdown[entry["start_offset"] : entry["end_offset"]]
            == entry["canonical_text"]
        )

    if content["next_offset"] is not None:
        final, _ = await external_source_read_impl(
            session_factory=session_factory,
            source=source,
            reference=_native_reference(document),
            offset=content["next_offset"],
            limit=1,
        )
        assert final["text"] == lines[-1]
        assert final["next_offset"] is None


@pytest.mark.parametrize("source", ("nlab", "stacks", "wikipedia"))
async def test_blank_line_window_retains_evidence_and_advances_to_following_content(
    session_factory: async_sessionmaker[AsyncSession],
    source: str,
) -> None:
    document = ExternalSourceDocument(
        source=source,
        source_key="blank-line/article",
        title="Blank line",
        canonical_url=(
            "https://stacks.math.columbia.edu/"
            if source == "stacks"
            else "https://ncatlab.org/nlab/show/Blank+line"
        ),
        markdown="Before.\n\nAfter.",
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    content, artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
        offset=2,
        limit=1,
    )
    entry = artifact["entries"][0]
    assert content["text"] == ""
    assert content["next_offset"] == 3
    assert entry["exact_model_visible_text"] == ""
    assert entry["canonical_text"] == "\n"
    assert entry["display_markdown"].strip()
    if source != "wikipedia":
        assert document.markdown[entry["start_offset"] : entry["end_offset"]] == "\n"

    after, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
        offset=content["next_offset"],
        limit=1,
    )
    assert after["text"] == "After."
    assert after["next_offset"] is None


async def test_external_source_read_projects_resolved_display_markdown(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    target = parse_nlab_document(
        "pages/target/content.md",
        "# Target\nBody.\n",
        title="Target",
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            target, build_external_source_chunks(target)
        )
    async with session_factory() as session:
        catalog = await stored_reference_catalog(session)
    source = resolve_document_links(
        parse_nlab_document(
            "pages/source/content.md",
            "See [[Target|the result]] and \\(x+y\\).\n",
            title="Source",
        ),
        catalog,
    )
    async with session_factory() as session, session.begin():
        stored_source = await ExternalSourceRepository(session).replace_document(
            source, build_external_source_chunks(source)
        )

    content, artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=stored_source.source,
        reference=_native_reference(stored_source),
        limit=1,
    )

    entry = artifact["entries"][0]
    assert content["text"].startswith("See [[Target|the result]]")
    assert (
        "[the result](https://ncatlab.org/nlab/show/Target)"
        in entry["display_markdown"]
    )
    assert "$x+y$" in entry["display_markdown"]


async def test_external_source_read_bounds_composed_chunk_display_markdown(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    canonical_text = "<x>" * 6_000
    stored_display = render_external_source_display_markdown("nlab", canonical_text)
    assert len(canonical_text) < EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS
    assert len(stored_display) > EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS
    document = ExternalSourceDocument(
        source="nlab",
        source_key="pages/expanded-preview.md",
        title="Expanded preview",
        canonical_url="https://ncatlab.org/nlab/show/Expanded+preview",
        markdown=canonical_text,
        sections=[],
    )
    document.chunks = [
        _stored_search_chunk(
            document,
            chunk_key="oversized-display",
            start_offset=0,
            end_offset=len(canonical_text),
            display_markdown=stored_display,
        )
    ]
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    _content, artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=document.source,
        reference=_native_reference(document),
        limit=1,
    )

    entry = artifact["entries"][0]
    assert entry["canonical_text"] == canonical_text
    assert entry["end_offset"] - entry["start_offset"] == len(canonical_text)
    assert entry["display_markdown"].strip()
    assert len(entry["display_markdown"]) <= (
        EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS
    )


@pytest.mark.parametrize("source", ("nlab", "stacks", "wikipedia"))
async def test_external_source_read_size_bound_continues_at_first_unread_line(
    session_factory: async_sessionmaker[AsyncSession],
    source: str,
) -> None:
    lines = [
        character * (EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS // 2) for character in "abc"
    ]
    document = ExternalSourceDocument(
        source=source,
        source_key="bounded/article",
        title="Bounded article",
        canonical_url=(
            "https://stacks.math.columbia.edu/"
            if source == "stacks"
            else "https://ncatlab.org/nlab/show/Bounded+article"
        ),
        markdown="\n".join(lines),
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    first, first_artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
        limit=3,
    )
    assert first["text"] == lines[0]
    assert first["next_offset"] == 2
    assert first_artifact["entries"][0]["canonical_text"] == lines[0]

    second, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
        offset=first["next_offset"],
        limit=3,
    )
    assert second["text"] == lines[1]
    assert second["next_offset"] == 3


async def test_external_source_read_marks_and_consumes_an_overlong_line(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    overlong_line = "x" * (EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS + 1000)
    document = ExternalSourceDocument(
        source="nlab",
        source_key="pages/long.md",
        title="Long",
        canonical_url="https://ncatlab.org/nlab/show/long",
        markdown=f"{overlong_line}\nBeta",
        sections=[],
    )
    unread_suffix_start = EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS
    document.chunks = [
        _stored_search_chunk(
            document,
            chunk_key="visible-prefix",
            start_offset=0,
            end_offset=10,
            display_markdown="VISIBLE PREFIX CHUNK",
        ),
        _stored_search_chunk(
            document,
            chunk_key="unread-suffix",
            start_offset=unread_suffix_start,
            end_offset=unread_suffix_start + 10,
            display_markdown="UNREAD SUFFIX CHUNK",
        ),
    ]
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    first, first_artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=document.source,
        reference=_native_reference(document),
        limit=2,
    )
    assert len(first["text"]) <= EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS
    assert "[line truncated to fit total character limit]" in first["text"]
    assert first["next_offset"] == 2
    canonical = first_artifact["entries"][0]["canonical_text"]
    assert canonical
    assert set(canonical) == {"x"}
    assert not canonical.startswith("00001 | ")
    assert "truncated" not in canonical
    assert first["text"].startswith(canonical)
    assert first_artifact["entries"][0]["exact_model_visible_text"] == first["text"]
    assert first_artifact["entries"][0]["end_offset"] == len(canonical)
    assert first_artifact["entries"][0]["display_markdown"] == ("VISIBLE PREFIX CHUNK")

    second, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=document.source,
        reference=_native_reference(document),
        offset=first["next_offset"],
        limit=1,
    )
    assert second["text"] == "Beta"
    assert second["next_offset"] is None


async def test_resolved_section_link_becomes_article_line_reference(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = ExternalSourceDocument(
        source="nlab",
        source_key="pages/zephyr-nimbus-fixtures/content.md",
        title="Zephyr–Nimbus fixtures",
        canonical_url="https://ncatlab.org/nlab/show/Zephyr-Nimbus+fixture",
        markdown="Lead.\n## Section A\nA.\n## Section B\nB.",
        sections=[
            ExternalSourceSection(
                section_key="heading:section-b",
                kind="heading",
                title="Section B",
                heading_path=["Section B"],
                parent_key=None,
                ordinal=0,
                start_offset=len("Lead.\n## Section A\nA.\n"),
                end_offset=len("Lead.\n## Section A\nA.\n## Section B\nB."),
                tag=None,
                linked_section_keys=[],
            )
        ],
    )
    source = ExternalSourceDocument(
        source="nlab",
        source_key="pages/use/content.md",
        title="Use",
        canonical_url="https://ncatlab.org/nlab/show/Use",
        markdown="See the reference.",
        sections=[],
    )
    async with session_factory() as session:
        session.add_all([target, source])
        await session.commit()

    result = ExternalSourceSearchResult(
        source=ExternalSource.NLAB,
        source_rank=1,
        match_kind=ExternalSourceMatchKind.BM25,
        source_key=source.source_key,
        section_tag=None,
        title=source.title,
        canonical_url=source.canonical_url,
        chunk_key="lead",
        section_keys=(),
        kind="document",
        heading_path=(),
        offset=1,
        canonical_text="See [[Zephyr–Nimbus fixtures#Section B]].",
        model_text="See Zephyr–Nimbus fixtures, section B.",
        display_markdown="See [Zephyr–Nimbus fixtures](https://ncatlab.org/nlab/show/Zephyr%E2%80%93Nimbus+fixtures#Section+B).",
        start_offset=0,
        end_offset=len("See [[Zephyr–Nimbus fixtures#Section B]]."),
        canonical_source_length=len("See [[Zephyr–Nimbus fixtures#Section B]]."),
        references=(
            ExternalSourceReference(
                source="nlab",
                article=target.source_key,
                title=target.title,
                section_key="heading:section-b",
            ),
        ),
    )

    async def fake_search(_self, *_args, **_kwargs):
        return [result]

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", fake_search)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )
    searched, _ = await external_source_search_impl(
        session_factory=session_factory,
        query="reference",
        sources=("nlab",),
    )

    linked = searched["sources"][0]["results"][0]["linked_articles"][0]
    assert linked["title"] == target.title
    assert linked["source"] == "nlab"
    assert linked["reference"] == "Zephyr-Nimbus fixture"
    assert linked["offset"] == 4
    fetched, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=linked["source"],
        reference=linked["reference"],
        offset=linked["offset"],
        limit=2,
    )
    assert fetched["text"] == "## Section B\nB."


async def test_production_tagged_search_reference_fetches_complete_line_window(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = r"""\section{Descent}\label{section-descent}
\begin{lemma}\label{lemma-descent}
Complete statement before the tagged item.
\begin{enumerate}
\item\label{item-detail}Nested tagged detail.
\item Untagged detail.
\end{enumerate}
Complete statement conclusion.
\end{lemma}
\begin{proof}Complete proof.\end{proof}
"""
    parsed = parse_stacks_document(
        "descent.tex",
        source,
        tags={
            "section-descent": "ZE01",
            "lemma-descent": "ZE02",
            "item-detail": "ZE03",
        },
    )
    chunks = build_external_source_chunks(parsed)
    async with session_factory() as session, session.begin():
        stored = await ExternalSourceRepository(session).replace_document(
            parsed, chunks
        )
        await session.refresh(stored, ["reference_edges"])
        lemma_chunk = next(
            chunk
            for chunk in stored.chunks
            if "Complete statement before" in chunk.canonical_text
        )
        projected = _project_bm25_result(
            source=ExternalSource.STACKS,
            chunk=lemma_chunk,
            document=stored,
        )

    async def fake_search(_self, *_args, **_kwargs):
        return [projected]

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", fake_search)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )
    searched, search_artifact = await external_source_search_impl(
        session_factory=session_factory,
        query="Complete statement",
        sources=("stacks",),
    )

    result = searched["sources"][0]["results"][0]
    assert result["source"] == "stacks"
    assert result["reference"] == "descent.tex"
    assert result["offset"] == projected.offset
    assert search_artifact["entries"][0]["canonical_url"].endswith("/tag/ZE02")
    search_entry = search_artifact["entries"][0]
    assert search_entry["display_markdown"] == projected.display_markdown
    assert search_entry["exact_model_visible_text"] == projected.model_text

    fetched, fetch_artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=result["source"],
        reference=result["reference"],
        offset=result["offset"],
        limit=20,
    )
    assert "Complete statement before the tagged item." in fetched["text"]
    assert "Nested tagged detail." in fetched["text"]
    assert "Complete proof." in fetched["text"]
    fetch_entry = fetch_artifact["entries"][0]
    assert "**Lemma.**" in fetch_entry["display_markdown"]
    assert "**Proof.**" in fetch_entry["display_markdown"]
    assert fetch_entry["exact_model_visible_text"] == fetched["text"]


async def test_wikipedia_search_and_fetch_use_source_native_article_key(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_key = "Zeta_widget_(fixture)"
    article_id = encode_article_id("wikipedia", source_key)
    canonical_url = "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)"
    markdown = "## Definition\n\nA zeta widget has a fixture key $e$."
    document = ExternalSourceDocument(
        source="wikipedia",
        source_key=source_key,
        title="Zeta widget (fixture)",
        canonical_url=canonical_url,
        markdown=markdown,
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    search_result = ExternalSourceSearchResult(
        source=ExternalSource.WIKIPEDIA,
        source_rank=1,
        match_kind=ExternalSourceMatchKind.HYBRID,
        source_key=source_key,
        section_tag=None,
        title=document.title,
        canonical_url=canonical_url,
        chunk_key="zeta-widget-definition",
        section_keys=(),
        kind="section",
        heading_path=("Definition",),
        offset=1,
        canonical_text="A group has an associative operation and identity.",
        model_text="A group has an associative operation and identity.",
        display_markdown="A group has an associative operation and identity.",
        start_offset=0,
        end_offset=len("A group has an associative operation and identity."),
        canonical_source_length=len(
            "A group has an associative operation and identity."
        ),
    )

    async def fake_search(_self, *_args, **_kwargs):
        return [search_result]

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", fake_search)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )
    content, artifact = await external_source_search_impl(
        session_factory=session_factory,
        query="fixture operation key",
        sources=("wikipedia",),
    )

    result = content["sources"][0]["results"][0]
    assert result["source"] == "wikipedia"
    assert result["reference"] == "Zeta widget (fixture)"
    assert result["offset"] == 1
    assert "source_ref" not in result
    assert artifact["entries"][0]["article_id"] == article_id

    fetched, fetch_artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=result["source"],
        reference=result["reference"],
        offset=result["offset"],
        limit=10,
    )
    assert fetched["text"] == ("## Definition\n\nA zeta widget has a fixture key $e$.")
    assert "source_ref" not in fetched
    assert fetch_artifact["entries"][0]["article_id"] == article_id
