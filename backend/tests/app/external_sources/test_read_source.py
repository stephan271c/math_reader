from __future__ import annotations

import logging
from urllib.parse import unquote_plus, urlsplit
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.external_sources import (
    external_source_read_impl,
    search_external_sources_impl,
)
from app.db import models as _db_models  # noqa: F401 - registers ORM relationships
from app.external_sources.catalog import stored_reference_catalog
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.citations import ExternalSourceCitationRefAllocator
from app.external_sources.contracts import (
    EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
    ExternalSourceChunkingConfig,
    ExternalSourceReference,
)
from app.external_sources.display_markdown import (
    render_external_source_display_markdown,
)
from app.external_sources.models import (
    ExternalSource,
    ExternalSourceDocument,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
)
from app.external_sources.parsing import parse_nlab_document, parse_stacks_document
from app.external_sources.read_limits import EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS
from app.external_sources.references import resolve_document_links
from app.external_sources.repository import (
    ExternalSourceRepository,
)
from app.external_sources.retrieval import (
    ExternalSourceMatchKind,
    ExternalSourceRetrievalService,
    ExternalSourceSearchResult,
    _project_bm25_result,
)
from app.external_sources.service import (
    ExternalSourceInputError,
    ExternalSourceNotFoundError,
    encode_article_id,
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


@pytest.mark.parametrize("source", ("nlab", "stacks", "wikipedia"))
async def test_external_source_read_continues_and_seeks_with_changed_limits(
    session_factory: async_sessionmaker[AsyncSession],
    caplog: pytest.LogCaptureFixture,
    source: str,
) -> None:
    document = ExternalSourceDocument(
        source=source,
        source_key="pages/fixture-sheaf.md",
        title="Fixture sheaf",
        canonical_url={
            "nlab": "https://ncatlab.org/nlab/show/Fixture+sheaf",
            "stacks": "https://stacks.math.columbia.edu/",
            "wikipedia": "https://en.wikipedia.org/wiki/Fixture_sheaf",
        }[source],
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
        start_line=first["next_line"],
        limit=2,
        source_ref_allocator=allocator,
    )

    assert first["text"] == ("First [line](https://example.test/raw).\nSecond line.")
    assert first["next_line"] == 3
    assert second["text"] == "Third line.\nFourth line."
    assert second["next_line"] is None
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
    expected_keys = {"source", "title", "text", "next_line", "source_ref"}
    assert first["source_ref"] == first_entry["source_ref"] == "ext_001"
    assert second["source_ref"] == second_entry["source_ref"] == "ext_002"
    assert set(first) == set(second) == expected_keys
    assert first["source"] == second["source"] == source
    assert first_artifact["kind"] == second_artifact["kind"] == "external"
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
        start_line=4,
        limit=1,
    )
    backward, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
        start_line=2,
        limit=1,
    )
    assert forward["text"] == "Fourth line."
    assert forward["next_line"] is None
    assert backward["text"] == "Second line."
    assert backward["next_line"] == 3

    with caplog.at_level(logging.ERROR, logger="app.external_sources.service"):
        with pytest.raises(ExternalSourceInputError, match="4 lines total"):
            await external_source_read_impl(
                session_factory=session_factory,
                source=document.source,
                reference=_native_reference(document),
                start_line=5,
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
        canonical_url={
            "nlab": "https://ncatlab.org/nlab/show/Current+article",
            "stacks": "https://stacks.math.columbia.edu/",
            "wikipedia": "https://en.wikipedia.org/wiki/Current_article",
        }[source],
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
    assert first["next_line"] == 3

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
        start_line=first["next_line"],
        limit=2,
    )
    assert continued["text"] == "Two changed.\nThree."
    assert continued["next_line"] == 5
    assert artifact["entries"][0]["canonical_text"] == continued["text"]

    async with session_factory() as session:
        stored = await session.get(ExternalSourceDocument, document.id)
        assert stored is not None
        stored.markdown = "Current only line."
        stored.content_hash = "c" * 64
        await session.commit()

    with pytest.raises(ExternalSourceInputError, match="1 lines total"):
        await external_source_read_impl(
            session_factory=session_factory,
            source=source,
            reference=_native_reference(document),
            start_line=continued["next_line"],
        )
    restarted, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
    )
    assert restarted["text"] == "Current only line."
    assert restarted["next_line"] is None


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
                "https://ncatlab.org/nlab/show/Synthetic_fixture_one",
                "First nLab.",
            ),
            (
                "nlab",
                "pages/two.md",
                "https://ncatlab.org/nlab/show/Two",
                "Second nLab.",
            ),
            ("stacks", "pages/one.md", "https://stacks.math.columbia.edu/", "Stacks."),
            ("wikipedia", "Synthetic_fixture_one", "https://en.wikipedia.org/wiki/Synthetic_fixture_one", "Wikipedia."),
        )
    ]
    async with session_factory() as session:
        session.add_all(documents)
        await session.commit()

    for source, reference, text in (
        ("nlab", "Synthetic_fixture_one", "First nLab."),
        ("nlab", "Two", "Second nLab."),
        ("stacks", "pages/one.md", "Stacks."),
        ("wikipedia", "Synthetic_fixture_one", "Wikipedia."),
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

    start_line = source.splitlines().index("x = y") + 1
    content, artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=stored.source,
        reference=_native_reference(stored),
        start_line=start_line,
        limit=2,
    )

    entry = artifact["entries"][0]
    exact_canonical = "x = y\n$$"
    assert content["text"] == exact_canonical
    assert content["next_line"] is not None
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
        start_line=2,
        limit=1,
    )

    entry = artifact["entries"][0]
    assert entry["canonical_text"] == "| row-a | value |"
    assert "| name | result |" not in entry["canonical_text"]
    assert entry["display_markdown"] == stored_display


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
        canonical_url={
            "nlab": "https://ncatlab.org/nlab/show/CRLF+boundary",
            "stacks": "https://stacks.math.columbia.edu/",
            "wikipedia": "https://en.wikipedia.org/wiki/CRLF_boundary",
        }[source],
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
    assert content["next_line"] == (1001 if line_count > 1000 else None)
    assert (
        document.markdown[entry["start_offset"] : entry["end_offset"]]
        == entry["canonical_text"]
    )

    if content["next_line"] is not None:
        final, _ = await external_source_read_impl(
            session_factory=session_factory,
            source=source,
            reference=_native_reference(document),
            start_line=content["next_line"],
            limit=1,
        )
        assert final["text"] == lines[-1]
        assert final["next_line"] is None


@pytest.mark.parametrize("source", ("nlab", "stacks", "wikipedia"))
async def test_blank_line_window_retains_evidence_and_advances_to_following_content(
    session_factory: async_sessionmaker[AsyncSession],
    source: str,
) -> None:
    document = ExternalSourceDocument(
        source=source,
        source_key="blank-line/article",
        title="Blank line",
        canonical_url={
            "nlab": "https://ncatlab.org/nlab/show/Blank+line",
            "stacks": "https://stacks.math.columbia.edu/",
            "wikipedia": "https://en.wikipedia.org/wiki/Synthetic_blank_line_entry",
        }[source],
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
        start_line=2,
        limit=1,
    )
    entry = artifact["entries"][0]
    assert content["text"] == ""
    assert content["next_line"] == 3
    assert entry["exact_model_visible_text"] == ""
    assert entry["canonical_text"] == "\n"
    assert entry["display_markdown"].strip()
    assert document.markdown[entry["start_offset"] : entry["end_offset"]] == "\n"

    after, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
        start_line=content["next_line"],
        limit=1,
    )
    assert after["text"] == "After."
    assert after["next_line"] is None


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
        canonical_url={
            "nlab": "https://ncatlab.org/nlab/show/Bounded+article",
            "stacks": "https://stacks.math.columbia.edu/",
            "wikipedia": "https://en.wikipedia.org/wiki/Bounded_article",
        }[source],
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
    assert first["next_line"] == 2
    assert first_artifact["entries"][0]["canonical_text"] == lines[0]

    second, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=source,
        reference=_native_reference(document),
        start_line=first["next_line"],
        limit=3,
    )
    assert second["text"] == lines[1]
    assert second["next_line"] == 3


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
    assert first["next_line"] == 2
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
        start_line=first["next_line"],
        limit=1,
    )
    assert second["text"] == "Beta"
    assert second["next_line"] is None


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
        start_line=1,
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
    searched, _ = await search_external_sources_impl(
        session_factory=session_factory,
        query="reference",
        sources=("nlab",),
    )

    linked = searched["sources"][0]["results"][0]["linked_articles"][0]
    assert linked["title"] == target.title
    assert linked["source"] == "nlab"
    assert linked["reference"] == "Zephyr-Nimbus fixture"
    assert linked["start_line"] == 4
    fetched, _ = await external_source_read_impl(
        session_factory=session_factory,
        source=linked["source"],
        reference=linked["reference"],
        start_line=linked["start_line"],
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
        "fixture-descent.tex",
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
    searched, search_artifact = await search_external_sources_impl(
        session_factory=session_factory,
        query="Complete statement",
        sources=("stacks",),
    )

    result = searched["sources"][0]["results"][0]
    assert result["source"] == "stacks"
    assert result["reference"] == "fixture-descent.tex"
    assert result["start_line"] == projected.start_line
    assert search_artifact["entries"][0]["canonical_url"].endswith("/tag/ZE01")
    search_entry = search_artifact["entries"][0]
    assert search_entry["display_markdown"] == projected.display_markdown
    assert search_entry["exact_model_visible_text"] == projected.model_text

    fetched, fetch_artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=result["source"],
        reference=result["reference"],
        start_line=result["start_line"],
        limit=20,
    )
    assert "Complete statement before the tagged item." in fetched["text"]
    assert "Nested tagged detail." in fetched["text"]
    assert "Complete proof." in fetched["text"]
    fetch_entry = fetch_artifact["entries"][0]
    assert "**Lemma.**" in fetch_entry["display_markdown"]
    assert "**Proof.**" in fetch_entry["display_markdown"]
    assert fetch_entry["exact_model_visible_text"] == fetched["text"]


async def test_combined_stacks_passage_discovers_every_tag_at_its_own_start_line(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = r"""\section{Results}\label{section-results}
Introductory context for both statements.
\begin{lemma}\label{lemma-first}
The first statement has a nested identity and item.
\begin{equation}\label{equation-first}x=x\end{equation}
\begin{enumerate}
\item\label{item-first}A tagged detail.
\end{enumerate}
\end{lemma}
\begin{proof}Proof of the first statement.\end{proof}
Intervening explanatory context.
\begin{lemma}\label{lemma-second}
The second statement is independent of the first.
\end{lemma}
\begin{proof}Proof of the second statement.\end{proof}
"""
    parsed = parse_stacks_document(
        "combined.tex",
        source,
        tags={
            "section-results": "ZF01",
            "lemma-first": "ZF02",
            "equation-first": "ZF03",
            "item-first": "ZF04",
            "lemma-second": "ZF05",
        },
    )
    [chunk] = build_external_source_chunks(parsed)
    assert {"tag:ZF02:proof", "tag:ZF05:proof"} <= set(chunk.represented_section_keys)
    async with session_factory() as session, session.begin():
        stored = await ExternalSourceRepository(session).replace_document(
            parsed, (chunk,)
        )
        await session.refresh(stored, ["reference_edges"])
        generic = _project_bm25_result(
            source=ExternalSource.STACKS,
            chunk=stored.chunks[0],
            document=stored,
        )
    assert generic.section_tag is None
    assert generic.canonical_url == parsed.canonical_url

    # Exercise the real persisted exact-tag lookup; lexical ranking is
    # irrelevant to these exact hits.
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )

    async def exact_search(self, query, **_kwargs):
        result = await self._exact_tag(query)
        assert result is not None
        return [result]

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", exact_search)
    for section in parsed.sections:
        if section.tag is None:
            continue
        searched, artifact = await search_external_sources_impl(
            session_factory=session_factory,
            query=section.tag,
            sources=("stacks",),
        )
        result = searched["sources"][0]["results"][0]
        expected_line = source.count("\n", 0, section.start_offset) + 1
        assert result["start_line"] == expected_line
        assert result["text"] == chunk.model_text
        [evidence] = artifact["entries"]
        assert evidence["section_label_or_tag"] == section.tag
        assert evidence["canonical_url"].endswith(f"/tag/{section.tag}")
        assert evidence["canonical_text"] == chunk.canonical_text
        assert (evidence["start_offset"], evidence["end_offset"]) == (
            chunk.start_offset,
            chunk.end_offset,
        )
        assert (
            source[evidence["start_offset"] : evidence["end_offset"]]
            == (evidence["canonical_text"])
        )
        assert "Proof of the first statement." in evidence["exact_model_visible_text"]
        assert "Proof of the second statement." in evidence["exact_model_visible_text"]

        fetched, fetch_artifact = await external_source_read_impl(
            session_factory=session_factory,
            source=result["source"],
            reference=result["reference"],
            start_line=result["start_line"],
            limit=1,
        )
        [read_evidence] = fetch_artifact["entries"]
        assert (
            read_evidence["start_offset"]
            == source.rfind("\n", 0, section.start_offset) + 1
        )
        assert read_evidence["exact_model_visible_text"] == fetched["text"]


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
        start_line=1,
        canonical_text=markdown,
        model_text=markdown,
        display_markdown=markdown,
        start_offset=0,
        end_offset=len(markdown),
        canonical_source_length=len(markdown),
    )

    async def fake_search(_self, *_args, **_kwargs):
        return [search_result]

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", fake_search)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )
    allocator = ExternalSourceCitationRefAllocator()
    content, artifact = await search_external_sources_impl(
        session_factory=session_factory,
        query="fixture operation key",
        sources=("wikipedia",),
        source_ref_allocator=allocator,
    )

    result = content["sources"][0]["results"][0]
    assert result["source"] == "wikipedia"
    assert result["reference"] == "Zeta widget (fixture)"
    assert result["start_line"] == 1
    [search_evidence] = artifact["entries"]
    assert result["source_ref"] == search_evidence["source_ref"] == "ext_001"
    assert search_evidence["article_id"] == article_id
    assert search_evidence["canonical_url"] == canonical_url
    assert search_evidence["canonical_text"] == markdown
    assert (search_evidence["start_offset"], search_evidence["end_offset"]) == (
        0,
        len(markdown),
    )

    fetched, fetch_artifact = await external_source_read_impl(
        session_factory=session_factory,
        source=result["source"],
        reference=result["reference"],
        start_line=result["start_line"],
        limit=10,
        source_ref_allocator=allocator,
    )
    assert fetched["text"] == ("## Definition\n\nA zeta widget has a fixture key $e$.")
    [read_evidence] = fetch_artifact["entries"]
    assert fetched["source_ref"] == read_evidence["source_ref"] == "ext_002"
    assert read_evidence["article_id"] == article_id
    assert read_evidence["canonical_url"] == canonical_url
    assert read_evidence["canonical_source_length"] == len(markdown)
    assert (
        markdown[read_evidence["start_offset"] : read_evidence["end_offset"]]
        == (read_evidence["canonical_text"])
    )
