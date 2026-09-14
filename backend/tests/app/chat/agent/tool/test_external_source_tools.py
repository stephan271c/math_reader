from __future__ import annotations

import logging
from dataclasses import replace
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.agent.tool.external_sources import (
    external_source_read_impl,
    search_external_sources_impl,
)
from app.chat.agent.tool.types import external_source_artifact_entry
from app.core.config import Settings
from app.db import models as _db_models  # noqa: F401 - registers ORM relationships
from app.external_sources.citations import ExternalSourceCitationRefAllocator
from app.external_sources.contracts import (
    ExternalSourceEvidence,
    ExternalSourceReadReference,
    ExternalSourceReference,
)
from app.external_sources.errors import (
    ExternalSourceUnavailableError,
)
from app.external_sources.models import (
    ExternalSource,
    ExternalSourceDocument,
    ExternalSourceSection,
)
from app.external_sources.retrieval import (
    ExternalSourceMatchKind,
    ExternalSourceRetrievalInvariantError,
    ExternalSourceRetrievalService,
    ExternalSourceSearchResult,
)
from app.external_sources.service import (
    ExternalSourceDiagnosticContext,
    ExternalSourceInputError,
    ExternalSourceNotFoundError,
    _search_items,
    encode_article_id,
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
        start_line=7,
        canonical_text=canonical_text,
        model_text="Exact source-derived passage.",
        display_markdown="Exact **source-derived** passage.",
        start_offset=0,
        end_offset=len(canonical_text),
        canonical_source_length=len(canonical_text),
        document_id=uuid4(),
        content_hash="a" * 64,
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
        start_line=1,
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
            await search_external_sources_impl(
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
        content, artifact = await search_external_sources_impl(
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

    first_content, first_artifact = await search_external_sources_impl(
        session_factory=_unit_session_factory,  # type: ignore[arg-type]
        query="sheaf",
        sources=("nlab",),
        source_ref_allocator=allocator,
    )
    second_content, second_artifact = await search_external_sources_impl(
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
            await search_external_sources_impl(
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
        content, _artifact = await search_external_sources_impl(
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
        with pytest.raises(ExternalSourceInputError):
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
                reference="Stale",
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
        content, _artifact = await search_external_sources_impl(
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
    is_located = source in {"nlab", "stacks", "wikipedia"}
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
    source_key = "pages/fixture-topic.md"
    article_id = encode_article_id(ExternalSource.NLAB, source_key)

    assert article_id == "nlab:pages%2Ffixture-topic.md"
    wikipedia_path = "Fixture_Group_(mathematics)"
    wikipedia_article_id = encode_article_id("wikipedia", wikipedia_path)
    assert wikipedia_article_id == "wikipedia:Fixture_Group_%28mathematics%29"


async def test_search_external_sources_serializes_direct_read_reference(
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
                                    start_line=7,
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
    content, artifact = await search_external_sources_impl(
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
    assert result["start_line"] == 7
    assert result["file_path"] == "/external/stacks/internal%2Fpath.tex.md"
    assert "read_ref" not in result
    assert artifact["entries"][0]["canonical_url"] == stacks.canonical_url
    assert artifact["entries"][0]["exact_model_visible_text"] == stacks.model_text
    assert artifact["entries"][0]["canonical_text"] == stacks.canonical_text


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
        reference=document.source_key,
        start_line=2,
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
        reference=document.source_key,
        limit=2,
    )

    evidence = artifact["entries"][0]
    assert evidence["canonical_url"] == document_url
    assert evidence["section_label_or_tag"] is None
