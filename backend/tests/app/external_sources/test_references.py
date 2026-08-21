from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import ExternalSourceReference
from app.external_sources.indexing import prepare_external_source_document
from app.external_sources.parsing import parse_nlab_document, parse_stacks_document
from app.external_sources.references import (
    ExternalSourceReferenceCatalog,
    resolve_document_links,
)
from app.external_sources.repository import ExternalSourceRepository
from app.external_sources.retrieval import ExternalSourceRetrievalService
from app.external_sources.service import fetch_external_source
from app.chat.agent.tool.external_sources import external_source_fetch_impl


class _RecordingEmbeddingRuntime:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed_texts(self, texts: list[str], **_: object) -> list[list[float]]:
        self.texts.extend(texts)
        return [[1.0, 2.0, 3.0] for _ in texts]


def test_nlab_links_have_exact_occurrences_readable_model_text_and_minimal_refs() -> (
    None
):
    source = """# Result
See [[Zeta widget lemma|the result]] and [a paper](https://example.test/long/url).
<a href="https://doi.org/10.1/example">another paper</a>
!include [[Zeta widget lemma]]
"""
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="nlab",
        lookup="Zeta widget lemma",
        title="Zeta widget lemma",
        source_key="pages/zeta-widget/content.md",
        section_key="heading:statement",
    )
    parsed = parse_nlab_document("pages/result/content.md", source, title="Result")
    document = resolve_document_links(parsed, catalog)

    chunks = build_external_source_chunks(document)

    assert document.markdown == source
    assert [item.relation for item in document.link_occurrences] == [
        "reference",
        "external",
        "external",
        "include",
    ]
    assert all(
        source[item.start_offset : item.end_offset]
        for item in document.link_occurrences
    )
    chunk = chunks[0]
    assert chunk.canonical_text == source
    assert "the result (reference: Zeta widget lemma)" in chunk.model_text
    assert "https://example.test" not in chunk.model_text
    assert "https://doi.org" not in chunk.model_text
    assert "a paper" in chunk.model_text and "another paper" in chunk.model_text
    assert chunk.references == (
        ExternalSourceReference(
            source="nlab",
            title="Zeta widget lemma",
            section_key="heading:statement",
        ),
    )
    assert "zeta widget lemma" in chunk.search_text
    assert "the result" in chunk.search_text


def test_stacks_reference_resolves_to_stable_tagged_section() -> None:
    source = r"""\section{Use}
By \ref{fixture-algebra-lemma-target}, the result follows.
"""
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="stacks",
        lookup="fixture-algebra-lemma-target",
        title="fixture-algebra.tex",
        source_key="fixture-algebra.tex",
        section_key="tag:Z0AA",
    )
    document = resolve_document_links(
        parse_stacks_document("use.tex", source),
        catalog,
    )

    chunk = build_external_source_chunks(document)[0]

    assert chunk.canonical_text == source
    assert "reference: fixture-algebra.tex" in chunk.model_text
    assert chunk.references[0].section_key == "tag:Z0AA"


def test_fragments_ambiguity_and_code_examples_are_resolved_conservatively() -> None:
    source = """See [[Zeta widget lemma#Statement|the result]] and [[FOO BAR]].
`[[Zeta widget lemma]]`
```
[[Zeta widget lemma]]
```
"""
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="nlab",
        lookup="Zeta widget lemma",
        title="Zeta widget lemma",
        source_key="pages/zeta-widget/content.md",
    )
    catalog.add(
        source="nlab",
        lookup="Zeta widget lemma#Statement",
        title="Zeta widget lemma",
        source_key="pages/zeta-widget/content.md",
        section_key="heading:statement",
    )
    for title, source_key in (
        ("Synthetic_fixture_target bar", "pages/a/content.md"),
        ("foo  bar", "pages/b/content.md"),
    ):
        catalog.add(
            source="nlab",
            lookup=title,
            title=title,
            source_key=source_key,
        )

    document = resolve_document_links(
        parse_nlab_document("pages/use/content.md", source, title="Use"),
        catalog,
    )

    assert len(document.link_occurrences) == 2
    assert document.link_occurrences[0].target == ExternalSourceReference(
        source="nlab",
        title="Zeta widget lemma",
        section_key="heading:statement",
    )
    assert document.link_occurrences[1].resolution_status == "ambiguous"
    assert build_external_source_chunks(document)[0].references == (
        document.link_occurrences[0].target,
    )


def test_stacks_hyperref_and_href_render_without_exposing_external_target() -> None:
    source = r"""See \hyperref[fixture-algebra-lemma-target]{the lemma}.
See \href{https://example.test/a/very/long/path}{the paper}.
"""
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="stacks",
        lookup="fixture-algebra-lemma-target",
        title="fixture-algebra.tex",
        source_key="fixture-algebra.tex",
        section_key="tag:Z0AA",
    )
    document = resolve_document_links(
        parse_stacks_document("use.tex", source),
        catalog,
    )

    chunk = build_external_source_chunks(document)[0]

    assert [item.relation for item in document.link_occurrences] == [
        "reference",
        "external",
    ]
    assert "the lemma (reference: fixture-algebra.tex)" in chunk.model_text
    assert "the paper" in chunk.model_text
    assert "https://example.test" not in chunk.model_text
    assert len(chunk.references) == 1


def test_wikipedia_parenthesized_article_url_resolves_locally() -> None:
    source = "See [groups](/wiki/Zeta_widget_(fixture)#Definition).\n"
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="wikipedia",
        lookup="Zeta_widget_(fixture)#Definition",
        title="Zeta widget (fixture)",
        source_key="Zeta_widget_(fixture)",
        section_key="heading:definition",
    )
    document = resolve_document_links(
        parse_nlab_document("local", source, title="Local"),
        catalog,
    )

    assert document.link_occurrences[0].target == ExternalSourceReference(
        source="wikipedia",
        title="Zeta widget (fixture)",
        section_key="heading:definition",
    )


async def test_embeddings_use_model_text_without_changing_canonical_evidence() -> None:
    source = "See [[Zeta widget lemma|the result]].\n"
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="nlab",
        lookup="Zeta widget lemma",
        title="Zeta widget lemma",
        source_key="pages/zeta-widget/content.md",
    )
    document = resolve_document_links(
        parse_nlab_document("pages/use/content.md", source, title="Use"),
        catalog,
    )
    chunks = build_external_source_chunks(document)
    runtime = _RecordingEmbeddingRuntime()

    await prepare_external_source_document(
        document,
        chunks,
        embedding_runtime=runtime,  # type: ignore[arg-type]
        settings=Settings(
            _env_file=None,
            pgvector_dimensions=3,
            embedding_batch_size=8,
        ),
        upstream_revision="revision",
    )

    assert runtime.texts == [chunk.model_text for chunk in chunks]
    assert runtime.texts != [chunk.canonical_text for chunk in chunks]
    assert chunks[0].canonical_text == source


async def test_exact_stacks_tag_retrieval_uses_persisted_model_projection(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = r"""\section{Use}
\begin{lemma}\label{use-lemma-result}
By \ref{fixture-algebra-lemma-target}, the claim follows.
\end{lemma}
"""
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="stacks",
        lookup="fixture-algebra-lemma-target",
        title="fixture-algebra.tex",
        source_key="fixture-algebra.tex",
        section_key="tag:Z0AA",
    )
    document = resolve_document_links(
        parse_stacks_document(
            "use.tex",
            source,
            tags={"use-lemma-result": "Z0BB"},
        ),
        catalog,
    )
    chunks = build_external_source_chunks(document)
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(document, chunks)

    async with session_factory() as session:
        service = object.__new__(ExternalSourceRetrievalService)
        service.session = session
        result = await service._exact_tag("Z0BB")

    assert result is not None
    assert result.text == result.model_text
    assert result.text != result.canonical_text
    assert result.references == (
        ExternalSourceReference(
            source="stacks",
            title="fixture-algebra.tex",
            section_key="tag:Z0AA",
        ),
    )


async def test_forward_edges_derive_document_references_used_by_and_direct_fetch(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    target = parse_nlab_document(
        "pages/zeta-widget/content.md",
        "# Statement\nTarget content.\n",
        title="Zeta widget lemma",
    )
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="nlab",
        lookup="Zeta widget lemma",
        title="Zeta widget lemma",
        source_key=target.source_key,
    )
    source = resolve_document_links(
        parse_nlab_document(
            "pages/use/content.md",
            "See [[Zeta widget lemma]], then compare [[Zeta widget lemma]] again.\n",
            title="Use",
        ),
        catalog,
    )

    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        await repository.replace_document(target, build_external_source_chunks(target))
        await repository.replace_document(source, build_external_source_chunks(source))

    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        assert await repository.document_references("nlab", source.source_key) == (
            {"source": "nlab", "title": "Zeta widget lemma"},
        )
        used_by = await repository.used_by(
            target_source="nlab",
            target_source_key=target.source_key,
        )
        assert used_by == (("nlab", "Use", ("lead",)),)

    fetched = await fetch_external_source(
        session_factory=session_factory,
        reference=ExternalSourceReference(source="nlab", title="Zeta widget lemma"),
        max_chars=1_000,
    )
    assert fetched.title == "Zeta widget lemma"
    assert "Target content." in fetched.content

    model_content, _ = await external_source_fetch_impl(
        session_factory=session_factory,
        reference=ExternalSourceReference(source="nlab", title="Zeta widget lemma"),
        max_chars=1_000,
    )
    assert model_content["title"] == "Zeta widget lemma"
    assert "Target content." in model_content["content"]
