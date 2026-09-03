from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.external_sources.catalog import add_nlab_section_identities
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import (
    ExternalSourceChunkingConfig,
    ExternalSourceReadReference,
    ExternalSourceReference,
)
from app.external_sources.indexing import (
    external_source_content_hash,
    external_source_index_fingerprint,
    prepare_external_source_document,
)
from app.external_sources.parsing import parse_nlab_document, parse_stacks_document
from app.external_sources.references import (
    ExternalSourceReferenceCatalog,
    resolved_projection_fingerprint,
    resolve_document_links,
)
from app.external_sources.repository import ExternalSourceRepository
from app.external_sources.retrieval import ExternalSourceRetrievalService
from app.external_sources.read_refs import ExternalSourceReadRefCodec
from app.external_sources.service import fetch_external_source
from app.external_sources.wikipedia_sync import wikipedia_article_to_document
from app.chat.agent.tool.external_sources import external_source_fetch_impl


class _RecordingEmbeddingRuntime:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.batch_sizes: list[int | None] = []

    def embed_texts(
        self,
        texts: list[str],
        *,
        batch_size: int | None = None,
        **_: object,
    ) -> list[list[float]]:
        self.texts.extend(texts)
        self.batch_sizes.append(batch_size)
        return [[1.0, 2.0, 3.0] for _ in texts]


def test_resolved_projection_fingerprint_tracks_only_document_resolution() -> None:
    parsed = parse_nlab_document(
        "pages/source/content.md",
        "See [[Target#Part|the part]] and [[Missing]].\n",
        title="Source",
    )

    def fingerprint(
        *,
        target_title: str = "Target",
        section_key: str = "heading:part",
        admit_missing: bool = False,
        add_unrelated_ambiguity: bool = False,
    ) -> str:
        catalog = ExternalSourceReferenceCatalog()
        catalog.add(
            source="nlab",
            lookup="Target",
            title=target_title,
            source_key="pages/target/content.md",
        )
        catalog.add(
            source="nlab",
            lookup="Target#Part",
            title=target_title,
            source_key="pages/target/content.md",
            section_key=section_key,
        )
        if admit_missing:
            catalog.add(
                source="nlab",
                lookup="Missing",
                title="Missing",
                source_key="pages/missing/content.md",
            )
        if add_unrelated_ambiguity:
            for source_key in ("pages/other-a/content.md", "pages/other-b/content.md"):
                catalog.add(
                    source="nlab",
                    lookup="Other",
                    title="Other",
                    source_key=source_key,
                )
        return resolved_projection_fingerprint(resolve_document_links(parsed, catalog))

    baseline = fingerprint()

    assert fingerprint() == baseline
    assert fingerprint(add_unrelated_ambiguity=True) == baseline
    assert fingerprint(target_title="Renamed target") != baseline
    assert fingerprint(section_key="heading:renamed-part") != baseline
    resolved_missing = fingerprint(admit_missing=True)
    assert resolved_missing != baseline
    assert external_source_content_hash(
        parsed.raw_source,
        title=parsed.title,
        parser_inputs={"resolved_projection": resolved_missing},
    ) != external_source_content_hash(
        parsed.raw_source,
        title=parsed.title,
        parser_inputs={"resolved_projection": baseline},
    )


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
    assert [
        source[item.start_offset : item.end_offset]
        for item in document.link_occurrences
    ] == [
        "[[Zeta widget lemma|the result]]",
        "[a paper](https://example.test/long/url)",
        '<a href="https://doi.org/10.1/example">another paper</a>',
        "[[Zeta widget lemma]]",
    ]
    chunk = chunks[0]
    assert chunk.canonical_text == source
    assert "the result (reference: Zeta widget lemma)" in chunk.model_text
    assert "https://example.test" not in chunk.model_text
    assert "https://doi.org" not in chunk.model_text
    assert "a paper" in chunk.model_text and "another paper" in chunk.model_text
    assert chunk.references == (
        ExternalSourceReference(
            source="nlab",
            article="pages/zeta-widget/content.md",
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
        article="pages/zeta-widget/content.md",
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


def test_stacks_href_preserves_fragment_for_cross_corpus_resolution() -> None:
    source = (
        r"See \href{https://en.wikipedia.org/wiki/Zeta_widget_(fixture)#Definition}"
        r"{the definition}."
    )
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="wikipedia",
        lookup="Zeta_widget_(fixture)#Definition",
        title="Zeta widget (fixture)",
        source_key="Zeta_widget_(fixture)",
        section_key="heading:definition",
    )

    document = resolve_document_links(
        parse_stacks_document("use.tex", source),
        catalog,
    )
    occurrence = document.link_occurrences[0]

    assert source[occurrence.start_offset : occurrence.end_offset] == source[4:-1]
    assert occurrence.raw_target == (
        "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)"
    )
    assert occurrence.fragment == "Definition"
    assert occurrence.target == ExternalSourceReference(
        source="wikipedia",
        article="Zeta_widget_(fixture)",
        title="Zeta widget (fixture)",
        section_key="heading:definition",
    )
    chunk = build_external_source_chunks(document)[0]
    assert chunk.model_text == "See the definition (reference: Zeta widget (fixture))."
    assert chunk.references == (occurrence.target,)


def test_every_local_source_pair_resolves_from_canonical_urls() -> None:
    targets = (
        ("https://ncatlab.org/nlab/show/Synthetic_fixture_target", "nlab"),
        (
            "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)#Definition",
            "wikipedia",
        ),
        ("https://stacks.math.columbia.edu/tag/Z0AA", "stacks"),
    )
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(source="nlab", lookup="Synthetic_fixture_target", title="Synthetic_fixture_target", source_key="foo.md")
    catalog.add(
        source="wikipedia",
        lookup="Zeta_widget_(fixture)#Definition",
        title="Zeta widget (fixture)",
        source_key="Zeta_widget_(fixture)",
        section_key="heading:definition",
    )
    catalog.add(
        source="stacks",
        lookup="Z0AA",
        title="fixture-algebra.tex",
        source_key="fixture-algebra.tex",
        section_key="tag:Z0AA",
    )
    markdown = "\n".join(f"[{target_source}]({url})" for url, target_source in targets)
    html = "".join(
        f'<a href="{url}">{target_source}</a>' for url, target_source in targets
    )
    latex = "\n".join(
        rf"\href{{{url}}}{{{target_source}}}" for url, target_source in targets
    )
    documents = (
        parse_nlab_document("source.md", markdown, title="Source"),
        wikipedia_article_to_document("Source", "Source", f"<p>{html}</p>"),
        parse_stacks_document("source.tex", latex),
    )

    for document in documents:
        resolved = resolve_document_links(document, catalog)
        assert tuple(
            occurrence.target.source if occurrence.target is not None else None
            for occurrence in resolved.link_occurrences
        ) == tuple(target_source for _url, target_source in targets)
        assert len(build_external_source_chunks(resolved)[0].references) == 3


def test_wikipedia_parenthesized_article_url_resolves_locally() -> None:
    source = (
        "See [widgets](https://en.wikipedia.org/wiki/Zeta_widget_(fixture)#Definition).\n"
    )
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
        article="Zeta_widget_(fixture)",
        title="Zeta widget (fixture)",
        section_key="heading:definition",
    )


def test_same_document_fragment_resolves_or_remains_conservatively_unresolved() -> None:
    source = (
        "# Use\n###### Proof\nProof body.\nSee [there](#Proof), [missing](#missing), and "
        "[remote](https://example.test/a#proof).\n"
    )
    parsed = parse_nlab_document("pages/use/content.md", source, title="Use")
    proof_section = next(
        section for section in parsed.sections if section.title == "Proof"
    )
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="nlab",
        lookup="Use",
        title="Use",
        source_key="pages/use/content.md",
    )
    for section in parsed.sections:
        add_nlab_section_identities(
            catalog,
            source_key="pages/use/content.md",
            title="Use",
            section_key=section.key,
            section_title=section.title,
            label=section.label,
        )
    document = resolve_document_links(
        parsed,
        catalog,
    )

    same_page, missing, remote = document.link_occurrences
    assert source[same_page.start_offset : same_page.end_offset] == "[there](#Proof)"
    assert same_page.raw_target == "#Proof"
    assert same_page.self_document
    assert same_page.target == ExternalSourceReference(
        source="nlab",
        article="pages/use/content.md",
        title="Use",
        section_key=proof_section.key,
    )
    assert missing.resolution_status == "unresolved"
    assert missing.target is None
    assert remote.resolution_status == "external"


def test_same_document_fragment_ambiguity_is_not_fetchable() -> None:
    source = "See [there](#proof).\n"
    catalog = ExternalSourceReferenceCatalog()
    for section_key in ("heading:proof", "heading:other-proof"):
        add_nlab_section_identities(
            catalog,
            source_key="pages/use/content.md",
            title="Use",
            section_key=section_key,
            section_title="proof",
            label=None,
        )

    document = resolve_document_links(
        parse_nlab_document("pages/use/content.md", source, title="Use"),
        catalog,
    )

    assert document.link_occurrences[0].resolution_status == "ambiguous"
    assert build_external_source_chunks(document)[0].references == ()


def test_local_url_admission_rejects_deceptive_or_malformed_hosts() -> None:
    targets = [
        "https://ncatlab.org/nlab/show/Synthetic_fixture_target",
        "https://beta.ncatlab.org/nlab/show/Synthetic_fixture_target",
        "https://en.wikipedia.org/wiki/Synthetic_fixture_target",
        "https://en.wikipedia.org/wiki/Synthetic_fixture_target",
        "https://stacks.math.columbia.edu/tag/Z0AA",
        "https://beta.stacks.math.columbia.edu/tag/Z0AA",
        "https://evilwikipedia.org/wiki/Synthetic_fixture_target",
        "https://wikipedia.org.evil.test/wiki/Synthetic_fixture_target",
        "https://evilncatlab.org/nlab/show/Synthetic_fixture_target",
        "https://ncatlab.org.evil.test/nlab/show/Synthetic_fixture_target",
        "https://evilstacks.math.columbia.edu/tag/Z0AA",
        "https://stacks.math.columbia.edu.evil.test/tag/Z0AA",
        "https://user:pass@wikipedia.org/wiki/Synthetic_fixture_target",
        "https://wikipedia.org:bad/wiki/Synthetic_fixture_target",
        "https://wikipedia.org:99999/wiki/Synthetic_fixture_target",
        "ftp://wikipedia.org/wiki/Synthetic_fixture_target",
        "javascript://wikipedia.org/wiki/Synthetic_fixture_target",
        "https://[not-ipv6]/wiki/Synthetic_fixture_target",
        "https://ncatlab.org/evil/nlab/show/Synthetic_fixture_target",
        "/evil/nlab/show/Synthetic_fixture_target",
    ]
    source = "\n".join(f"[{index}]({target})" for index, target in enumerate(targets))
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(source="nlab", lookup="Synthetic_fixture_target", title="Synthetic_fixture_target", source_key="foo.md")
    catalog.add(source="wikipedia", lookup="Synthetic_fixture_target", title="Synthetic_fixture_target", source_key="Synthetic_fixture_target")
    catalog.add(
        source="stacks",
        lookup="Z0AA",
        title="fixture-algebra.tex",
        source_key="fixture-algebra.tex",
        section_key="tag:Z0AA",
    )
    document = resolve_document_links(
        parse_nlab_document("hosts.md", source),
        catalog,
    )

    assert [occurrence.relation for occurrence in document.link_occurrences] == [
        *("reference" for _ in range(6)),
        *("external" for _ in range(14)),
    ]
    assert all(
        source[item.start_offset : item.end_offset] == f"[{index}]({targets[index]})"
        for index, item in enumerate(document.link_occurrences)
    )
    assert all(item.target is not None for item in document.link_occurrences[:6])
    assert all(item.target is None for item in document.link_occurrences[6:])
    assert len(build_external_source_chunks(document)[0].references) == 3


def test_relative_source_paths_are_admitted_only_in_their_own_context() -> None:
    assert (
        parse_nlab_document("nlab.md", "[x](/nlab/show/Synthetic_fixture_target)")
        .link_occurrences[0]
        .relation
        == "reference"
    )
    assert (
        parse_nlab_document("nlab.md", "[x](/wiki/Synthetic_fixture_target)").link_occurrences[0].relation
        == "external"
    )
    stacks = parse_stacks_document("stacks.tex", r"\href{/tag/Z0AA}{x}")
    assert stacks.link_occurrences[0].relation == "reference"


def test_bounded_markdown_titles_and_unquoted_html_anchors_render_readably() -> None:
    source = (
        '[paper](https://example.test/a_(b) "details") and '
        "[other](https://example.test/c 'more') and "
        '[escaped](https://example.test/e "details with \\"quote\\"") and '
        "<a href=https://example.test/d>third</a>."
    )

    document = parse_nlab_document("syntax.md", source)
    chunk = build_external_source_chunks(document)[0]

    assert [
        source[item.start_offset : item.end_offset]
        for item in document.link_occurrences
    ] == [
        '[paper](https://example.test/a_(b) "details")',
        "[other](https://example.test/c 'more')",
        '[escaped](https://example.test/e "details with \\"quote\\"")',
        "<a href=https://example.test/d>third</a>",
    ]
    assert chunk.model_text == "paper and other and escaped and third."
    assert chunk.canonical_text == source


def test_html_anchor_scanner_uses_only_one_exact_href_attribute() -> None:
    anchors = [
        "<a data-href=https://en.wikipedia.org/wiki/Synthetic_fixture_target>data</a>",
        '<a xlink:href="https://en.wikipedia.org/wiki/Synthetic_fixture_target">xlink</a>',
        '<a title="href=https://en.wikipedia.org/wiki/Synthetic_fixture_target">title only</a>',
        (
            '<a href="https://example.test/actual" '
            'title="href=https://en.wikipedia.org/wiki/Synthetic_fixture_target">external</a>'
        ),
        (
            '<a aria-label="href=https://example.test/fake" '
            'href="https://en.wikipedia.org/wiki/Synthetic_fixture_target" class="real">wiki</a>'
        ),
        "<a class='before' HREF='https://example.test/single'>single</a>",
        "<a class=before href=https://example.test/unquoted id=after>unquoted</a>",
        (
            '<a href="https://example.test/one" '
            'href="https://en.wikipedia.org/wiki/Synthetic_fixture_target">duplicate</a>'
        ),
    ]
    source = "\n".join(anchors)
    catalog = ExternalSourceReferenceCatalog()
    catalog.add(
        source="wikipedia",
        lookup="Synthetic_fixture_target",
        title="Synthetic_fixture_target",
        source_key="Synthetic_fixture_target",
    )

    document = resolve_document_links(
        parse_nlab_document("anchors.md", source), catalog
    )
    occurrences = document.link_occurrences

    assert [source[item.start_offset : item.end_offset] for item in occurrences] == [
        anchors[3],
        anchors[4],
        anchors[5],
        anchors[6],
    ]
    assert [item.raw_target for item in occurrences] == [
        "https://example.test/actual",
        "https://en.wikipedia.org/wiki/Synthetic_fixture_target",
        "https://example.test/single",
        "https://example.test/unquoted",
    ]
    assert [item.relation for item in occurrences] == [
        "external",
        "reference",
        "external",
        "external",
    ]
    chunk = build_external_source_chunks(document)[0]
    assert chunk.references == (
        ExternalSourceReference(
            source="wikipedia",
            article="Synthetic_fixture_target",
            title="Synthetic_fixture_target",
        ),
    )


def test_nlab_section_label_identities_remain_missing_or_ambiguous() -> None:
    catalog = ExternalSourceReferenceCatalog()
    for section_key in ("heading:first", "heading:second"):
        add_nlab_section_identities(
            catalog,
            source_key="pages/target/content.md",
            title="Target",
            section_key=section_key,
            section_title=section_key.removeprefix("heading:").title(),
            label="duplicate",
        )

    assert catalog.resolve(
        "nlab",
        "Target#duplicate",
        source_key="pages/target/content.md",
    ) == ("ambiguous", None)
    assert catalog.resolve(
        "nlab",
        "Target#missing",
        source_key="pages/target/content.md",
    ) == ("unresolved", None)


def test_cross_document_nlab_url_resolves_parser_owned_label() -> None:
    catalog = ExternalSourceReferenceCatalog()
    add_nlab_section_identities(
        catalog,
        source_key="pages/target/content.md",
        title="Target",
        section_key="heading:description",
        section_title="Description",
        label="DR",
    )
    source = "See [the reduction](/nlab/show/Target#DR)."

    document = resolve_document_links(
        parse_nlab_document("pages/other/content.md", source, title="Other"),
        catalog,
    )

    occurrence = document.link_occurrences[0]
    assert occurrence.resolution_status == "resolved"
    assert occurrence.target is not None
    assert occurrence.target.section_key == "heading:description"


def test_nlab_self_fragment_cannot_use_same_titled_other_document_label() -> None:
    catalog = ExternalSourceReferenceCatalog()
    add_nlab_section_identities(
        catalog,
        source_key="pages/other-target/content.md",
        title="Shared title",
        section_key="heading:foreign",
        section_title="Foreign",
        label="only-elsewhere",
    )
    source = "See [the missing local part](#only-elsewhere)."

    document = resolve_document_links(
        parse_nlab_document(
            "pages/current/content.md",
            source,
            title="Shared title",
        ),
        catalog,
    )

    occurrence = document.link_occurrences[0]
    assert occurrence.resolution_status == "unresolved"
    assert occurrence.target is None


def test_links_in_all_ignored_code_regions_remain_literal() -> None:
    source = """`[inline](https://example.test/inline)`
```
[fenced](https://example.test/fenced)
```
<code><a href=https://example.test/code>code</a></code>
<pre>[pre](https://example.test/pre)</pre>
"""

    document = parse_nlab_document("ignored.md", source)

    assert document.link_occurrences == ()
    assert build_external_source_chunks(document)[0].model_text == source


def test_empty_fragment_is_left_literal_instead_of_becoming_a_self_reference() -> None:
    source = "See [empty](#).\n"

    document = parse_nlab_document("empty-fragment.md", source)

    assert document.link_occurrences == ()
    assert build_external_source_chunks(document)[0].model_text == source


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
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=3,
        embedding_batch_size=8,
    )

    await prepare_external_source_document(
        document,
        chunks,
        embedding_runtime=runtime,  # type: ignore[arg-type]
        settings=settings,
        index_fingerprint=external_source_index_fingerprint(settings),
    )

    assert runtime.texts == [chunk.model_text for chunk in chunks]
    assert runtime.batch_sizes == [8]
    assert runtime.texts != [chunk.canonical_text for chunk in chunks]
    assert chunks[0].canonical_text == source


async def test_oversized_embedding_chunk_uses_single_item_inference_batches() -> None:
    source = "$$\n" + "x + y = z " * 20 + "\n$$\n"
    document = parse_nlab_document("oversized.md", source)
    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(
            soft_min_chars=0,
            soft_max_chars=100,
        ),
    )
    runtime = _RecordingEmbeddingRuntime()
    settings = Settings(
        _env_file=None,
        pgvector_dimensions=3,
        embedding_batch_size=8,
    )

    assert len(chunks) == 1
    assert chunks[0].is_oversized

    await prepare_external_source_document(
        document,
        chunks,
        embedding_runtime=runtime,  # type: ignore[arg-type]
        settings=settings,
        index_fingerprint=external_source_index_fingerprint(settings),
    )

    assert runtime.batch_sizes == [1]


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
    assert result.model_text != result.canonical_text
    assert result.references == (
        ExternalSourceReference(
            source="stacks",
            article="fixture-algebra.tex",
            title="fixture-algebra.tex",
            section_key="tag:Z0AA",
        ),
    )


async def test_forward_edges_derive_document_references_and_direct_fetch(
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
        stored_target = await repository.replace_document(
            target, build_external_source_chunks(target)
        )
        await repository.replace_document(source, build_external_source_chunks(source))

    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        assert await repository.document_references("nlab", source.source_key) == (
            {
                "source": "nlab",
                "article": target.source_key,
            },
        )
    fetched = await fetch_external_source(
        session_factory=session_factory,
        reference=ExternalSourceReadReference(
            source="nlab",
            document_id=stored_target.id,
            content_hash=stored_target.content_hash,
        ),
    )
    assert fetched.title == "Zeta widget lemma"
    assert "Target content." in fetched.text

    model_content, _ = await external_source_fetch_impl(
        session_factory=session_factory,
        read_ref=ExternalSourceReadRefCodec(Settings().llm_secret_encryption_key).seal(
            ExternalSourceReadReference(
                source="nlab",
                document_id=stored_target.id,
                content_hash=stored_target.content_hash,
            )
        ),
    )
    assert model_content["title"] == "Zeta widget lemma"
    assert "Target content." in model_content["text"]
