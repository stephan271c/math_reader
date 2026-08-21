from __future__ import annotations

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import ExternalSourceChunkingConfig
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSourceLinkOccurrence,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
    ExternalSource,
)
from app.external_sources.parsing import parse_nlab_document, parse_stacks_document
from app.external_sources.references import (
    ExternalSourceReferenceCatalog,
    resolve_document_links,
)
from app.external_sources.repository import ExternalSourceRepository


async def test_replace_document_is_idempotent_and_preserves_complete_projection(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = "Lead with $\\mathbb{R}$.\n\n# Definition\nExact content.\n"
    document = parse_nlab_document("pages/real.md", source)
    chunks = build_external_source_chunks(document)

    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        await repository.replace_document(document, chunks)
        await repository.replace_document(document, chunks)

    async with session_factory() as session:
        stored = await ExternalSourceRepository(session).get_document(
            ExternalSource.NLAB, "pages/real.md"
        )
        assert stored is not None
        assert stored.raw_source == source
        assert stored.markdown == source
        assert len(stored.sections) == len(document.sections)
        assert (
            await session.scalar(
                select(func.count()).select_from(ExternalSourceDocument)
            )
            == 1
        )
        assert await session.scalar(
            select(func.count()).select_from(ExternalSourceSection)
        ) == len(document.sections)
        assert await session.scalar(
            select(func.count()).select_from(ExternalSourceSearchChunk)
        ) == len(chunks)


async def test_document_references_are_the_ordered_union_of_chunk_references(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    catalog = ExternalSourceReferenceCatalog()
    for title in ("Alpha", "Beta", "Gamma"):
        catalog.add(
            source="nlab",
            lookup=title,
            title=title,
            source_key=f"pages/{title.casefold()}/content.md",
        )

    document = resolve_document_links(
        parse_nlab_document(
            "pages/source/content.md",
            "# First\n[[Beta]] and [[Alpha]].\n\n# Second\n[[Alpha]] and [[Gamma]].\n",
            title="Source",
        ),
        catalog,
    )
    chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(soft_min_chars=0),
    )
    assert len(chunks) == 2

    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        await repository.replace_document(document, chunks)
        # Occurrences retain canonical parser evidence, but document projection is
        # owned solely by the forward references already persisted on each chunk.
        await session.execute(delete(ExternalSourceLinkOccurrence))

    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        assert await repository.document_references("nlab", document.source_key) == (
            {
                "source": "nlab",
                "article": "pages/beta/content.md",
                "title": "Beta",
            },
            {
                "source": "nlab",
                "article": "pages/alpha/content.md",
                "title": "Alpha",
            },
            {
                "source": "nlab",
                "article": "pages/gamma/content.md",
                "title": "Gamma",
            },
        )


async def test_republishing_with_new_chunk_boundaries_only_changes_membership(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    catalog = ExternalSourceReferenceCatalog()
    for title in ("Alpha", "Beta"):
        catalog.add(
            source="nlab",
            lookup=title,
            title=title,
            source_key=f"pages/{title.casefold()}/content.md",
        )
    document = resolve_document_links(
        parse_nlab_document(
            "pages/rechunk/content.md",
            "# Parent\nIntro.\n## First\n[[Alpha]]\n"
            + "a" * 60
            + "\n## Second\n[[Beta]]\n"
            + "b" * 60
            + "\n",
            title="Rechunk",
        ),
        catalog,
    )
    split_chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(
            soft_min_chars=0,
            soft_max_chars=1_000,
        ),
    )
    combined_chunks = build_external_source_chunks(
        document,
        config=ExternalSourceChunkingConfig(
            soft_min_chars=500,
            soft_max_chars=1_000,
        ),
    )
    assert [len(chunk.references) for chunk in split_chunks] == [0, 1, 1]
    assert [len(chunk.references) for chunk in combined_chunks] == [2]

    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(document, split_chunks)
    async with session_factory() as session:
        split_targets = tuple(
            (
                await session.execute(
                    select(
                        ExternalSourceLinkOccurrence.target_source,
                        ExternalSourceLinkOccurrence.target_source_key,
                        ExternalSourceLinkOccurrence.target_section_key,
                    ).order_by(ExternalSourceLinkOccurrence.ordinal)
                )
            ).all()
        )

    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            document,
            combined_chunks,
        )
    async with session_factory() as session:
        combined_targets = tuple(
            (
                await session.execute(
                    select(
                        ExternalSourceLinkOccurrence.target_source,
                        ExternalSourceLinkOccurrence.target_source_key,
                        ExternalSourceLinkOccurrence.target_section_key,
                    ).order_by(ExternalSourceLinkOccurrence.ordinal)
                )
            ).all()
        )
        stored_chunk_references = tuple(
            await session.scalars(
                select(ExternalSourceSearchChunk.references_json).order_by(
                    ExternalSourceSearchChunk.start_offset
                )
            )
        )

    assert combined_targets == split_targets
    assert stored_chunk_references == (
        [
            {
                "source": "nlab",
                "article": "pages/alpha/content.md",
                "title": "Alpha",
            },
            {
                "source": "nlab",
                "article": "pages/beta/content.md",
                "title": "Beta",
            },
        ],
    )


def test_external_source_repository_has_no_reverse_graph_contract() -> None:
    assert not hasattr(ExternalSourceRepository, "used_by")
    assert not hasattr(ExternalSourceLinkOccurrence, "source_chunk_keys")


async def test_tag_resolution_returns_owning_document_statement_and_proof(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = r"""\section{Maps}
\begin{lemma}\label{lemma-map}A map $X \to Y$.\end{lemma}
\begin{proof}The proof.\end{proof}
"""
    document = parse_stacks_document(
        "fixture-maps.tex", source, tags={"lemma-map": "Z1AB"}
    )

    async with session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        await repository.replace_document(
            document, build_external_source_chunks(document)
        )

    async with session_factory() as session:
        resolved = await ExternalSourceRepository(session).get_tagged_document_section(
            "z1ab"
        )
        assert resolved is not None
        stored_document, statement, linked = resolved
        assert stored_document.source_key == "fixture-maps.tex"
        assert statement.tag == "Z1AB"
        assert [section.kind for section in linked] == ["proof"]


async def test_exact_tag_resolution_covers_heading_equation_and_item(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = r"""\section{Tagged}\label{section-tagged}
\begin{equation}\label{equation-tagged}x=y\end{equation}
\begin{enumerate}
\item\label{item-tagged}One.
\item Two.
\end{enumerate}
"""
    document = parse_stacks_document(
        "tagged.tex",
        source,
        tags={
            "section-tagged": "ZD01",
            "equation-tagged": "ZD02",
            "item-tagged": "ZD03",
        },
    )
    async with session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            document,
            build_external_source_chunks(document),
        )

    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        resolved = {
            tag: await repository.get_tagged_document_section(tag)
            for tag in ("zd01", "zd02", "zd03")
        }
        assert all(value is not None for value in resolved.values())
        assert resolved["zd01"][1].kind == "section"  # type: ignore[index]
        assert resolved["zd02"][1].kind == "tagged_equation"  # type: ignore[index]
        assert resolved["zd03"][1].kind == "tagged_item"  # type: ignore[index]
