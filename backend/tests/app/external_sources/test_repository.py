from __future__ import annotations

from dataclasses import replace

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import ExternalSourceChunkingConfig
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSourceNlabAlias,
    ExternalSourceReferenceEdge,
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
        assert stored.markdown == source
        assert all(
            section.content
            == stored.markdown[section.start_offset : section.end_offset]
            for section in stored.sections
        )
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


async def test_replace_document_rejects_invalid_chunk_slices_before_deleting_current(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = parse_nlab_document("pages/slice.md", "# Slice\nExact content.\n")
    chunks = build_external_source_chunks(document)
    async with session_factory() as session, session.begin():
        stored = await ExternalSourceRepository(session).replace_document(
            document, chunks
        )
        stored_id = stored.id

    invalid_chunks = (
        replace(chunks[0], canonical_text="tampered"),
        replace(chunks[0], end_offset=len(document.markdown) + 1),
    )
    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        for invalid in invalid_chunks:
            with pytest.raises(ValueError, match="chunk"):
                await repository.replace_document(document, (invalid,))
        current = await repository.get_document("nlab", document.source_key)
        assert current is not None and current.id == stored_id


async def test_page_reference_edge_uniqueness_treats_null_section_as_equal(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = parse_nlab_document("pages/duplicate-edge.md", "Duplicate edge.\n")
    async with session_factory() as session:
        stored = await ExternalSourceRepository(session).replace_document(
            document, build_external_source_chunks(document)
        )
        stored.reference_edges.extend(
            ExternalSourceReferenceEdge(
                target_source="nlab",
                target_source_key="pages/target.md",
                target_section_key=None,
            )
            for _ in range(2)
        )
        with pytest.raises(IntegrityError):
            await session.flush()


async def test_document_references_are_one_compact_document_edge_projection(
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

    async with session_factory() as session:
        repository = ExternalSourceRepository(session)
        assert await repository.document_references("nlab", document.source_key) == (
            {
                "source": "nlab",
                "article": "pages/alpha/content.md",
            },
            {
                "source": "nlab",
                "article": "pages/beta/content.md",
            },
            {
                "source": "nlab",
                "article": "pages/gamma/content.md",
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
                        ExternalSourceReferenceEdge.target_source,
                        ExternalSourceReferenceEdge.target_source_key,
                        ExternalSourceReferenceEdge.target_section_key,
                    ).order_by(ExternalSourceReferenceEdge.target_source_key)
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
                        ExternalSourceReferenceEdge.target_source,
                        ExternalSourceReferenceEdge.target_source_key,
                        ExternalSourceReferenceEdge.target_section_key,
                    ).order_by(ExternalSourceReferenceEdge.target_source_key)
                )
            ).all()
        )

    assert combined_targets == split_targets


def test_external_source_repository_has_no_reverse_graph_contract() -> None:
    assert not hasattr(ExternalSourceRepository, "used_by")
    assert not hasattr(ExternalSourceReferenceEdge, "source_chunk_keys")
    assert set(ExternalSourceDocument.__table__.columns.keys()) == {
        "id",
        "source",
        "source_key",
        "title",
        "normalized_title",
        "canonical_url",
        "markdown",
        "content_hash",
        "index_fingerprint",
    }
    assert set(ExternalSourceSection.__table__.columns.keys()) == {
        "id",
        "document_id",
        "section_key",
        "kind",
        "title",
        "heading_path",
        "parent_key",
        "ordinal",
        "start_offset",
        "end_offset",
        "tag",
        "label",
        "linked_section_keys",
    }
    assert set(ExternalSourceSearchChunk.__table__.columns.keys()) == {
        "id",
        "document_id",
        "chunk_key",
        "represented_section_keys",
        "kind",
        "heading_path",
        "model_text",
        "search_text",
        "start_offset",
        "end_offset",
        "embedding",
    }
    assert set(ExternalSourceReferenceEdge.__table__.columns.keys()) == {
        "id",
        "document_id",
        "target_source",
        "target_source_key",
        "target_section_key",
    }
    assert set(ExternalSourceNlabAlias.__table__.columns.keys()) == {
        "id",
        "document_id",
        "alias",
    }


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
