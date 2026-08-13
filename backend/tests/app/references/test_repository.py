from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.references.chunking import build_reference_chunks
from app.references.models import (
    ReferenceDocument,
    ReferenceSearchChunk,
    ReferenceSection,
    ReferenceSource,
)
from app.references.parsing import parse_nlab_document, parse_stacks_document
from app.references.repository import ReferenceRepository, ReferenceSyncConflictError


async def test_replace_document_is_idempotent_and_preserves_complete_projection(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source = "Lead with $\\mathbb{R}$.\n\n# Definition\nExact content.\n"
    document = parse_nlab_document("pages/real.md", source)
    chunks = build_reference_chunks(document)

    async with session_factory() as session, session.begin():
        repository = ReferenceRepository(session)
        await repository.replace_document(document, chunks)
        await repository.replace_document(document, chunks)

    async with session_factory() as session:
        stored = await ReferenceRepository(session).get_document(
            ReferenceSource.NLAB, "pages/real.md"
        )
        assert stored is not None
        assert stored.raw_source == source
        assert stored.markdown == source
        assert len(stored.sections) == len(document.sections)
        assert (
            await session.scalar(select(func.count()).select_from(ReferenceDocument))
            == 1
        )
        assert await session.scalar(
            select(func.count()).select_from(ReferenceSection)
        ) == len(document.sections)
        assert await session.scalar(
            select(func.count()).select_from(ReferenceSearchChunk)
        ) == len(chunks)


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
        repository = ReferenceRepository(session)
        await repository.replace_document(document, build_reference_chunks(document))

    async with session_factory() as session:
        resolved = await ReferenceRepository(session).get_tagged_document_section(
            "z1ab"
        )
        assert resolved is not None
        stored_document, statement, linked = resolved
        assert stored_document.source_key == "maps.tex"
        assert statement.tag == "Z1AB"
        assert [section.kind for section in linked] == ["proof"]


async def test_commit_state_is_fenced_and_advanced_explicitly(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session, session.begin():
        repository = ReferenceRepository(session)
        await repository.lock_and_require_commit(ReferenceSource.NLAB, None)
        await repository.record_completed_sync(
            ReferenceSource.NLAB,
            "a" * 40,
            synced_at=datetime(2026, 1, 1, tzinfo=UTC),
        )

    async with session_factory() as session, session.begin():
        repository = ReferenceRepository(session)
        assert await repository.current_commit(ReferenceSource.NLAB) == "a" * 40
        with pytest.raises(ReferenceSyncConflictError):
            await repository.lock_and_require_commit(ReferenceSource.NLAB, None)
