from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.arxiv.repository as repository_module
from app.arxiv.repository import (
    ArxivReadSnapshotDraft,
    ArxivReadSnapshotRepository,
)
from doc_processing.arxiv.research import ArxivRenderer


def _draft(
    versioned_arxiv_id: str,
    markdown: str,
    *,
    fetched_at: datetime,
) -> ArxivReadSnapshotDraft:
    return ArxivReadSnapshotDraft(
        versioned_arxiv_id=versioned_arxiv_id,
        title=f"Paper {versioned_arxiv_id}",
        markdown=markdown,
        renderer=ArxivRenderer.official,
        converter_fingerprint="test-converter-v1",
        fetched_at=fetched_at,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("title", "Paper\x00title"),
        ("markdown", "Paper\x00body"),
        ("converter_fingerprint", "converter\x00v1"),
    ],
)
def test_snapshot_draft_rejects_nul_before_hashing_or_persistence(
    field: str,
    value: str,
) -> None:
    values = {
        "versioned_arxiv_id": "2012.40076v2",
        "title": "Paper",
        "markdown": "Body",
        "renderer": ArxivRenderer.official,
        "converter_fingerprint": "test-converter-v1",
        "fetched_at": datetime(2026, 1, 2, tzinfo=UTC),
    }
    values[field] = value

    with pytest.raises(ValueError, match="NUL"):
        ArxivReadSnapshotDraft(**values)  # type: ignore[arg-type]


async def test_snapshot_publication_is_immutable_and_versions_are_independent(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    now = datetime(2026, 1, 2, tzinfo=UTC)
    async with session_factory() as session:
        async with session.begin():
            repository = ArxivReadSnapshotRepository(session)
            first = await repository.insert_if_absent(
                _draft("2012.40076v1", "version one", fetched_at=now)
            )
            winner = await repository.insert_if_absent(
                _draft("2012.40076v1", "racing replacement", fetched_at=now)
            )
            second = await repository.insert_if_absent(
                _draft("2012.40076v2", "version two", fetched_at=now)
            )

    assert first.markdown == winner.markdown == "version one"
    assert first.content_hash == winner.content_hash
    assert second.markdown == "version two"
    assert second.content_hash != first.content_hash


async def test_snapshot_access_advances_only_the_retention_timestamp(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    fetched_at = datetime(2026, 1, 2, tzinfo=UTC)
    read_at = fetched_at + timedelta(days=2)
    async with session_factory() as session:
        async with session.begin():
            repository = ArxivReadSnapshotRepository(session)
            original = await repository.insert_if_absent(
                _draft("2012.40076v2", "stable bytes", fetched_at=fetched_at)
            )
            content_hash = original.content_hash
            loaded = await repository.get("2012.40076v2", read_at=read_at)

    assert loaded is not None
    assert loaded.markdown == "stable bytes"
    assert loaded.content_hash == content_hash
    assert loaded.fetched_at == fetched_at
    assert loaded.last_read_at == read_at


async def test_snapshot_cache_hit_does_not_rehash_full_markdown(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fetched_at = datetime(2026, 1, 2, tzinfo=UTC)
    async with session_factory() as session:
        async with session.begin():
            repository = ArxivReadSnapshotRepository(session)
            await repository.insert_if_absent(
                _draft("2012.40076v2", "stable bytes", fetched_at=fetched_at)
            )

    def reject_rehash(_value: bytes):
        raise AssertionError("normal cache hits must not recompute the content hash")

    monkeypatch.setattr(repository_module, "sha256", reject_rehash)
    async with session_factory() as session:
        loaded = await ArxivReadSnapshotRepository(session).get("2012.40076v2")

    assert loaded is not None
    assert loaded.markdown == "stable bytes"
