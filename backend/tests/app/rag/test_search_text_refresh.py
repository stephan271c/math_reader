from __future__ import annotations

from uuid import uuid4

from sqlalchemy import select

from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.rag.models import DocumentChunk
from app.rag import search_text_refresh
from app.rag.search_text_refresh import refresh_search_text
from doc_processing.retrieval.search_normalization import normalize_search_text
from tests.app.rag.chunk_helpers import persisted_chunk


async def test_search_text_refresh_reports_dry_run_and_updates_only_stale_rows(
    session_factory,
) -> None:
    document_id = uuid4()
    stale = persisted_chunk(document_id, "stale", [0.1, 0.2])
    stale.text = r"Compact groups map $x \rightarrow y$."
    stale.search_text = "legacy compact groups x to y"
    current = persisted_chunk(document_id, "current", [0.2, 0.1])
    current.text = "Current normalized chunk."
    current.search_text = normalize_search_text(current.text)

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Refresh",
                original_filename="refresh.pdf",
                file_size=1,
                checksum_sha256="f" * 64,
                status=DocumentStatus.indexed,
            )
        )
        session.add_all([stale, current])
        await session.commit()

    dry_run = await refresh_search_text(
        session_factory,
        document_id=document_id,
        dry_run=True,
        batch_size=1,
    )
    assert (dry_run.scanned, dry_run.changed, dry_run.updated) == (2, 1, 0)

    applied = await refresh_search_text(
        session_factory,
        document_id=document_id,
        dry_run=False,
        batch_size=1,
    )
    assert (applied.scanned, applied.changed, applied.updated) == (2, 1, 1)

    async with session_factory() as session:
        stored = {
            chunk.chunk_id: chunk.search_text
            for chunk in (
                await session.execute(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == document_id
                    )
                )
            ).scalars()
        }
    assert stored == {
        "stale": normalize_search_text(stale.text),
        "current": normalize_search_text(current.text),
    }


async def test_search_text_refresh_run_uses_explicit_session_factory(
    session_factory,
    capsys,
) -> None:
    args = search_text_refresh.build_parser().parse_args(["--all", "--dry-run"])

    exit_code = await search_text_refresh.run(
        args,
        session_factory=session_factory,
    )

    assert exit_code == 0
    assert capsys.readouterr().out == (
        f"profile={search_text_refresh.SEARCH_NORMALIZATION_PROFILE} "
        "scanned=0 changed=0 updated=0\n"
    )
