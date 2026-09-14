from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.maintenance import prune_arxiv_read_snapshots
from app.arxiv.models import ArxivReadSnapshot, ArxivReadSnapshotChatReference
from app.arxiv.repository import ArxivReadSnapshotDraft, ArxivReadSnapshotRepository
from app.chat.assistant_payloads import (
    AssistantExternalSourceArtifactEntry,
    AssistantExternalSourceToolDisplayData,
    AssistantReadSourceInput,
)
from app.chat.context.assistant_metadata import (
    AssistantExternalSourceToolResultPart,
    AssistantTextPart,
    assistant_message_metadata,
    assistant_tool_input_part,
    assistant_tool_output_part,
)
from app.chat.repository import ChatRepository
from doc_processing.arxiv.research import ArxivRenderer
from tests.app.factories import AppTestFactory


def _draft(versioned_arxiv_id: str, *, fetched_at: datetime) -> ArxivReadSnapshotDraft:
    return ArxivReadSnapshotDraft(
        versioned_arxiv_id=versioned_arxiv_id,
        title=f"Paper {versioned_arxiv_id}",
        markdown=f"# Paper\n\nStable text for {versioned_arxiv_id}.",
        renderer=ArxivRenderer.official,
        converter_fingerprint="test-converter-v1",
        fetched_at=fetched_at,
    )


def _arxiv_result_part(
    versioned_arxiv_id: str,
    *,
    result_kind: Literal["search", "fetch"] = "fetch",
) -> AssistantExternalSourceToolResultPart:
    entry = AssistantExternalSourceArtifactEntry(
        source="arxiv",
        article_id=versioned_arxiv_id,
        upstream_source_key=versioned_arxiv_id,
        title="Paper",
        canonical_url=f"https://arxiv.org/abs/{versioned_arxiv_id}",
        section_label_or_tag=None,
        exact_model_visible_text="# Paper",
        canonical_text="# Paper",
        display_markdown="# Paper",
        result_kind=result_kind,
        renderer="official" if result_kind == "fetch" else None,
    )
    return AssistantExternalSourceToolResultPart(
        type="data-external-source-tool-result",
        id=f"arxiv-{result_kind}",
        data=AssistantExternalSourceToolDisplayData(
            result_kind=result_kind,
            entries=(entry,),
        ),
    )


async def test_cleanup_is_bounded_and_preserves_artifacts_across_forks(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    now = datetime(2026, 3, 1, tzinfo=UTC)
    old = now - timedelta(days=60)
    recent = now - timedelta(days=2)
    pinned_id = "2012.40076v1"
    old_unpinned_ids = {"2012.40077v1", "2012.40078v1"}
    recent_id = "2012.40079v1"
    _, source_thread_id = await app_factory.create_thread(title="Snapshot retention")
    source_message_id = uuid4()

    async with session_factory() as session:
        async with session.begin():
            snapshots = ArxivReadSnapshotRepository(session)
            for versioned_arxiv_id in {pinned_id, *old_unpinned_ids}:
                await snapshots.insert_if_absent(
                    _draft(versioned_arxiv_id, fetched_at=old),
                    read_at=old,
                )
            await snapshots.insert_if_absent(
                _draft(recent_id, fetched_at=recent),
                read_at=recent,
            )
            await ChatRepository(session).create_assistant_message(
                thread_id=source_thread_id,
                message_id=source_message_id,
                turn_id=uuid4(),
                metadata_json=assistant_message_metadata(
                    ui_parts=(
                        AssistantTextPart(type="text", text="Answer", state="done"),
                        assistant_tool_output_part(
                            assistant_tool_input_part(
                                tool_name="read_source",
                                tool_call_id="read-arxiv",
                                tool_input=AssistantReadSourceInput(
                                    source="arxiv", reference=pinned_id
                                ),
                                title="Reading source",
                            ),
                            error_text=None,
                        ),
                        _arxiv_result_part(pinned_id),
                        _arxiv_result_part("2012.49999v1", result_kind="search"),
                    ),
                    citation_context=None,
                    checkpoint_id="checkpoint-retention",
                    activity_segment_durations_ms=(0,),
                ),
            )

    async with session_factory() as session:
        repository = ChatRepository(session)
        source_thread = await repository.get_thread_basic(source_thread_id)
        source_message = await repository.get_message(
            source_thread_id, source_message_id
        )
        assert source_thread is not None and source_message is not None
        clone = await repository.fork_thread_at_message(
            source_thread=source_thread,
            assistant_message=source_message,
            open_document_ids=(),
            active_document_id=None,
            page_by_document_id={},
        )
        fork_thread_id = UUID(str(clone.thread.id))
        fork_message_id = clone.message_id_map[source_message_id]
        await session.commit()

    async with session_factory() as session:
        references = set(
            (
                await session.execute(
                    select(
                        ArxivReadSnapshotChatReference.message_id,
                        ArxivReadSnapshotChatReference.versioned_arxiv_id,
                    )
                )
            ).tuples()
        )
    assert references == {
        (source_message_id, pinned_id),
        (fork_message_id, pinned_id),
    }

    first_prune = await prune_arxiv_read_snapshots(
        session_factory,
        cutoff=now - timedelta(days=30),
        batch_size=1,
    )
    assert first_prune.deleted == 1
    async with session_factory() as session:
        remaining_ids = set(
            await session.scalars(select(ArxivReadSnapshot.versioned_arxiv_id))
        )
    assert pinned_id in remaining_ids
    assert recent_id in remaining_ids
    assert len(old_unpinned_ids & remaining_ids) == 1

    async with session_factory() as session:
        repository = ChatRepository(session)
        source_thread = await repository.get_thread_basic(source_thread_id)
        assert source_thread is not None
        await repository.delete_thread(source_thread)
        await session.commit()
    second_prune = await prune_arxiv_read_snapshots(
        session_factory,
        cutoff=now - timedelta(days=30),
        batch_size=10,
    )
    assert second_prune.deleted == 1
    async with session_factory() as session:
        assert await session.get(ArxivReadSnapshot, pinned_id) is not None

    async with session_factory() as session:
        repository = ChatRepository(session)
        fork_thread = await repository.get_thread_basic(fork_thread_id)
        assert fork_thread is not None
        await repository.delete_thread(fork_thread)
        await session.commit()
    final_prune = await prune_arxiv_read_snapshots(
        session_factory,
        cutoff=now - timedelta(days=30),
        batch_size=10,
    )
    assert final_prune.deleted == 1
    async with session_factory() as session:
        assert await session.get(ArxivReadSnapshot, pinned_id) is None
        assert await session.get(ArxivReadSnapshot, recent_id) is not None
