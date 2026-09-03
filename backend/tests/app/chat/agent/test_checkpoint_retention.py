from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

import app.db.models  # noqa: F401
import app.chat.agent.checkpoint_retention as retention_module
from app.chat.agent.checkpoint_retention import (
    BlobVersion,
    CheckpointRecord,
    LangGraphCheckpointPruneResult,
    LangGraphCheckpointRetentionService,
    UnsafeCheckpointNamespace,
    _parse_checkpoint_record,
    _parse_pdf_chat_thread_key,
    _plan_live_namespace_cleanup,
)
from app.core.daily_run import DailyRunGate
from app.chat.agent.runtime_config import (
    CHAT_CHECKPOINT_KIND_METADATA_KEY,
    CHAT_HUMAN_MESSAGE_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.runs.mutation import ChatMutationAuthority


NOW = datetime(2026, 9, 3, tzinfo=UTC)
CUTOFF = NOW - timedelta(days=30)
OLD = CUTOFF - timedelta(seconds=1)
RECENT = CUTOFF + timedelta(seconds=1)


def _record(
    checkpoint_id: str,
    *,
    turn_id: UUID,
    parent: str | None = None,
    activity_at: datetime = OLD,
    producer_id: UUID | None = None,
    human_id: UUID | None = None,
    blobs: tuple[tuple[str, str], ...] = (),
) -> CheckpointRecord:
    if (producer_id is None) == (human_id is None):
        raise ValueError("Record must have exactly one checkpoint owner.")
    return CheckpointRecord(
        checkpoint_id=checkpoint_id,
        parent_checkpoint_id=parent,
        activity_at=activity_at,
        turn_id=turn_id,
        producer_assistant_run_id=producer_id,
        input_human_message_id=human_id,
        blob_versions=frozenset(BlobVersion(*blob) for blob in blobs),
    )


def _human(
    *,
    thread_id: UUID,
    message_id: UUID,
    turn_id: UUID,
    checkpoint_id: str | None,
    index: int,
) -> ChatMessage:
    return ChatMessage(
        id=message_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        parts_json={"parts": []},
        search_text="question",
        canonical_index=index,
        metadata_json=None,
        input_checkpoint_id=checkpoint_id,
        turn_id=turn_id,
    )


def _assistant(
    *,
    thread_id: UUID,
    message_id: UUID,
    turn_id: UUID,
    checkpoint_id: str,
    index: int,
) -> ChatMessage:
    return ChatMessage(
        id=message_id,
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        parts_json={"parts": []},
        search_text="answer",
        canonical_index=index,
        metadata_json={"checkpoint_id": checkpoint_id},
        input_checkpoint_id=None,
        turn_id=turn_id,
    )


def test_unanswered_human_protects_every_attempt_without_an_age_limit() -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    human_id = uuid4()
    first_attempt = uuid4()
    second_attempt = uuid4()
    records = (
        _record("input", turn_id=turn_id, human_id=human_id),
        _record(
            "failed-1",
            turn_id=turn_id,
            parent="input",
            producer_id=first_attempt,
        ),
        _record(
            "failed-2",
            turn_id=turn_id,
            parent="input",
            producer_id=second_attempt,
        ),
    )

    plan = _plan_live_namespace_cleanup(
        thread_id=thread_id,
        records=records,
        canonical_messages=(
            _human(
                thread_id=thread_id,
                message_id=human_id,
                turn_id=turn_id,
                checkpoint_id="input",
                index=0,
            ),
        ),
        cutoff=CUTOFF,
    )

    assert plan.checkpoint_ids == ()


def test_successful_retry_makes_expired_sibling_collectible() -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    human_id = uuid4()
    failed_id = uuid4()
    successful_id = uuid4()
    records = (
        _record("input", turn_id=turn_id, human_id=human_id),
        _record(
            "failed",
            turn_id=turn_id,
            parent="input",
            producer_id=failed_id,
            blobs=(("messages", "failed-version"),),
        ),
        _record(
            "canonical",
            turn_id=turn_id,
            parent="input",
            producer_id=successful_id,
            blobs=(("messages", "shared-version"),),
        ),
    )

    plan = _plan_live_namespace_cleanup(
        thread_id=thread_id,
        records=records,
        canonical_messages=(
            _human(
                thread_id=thread_id,
                message_id=human_id,
                turn_id=turn_id,
                checkpoint_id="input",
                index=0,
            ),
            _assistant(
                thread_id=thread_id,
                message_id=successful_id,
                turn_id=turn_id,
                checkpoint_id="canonical",
                index=1,
            ),
        ),
        cutoff=CUTOFF,
    )

    assert plan.checkpoint_ids == ("failed",)
    assert plan.candidate_blob_versions == (BlobVersion("messages", "failed-version"),)


def test_abandoned_component_uses_its_newest_checkpoint_activity() -> None:
    thread_id = uuid4()
    canonical_turn = uuid4()
    abandoned_turn = uuid4()
    human_id = uuid4()
    canonical_id = uuid4()
    abandoned_id = uuid4()
    records = (
        _record("input", turn_id=canonical_turn, human_id=human_id),
        _record(
            "canonical",
            turn_id=canonical_turn,
            parent="input",
            producer_id=canonical_id,
        ),
        _record(
            "old-prefix",
            turn_id=abandoned_turn,
            parent="canonical",
            producer_id=abandoned_id,
        ),
        _record(
            "recent-tip",
            turn_id=abandoned_turn,
            parent="old-prefix",
            activity_at=RECENT,
            producer_id=abandoned_id,
        ),
    )
    messages = (
        _human(
            thread_id=thread_id,
            message_id=human_id,
            turn_id=canonical_turn,
            checkpoint_id="input",
            index=0,
        ),
        _assistant(
            thread_id=thread_id,
            message_id=canonical_id,
            turn_id=canonical_turn,
            checkpoint_id="canonical",
            index=1,
        ),
    )

    before_grace = _plan_live_namespace_cleanup(
        thread_id=thread_id,
        records=records,
        canonical_messages=messages,
        cutoff=CUTOFF,
    )
    after_grace = _plan_live_namespace_cleanup(
        thread_id=thread_id,
        records=tuple(
            _record(
                record.checkpoint_id,
                turn_id=record.turn_id,
                parent=record.parent_checkpoint_id,
                activity_at=OLD,
                producer_id=record.producer_assistant_run_id,
                human_id=record.input_human_message_id,
            )
            for record in records
        ),
        canonical_messages=messages,
        cutoff=CUTOFF,
    )

    assert before_grace.checkpoint_ids == ()
    assert after_grace.checkpoint_ids == ("old-prefix", "recent-tip")


def test_checkpoint_at_the_exact_cutoff_is_not_deleted() -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    producer_id = uuid4()

    plan = _plan_live_namespace_cleanup(
        thread_id=thread_id,
        records=(
            _record(
                "at-cutoff",
                turn_id=turn_id,
                activity_at=CUTOFF,
                producer_id=producer_id,
            ),
        ),
        canonical_messages=(),
        cutoff=CUTOFF,
    )

    assert plan.checkpoint_ids == ()


def test_cleanup_limits_each_namespace_to_one_whole_branch_component() -> None:
    thread_id = uuid4()
    first_turn = uuid4()
    second_turn = uuid4()
    records = (
        _record("branch-a", turn_id=first_turn, producer_id=uuid4()),
        _record("branch-b", turn_id=second_turn, producer_id=uuid4()),
    )

    first_plan = _plan_live_namespace_cleanup(
        thread_id=thread_id,
        records=records,
        canonical_messages=(),
        cutoff=CUTOFF,
        max_components=1,
    )
    next_plan = _plan_live_namespace_cleanup(
        thread_id=thread_id,
        records=(records[1],),
        canonical_messages=(),
        cutoff=CUTOFF,
        max_components=1,
    )

    assert first_plan.checkpoint_ids == ("branch-a",)
    assert next_plan.checkpoint_ids == ("branch-b",)


def test_replaced_input_and_response_are_one_abandoned_component() -> None:
    thread_id = uuid4()
    base_turn = uuid4()
    replaced_turn = uuid4()
    base_human = uuid4()
    base_assistant = uuid4()
    replacement_human = uuid4()
    old_assistant = uuid4()
    new_assistant = uuid4()
    records = (
        _record("base-input", turn_id=base_turn, human_id=base_human),
        _record(
            "base",
            turn_id=base_turn,
            parent="base-input",
            producer_id=base_assistant,
        ),
        _record(
            "old-input",
            turn_id=replaced_turn,
            parent="base",
            human_id=replacement_human,
        ),
        _record(
            "old-response",
            turn_id=replaced_turn,
            parent="old-input",
            producer_id=old_assistant,
        ),
        _record(
            "new-input",
            turn_id=replaced_turn,
            parent="base",
            human_id=replacement_human,
        ),
        _record(
            "new-response",
            turn_id=replaced_turn,
            parent="new-input",
            producer_id=new_assistant,
        ),
    )
    messages = (
        _human(
            thread_id=thread_id,
            message_id=base_human,
            turn_id=base_turn,
            checkpoint_id="base-input",
            index=0,
        ),
        _assistant(
            thread_id=thread_id,
            message_id=base_assistant,
            turn_id=base_turn,
            checkpoint_id="base",
            index=1,
        ),
        _human(
            thread_id=thread_id,
            message_id=replacement_human,
            turn_id=replaced_turn,
            checkpoint_id="new-input",
            index=2,
        ),
        _assistant(
            thread_id=thread_id,
            message_id=new_assistant,
            turn_id=replaced_turn,
            checkpoint_id="new-response",
            index=3,
        ),
    )

    plan = _plan_live_namespace_cleanup(
        thread_id=thread_id,
        records=records,
        canonical_messages=messages,
        cutoff=CUTOFF,
    )

    assert plan.checkpoint_ids == ("old-input", "old-response")


def test_legacy_unanswered_human_protects_all_producers_for_its_turn() -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    human_id = uuid4()
    records = (
        _record("attempt-a", turn_id=turn_id, producer_id=uuid4()),
        _record("attempt-b", turn_id=turn_id, producer_id=uuid4()),
    )

    plan = _plan_live_namespace_cleanup(
        thread_id=thread_id,
        records=records,
        canonical_messages=(
            _human(
                thread_id=thread_id,
                message_id=human_id,
                turn_id=turn_id,
                checkpoint_id=None,
                index=0,
            ),
        ),
        cutoff=CUTOFF,
    )

    assert plan.checkpoint_ids == ()


def test_adjacent_canonical_humans_fail_closed() -> None:
    thread_id = uuid4()
    first_turn = uuid4()
    second_turn = uuid4()
    first_human = uuid4()
    second_human = uuid4()
    records = (
        _record("first-input", turn_id=first_turn, human_id=first_human),
        _record("second-input", turn_id=second_turn, human_id=second_human),
    )

    with pytest.raises(UnsafeCheckpointNamespace, match="adjacent human"):
        _plan_live_namespace_cleanup(
            thread_id=thread_id,
            records=records,
            canonical_messages=(
                _human(
                    thread_id=thread_id,
                    message_id=first_human,
                    turn_id=first_turn,
                    checkpoint_id="first-input",
                    index=0,
                ),
                _human(
                    thread_id=thread_id,
                    message_id=second_human,
                    turn_id=second_turn,
                    checkpoint_id="second-input",
                    index=1,
                ),
            ),
            cutoff=CUTOFF,
        )


@pytest.mark.parametrize("failure", ["missing", "cycle"])
def test_inconsistent_checkpoint_graph_fails_closed(failure: str) -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    producer_id = uuid4()
    parent = "absent" if failure == "missing" else "child"
    records = (
        _record(
            "child",
            turn_id=turn_id,
            parent=parent,
            producer_id=producer_id,
        ),
    )

    with pytest.raises(UnsafeCheckpointNamespace):
        _plan_live_namespace_cleanup(
            thread_id=thread_id,
            records=records,
            canonical_messages=(),
            cutoff=CUTOFF,
        )


def test_later_canonical_assistant_requires_the_previous_canonical_ancestry() -> None:
    thread_id = uuid4()
    first_turn = uuid4()
    second_turn = uuid4()
    first_human = uuid4()
    second_human = uuid4()
    first_assistant = uuid4()
    second_assistant = uuid4()
    records = (
        _record("first-input", turn_id=first_turn, human_id=first_human),
        _record(
            "first-output",
            turn_id=first_turn,
            parent="first-input",
            producer_id=first_assistant,
        ),
        _record("second-input", turn_id=second_turn, human_id=second_human),
        _record(
            "second-output",
            turn_id=second_turn,
            parent="second-input",
            producer_id=second_assistant,
        ),
    )
    messages = (
        _human(
            thread_id=thread_id,
            message_id=first_human,
            turn_id=first_turn,
            checkpoint_id="first-input",
            index=0,
        ),
        _assistant(
            thread_id=thread_id,
            message_id=first_assistant,
            turn_id=first_turn,
            checkpoint_id="first-output",
            index=1,
        ),
        _human(
            thread_id=thread_id,
            message_id=second_human,
            turn_id=second_turn,
            checkpoint_id="second-input",
            index=2,
        ),
        _assistant(
            thread_id=thread_id,
            message_id=second_assistant,
            turn_id=second_turn,
            checkpoint_id="second-output",
            index=3,
        ),
    )

    with pytest.raises(UnsafeCheckpointNamespace, match="truncated"):
        _plan_live_namespace_cleanup(
            thread_id=thread_id,
            records=records,
            canonical_messages=messages,
            cutoff=CUTOFF,
        )


def test_checkpoint_row_parser_accepts_reserved_clean_root_and_shared_blobs() -> None:
    thread_id = uuid4()
    human_id = uuid4()
    turn_id = uuid4()
    checkpoint_id = "checkpoint-input"
    namespace_key = f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}"
    parsed = _parse_checkpoint_record(
        {
            "checkpoint_ns": "",
            "checkpoint_id": checkpoint_id,
            "parent_checkpoint_id": PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
            "checkpoint": {
                "id": checkpoint_id,
                "ts": OLD.isoformat(),
                "channel_versions": {"messages": "v1", "context": "v2"},
            },
            "metadata": {
                CHAT_THREAD_ID_METADATA_KEY: str(thread_id),
                PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
                CHAT_TURN_ID_METADATA_KEY: str(turn_id),
                CHAT_CHECKPOINT_KIND_METADATA_KEY: PDF_CHAT_TURN_INPUT_CHECKPOINT_KIND,
                CHAT_HUMAN_MESSAGE_ID_METADATA_KEY: str(human_id),
            },
        },
        thread_id=thread_id,
        namespace_key=namespace_key,
    )

    assert parsed.parent_checkpoint_id is None
    assert parsed.input_human_message_id == human_id
    assert parsed.blob_versions == {
        BlobVersion("messages", "v1"),
        BlobVersion("context", "v2"),
    }


def test_checkpoint_row_parser_treats_naive_activity_as_unsafe() -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    producer_id = uuid4()
    checkpoint_id = "checkpoint-output"
    namespace_key = f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}"

    with pytest.raises(UnsafeCheckpointNamespace, match="activity time"):
        _parse_checkpoint_record(
            {
                "checkpoint_ns": "",
                "checkpoint_id": checkpoint_id,
                "parent_checkpoint_id": None,
                "checkpoint": {
                    "id": checkpoint_id,
                    "ts": "2026-01-01T00:00:00",
                    "channel_versions": {},
                },
                "metadata": {
                    CHAT_THREAD_ID_METADATA_KEY: str(thread_id),
                    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
                    CHAT_TURN_ID_METADATA_KEY: str(turn_id),
                    "chat_assistant_run_id": str(producer_id),
                },
            },
            thread_id=thread_id,
            namespace_key=namespace_key,
        )


@pytest.mark.parametrize(
    "value",
    [
        "foreign:00000000-0000-0000-0000-000000000001",
        "pdf_chat_agent_v2:00000000-0000-0000-0000-000000000001",
        "pdf_chat_agent_v1:not-a-uuid",
        "pdf_chat_agent_v1:00000000000000000000000000000001",
        "pdf_chat_agent_v1:00000000-0000-0000-0000-000000000001:extra",
    ],
)
def test_namespace_parser_rejects_foreign_or_malformed_ids(value: str) -> None:
    with pytest.raises(ValueError):
        _parse_pdf_chat_thread_key(value)


def test_namespace_parser_accepts_only_the_exact_current_shape() -> None:
    thread_id = UUID("00000000-0000-0000-0000-000000000001")

    assert (
        _parse_pdf_chat_thread_key(f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}") == thread_id
    )


async def test_daily_cleanup_retries_failures_and_gates_only_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    class FakeRetentionService:
        def __init__(
            self,
            _session_factory: object,
            *,
            mutation_authority: object,
        ) -> None:
            assert mutation_authority is authority
            pass

        async def prune(
            self,
            *,
            cutoff: datetime,
            batch_size: int,
        ) -> LangGraphCheckpointPruneResult:
            nonlocal attempts
            attempts += 1
            assert batch_size == 7
            if attempts == 1:
                raise RuntimeError("database unavailable")
            return LangGraphCheckpointPruneResult(cutoff=cutoff)

    monkeypatch.setattr(
        retention_module,
        "LangGraphCheckpointRetentionService",
        FakeRetentionService,
    )
    gate = DailyRunGate()
    authority = object()

    first = await retention_module.run_daily_langgraph_checkpoint_prune(
        object(),  # type: ignore[arg-type]
        mutation_authority=authority,  # type: ignore[arg-type]
        gate=gate,
        run_at=NOW,
        retention=timedelta(days=30),
        batch_size=7,
    )
    second = await retention_module.run_daily_langgraph_checkpoint_prune(
        object(),  # type: ignore[arg-type]
        mutation_authority=authority,  # type: ignore[arg-type]
        gate=gate,
        run_at=NOW,
        retention=timedelta(days=30),
        batch_size=7,
    )
    gated = await retention_module.run_daily_langgraph_checkpoint_prune(
        object(),  # type: ignore[arg-type]
        mutation_authority=authority,  # type: ignore[arg-type]
        gate=gate,
        run_at=NOW,
        retention=timedelta(days=30),
        batch_size=7,
    )

    assert first is None
    assert second == LangGraphCheckpointPruneResult(cutoff=CUTOFF)
    assert gated is None
    assert attempts == 2


async def test_namespace_cleanup_waits_for_chat_mutation_authority() -> None:
    entered_session_factory = asyncio.Event()

    def unavailable_session_factory():
        entered_session_factory.set()
        raise RuntimeError("stop after acquiring authority")

    authority = ChatMutationAuthority(unavailable_session_factory)  # type: ignore[arg-type]
    service = LangGraphCheckpointRetentionService(
        unavailable_session_factory,  # type: ignore[arg-type]
        mutation_authority=authority,
    )
    namespace_key = f"{PDF_CHAT_CHECKPOINT_NS}:{uuid4()}"

    async with authority.local_chat_mutation():
        cleanup = asyncio.create_task(
            service._prune_namespace(
                namespace_key=namespace_key,
                cutoff=CUTOFF,
            )
        )
        await asyncio.sleep(0)
        assert not entered_session_factory.is_set()
        assert not cleanup.done()

    with pytest.raises(RuntimeError, match="after acquiring authority"):
        await cleanup
    assert entered_session_factory.is_set()
