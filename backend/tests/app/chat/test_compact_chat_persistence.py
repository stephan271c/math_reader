from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from uuid import UUID, uuid4

from alembic import command
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import CheckpointTuple
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.db.models  # noqa: F401 - configure every ORM relationship

from app.chat.checkpoints import CanonicalCheckpointError, canonical_ref_from_assistant
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpoint_preflight import (
    RetainedCheckpointPreflightError,
    RetainedCheckpointStatus,
    audit_retained_checkpoint_heads,
    require_retained_checkpoint_heads,
)
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    CHAT_THREAD_ID_METADATA_KEY,
    CHAT_TURN_ID_METADATA_KEY,
    PDF_CHAT_CHECKPOINT_NS,
    PDF_CHAT_CHECKPOINT_NS_METADATA_KEY,
)
from app.chat.context.assistant_metadata import (
    AssistantStepStartPart,
    AssistantTextPart,
    assistant_message_metadata,
    assistant_metadata_from_storage,
    assistant_metadata_to_storage,
)
from app.chat.context.selection_types import (
    ChatSelection,
    ChatSelectionDecodeError,
    ChatSelectionPage,
    ChatSelectionRect,
    compact_chat_selections_from_storage,
    compact_chat_selections_to_storage,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.models import ChatThreadCreationRequest
from app.documents.models import DocumentChatAnchor
from app.chat.public_metadata import project_public_chat_message_metadata
from app.db.base import Base
from tests.app.chat_message_test_support import stage_synthetic_chat_message
from tests.app.factories import AppTestFactory
from tests.app.db.migration_test_support import migration_database


_MIGRATION_PATH = (
    Path(__file__).parents[3] / "alembic" / "versions" / "0082_compact_chat.py"
)
_SPEC = spec_from_file_location("compact_chat_migration", _MIGRATION_PATH)
assert _SPEC is not None and _SPEC.loader is not None
migration = module_from_spec(_SPEC)
_SPEC.loader.exec_module(migration)


def _selection() -> ChatSelection:
    return ChatSelection(
        document_id=uuid4(),
        document_title="Historical title",
        pages=(
            ChatSelectionPage(
                page_index=2,
                rects=(ChatSelectionRect(x0=1, y0=2, x1=3, y1=4),),
            ),
        ),
        text="Selected theorem",
    )


def test_compact_selection_storage_contains_only_product_attachment_fields() -> None:
    stored = compact_chat_selections_to_storage((_selection(),))

    assert set(stored[0]) == {
        "document_id",
        "document_title",
        "selected_text",
        "pages",
    }
    hydrated = compact_chat_selections_from_storage(stored, require_non_empty=True)
    assert hydrated[0].text == "Selected theorem"
    assert not hasattr(hydrated[0], "source_offsets")
    assert not hasattr(hydrated[0], "sentence_indices")

    with pytest.raises(ChatSelectionDecodeError):
        compact_chat_selections_from_storage(
            [stored[0] | {"source_offsets": {"start": 1, "end": 2}}]
        )


def test_compact_tables_drop_replay_provenance_and_generic_timestamps() -> None:
    assert "turn_context_json" not in ChatMessage.__table__.c
    assert "created_at" not in ChatMessage.__table__.c
    assert "updated_at" not in ChatMessage.__table__.c
    assert "created_at" not in ChatThreadCreationRequest.__table__.c
    assert "updated_at" not in ChatThreadCreationRequest.__table__.c
    assert "source_offsets_json" not in DocumentChatAnchor.__table__.c
    assert "sentence_indices_json" not in DocumentChatAnchor.__table__.c
    message_fk = next(
        foreign_key
        for foreign_key in DocumentChatAnchor.__table__.foreign_key_constraints
        if tuple(foreign_key.column_keys) == ("message_id",)
    )
    assert message_fk.ondelete == "CASCADE"
    submitted_check = next(
        constraint
        for constraint in DocumentChatAnchor.__table__.constraints
        if constraint.name
        == "ck_document_chat_anchors_linked_submitted_selection_index"
    )
    assert "message_id IS NOT NULL AND selection_index IS NOT NULL" in str(
        submitted_check.sqltext  # type: ignore[attr-defined]
    )


def test_assistant_metadata_has_one_display_authority_and_id_only_checkpoint() -> None:
    metadata = assistant_message_metadata(
        ui_parts=(AssistantTextPart(type="text", text="answer", state="done"),),
        citation_context=None,
        checkpoint_id="checkpoint-1",
    )

    assert assistant_metadata_to_storage(metadata) == {
        "ui_parts": [{"type": "text", "text": "answer", "state": "done"}],
        "checkpoint_id": "checkpoint-1",
    }
    with pytest.raises(ValueError, match="step-start"):
        assistant_message_metadata(
            ui_parts=(AssistantStepStartPart(type="step-start"),),
            citation_context=None,
            checkpoint_id="checkpoint-1",
        )


def test_checkpoint_identity_is_reconstructed_from_owning_assistant_row() -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    assistant_id = uuid4()
    row = ChatMessage(
        id=assistant_id,
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        content="",
        canonical_index=1,
        metadata_json={"checkpoint_id": "checkpoint-1"},
        turn_id=turn_id,
    )

    assert canonical_ref_from_assistant(row, thread_id=thread_id).to_metadata() == {
        "checkpoint_id": "checkpoint-1",
        "turn_id": str(turn_id),
        "producer_assistant_run_id": str(assistant_id),
    }


def test_missing_checkpoint_reference_does_not_block_history_projection() -> None:
    message_id = uuid4()
    stored = {"ui_parts": [{"type": "text", "text": "still readable", "state": "done"}]}
    assert (
        assistant_metadata_from_storage(stored, message_id=message_id).checkpoint_id
        is None
    )
    projected = project_public_chat_message_metadata(
        message_id=message_id,
        role=ChatMessageRole.ai,
        metadata=stored,
    )
    assert projected is not None
    assert projected.ui_parts[0].text == "still readable"  # type: ignore[union-attr]


def test_migration_preserves_interleaving_and_remaps_annotation_indexes() -> None:
    assistant_id = uuid4()
    turn_id = uuid4()
    compact = migration._assistant_metadata(
        message_id=assistant_id,
        turn_id=turn_id,
        content="AB",
        metadata={
            "message_schema_version": 4,
            "ui_parts": [
                {"type": "step-start"},
                {"type": "text", "text": "A", "state": "done"},
                {
                    "type": "tool-read_file",
                    "toolCallId": "read-1",
                    "state": "output-available",
                    "title": "Reading PDF markdown",
                    "input": {"summary": "Reading the current PDF"},
                },
                {"type": "text", "text": "B", "state": "done"},
                {
                    "type": "data-statement-mention-annotations",
                    "data": {
                        "occurrences": [
                            {
                                "text_part_index": 3,
                                "start_utf16": 0,
                                "end_utf16": 1,
                                "overlap_group": None,
                                "statement_index": 1,
                                "statement_name": "B",
                            }
                        ]
                    },
                },
            ],
            "citation_context": {"current_pdf_document_id": "document-1"},
            "canonical_checkpoint": {
                "checkpoint_id": "checkpoint-1",
                "turn_id": str(turn_id),
                "producer_assistant_run_id": str(assistant_id),
            },
            "empty_response": True,
            "model_route": {"requested": {}, "actual": []},
        },
    )

    assert [part["type"] for part in compact["ui_parts"]] == [
        "text",
        "tool-read_file",
        "text",
        "data-statement-mention-annotations",
    ]
    assert compact["ui_parts"][-1]["data"]["occurrences"][0]["text_part_index"] == 2
    assert set(compact) == {"ui_parts", "citation_context", "checkpoint_id"}


def test_migration_rejects_contradictory_duplicate_authorities() -> None:
    with pytest.raises(RuntimeError, match="contradictory scalar and UI text"):
        migration._assistant_metadata(
            message_id=uuid4(),
            turn_id=uuid4(),
            content="scalar",
            metadata={"ui_parts": [{"type": "text", "text": "parts", "state": "done"}]},
        )
    document_id = str(uuid4())
    pages = [
        {
            "page_index": 0,
            "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
        }
    ]
    with pytest.raises(RuntimeError, match="contradictory selection authorities"):
        migration._human_metadata(
            message_id=uuid4(),
            metadata={
                "selections": [
                    {
                        "document_id": document_id,
                        "document_title": "Title",
                        "text": "public",
                        "pages": pages,
                    }
                ]
            },
            turn_context={
                "selections": [
                    {
                        "document_id": document_id,
                        "document_title": "Title",
                        "text": "replay",
                        "pages": pages,
                    }
                ]
            },
        )


@pytest.mark.parametrize(
    "selection",
    [
        {
            "document_id": "not-a-uuid",
            "document_title": "Title",
            "selected_text": "text",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                }
            ],
        },
        {
            "document_id": str(uuid4()),
            "document_title": "Title",
            "selected_text": "text",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 0, "x1": 0, "y1": 1}],
                }
            ],
        },
        {
            "document_id": str(uuid4()),
            "document_title": "Title",
            "selected_text": "   ",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 1, "y1": 1}],
                }
            ],
        },
    ],
)
def test_migration_rejects_malformed_compact_selections(
    selection: dict[str, object],
) -> None:
    with pytest.raises(RuntimeError, match="compact selection|selected_text"):
        migration._compact_selection(selection, context="selection")


def test_migration_rejects_malformed_durable_ui_parts() -> None:
    with pytest.raises(RuntimeError, match="compact metadata"):
        migration._assistant_metadata(
            message_id=uuid4(),
            turn_id=uuid4(),
            content="",
            metadata={
                "ui_parts": [
                    {
                        "type": "tool-read_file",
                        "state": "output-available",
                    }
                ]
            },
        )
    with pytest.raises(RuntimeError, match="compact metadata"):
        migration._assistant_metadata(
            message_id=uuid4(),
            turn_id=uuid4(),
            content="answer",
            metadata={
                "ui_parts": [{"type": "text", "text": "answer", "state": "done"}],
                "citation_context": None,
            },
        )


def test_migration_audits_submitted_anchor_projection() -> None:
    metadata = sa.MetaData()
    messages = sa.Table(
        "chat_messages",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("thread_id", sa.Uuid(), nullable=False),
        sa.Column("role", sa.String(), nullable=False),
        sa.Column("metadata_json", sa.JSON()),
    )
    anchors = sa.Table(
        "document_chat_anchors",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("thread_id", sa.Uuid(), nullable=False),
        sa.Column("message_id", sa.Uuid()),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("selection_index", sa.Integer()),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("pages_json", sa.JSON(), nullable=False),
    )
    engine = sa.create_engine("sqlite://")
    metadata.create_all(engine)
    thread_id = uuid4()
    message_id = uuid4()
    document_id = uuid4()
    pages = [
        {
            "page_index": 0,
            "rects": [{"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}],
        }
    ]
    with engine.begin() as bind:
        bind.execute(
            messages.insert().values(
                id=message_id,
                thread_id=thread_id,
                role="human",
                metadata_json={
                    "selections": [
                        {
                            "document_id": str(document_id),
                            "document_title": "Notes",
                            "selected_text": "selection",
                            "pages": pages,
                        }
                    ]
                },
            )
        )
        anchor_id = uuid4()
        bind.execute(
            anchors.insert().values(
                id=anchor_id,
                thread_id=thread_id,
                message_id=message_id,
                document_id=document_id,
                selection_index=0,
                source="submitted_selection",
                pages_json=pages,
            )
        )
        migration._audit_submitted_anchors(bind)
        bind.execute(
            anchors.update()
            .where(anchors.c.id == anchor_id)
            .values(pages_json=[{"page_index": 9, "rects": pages[0]["rects"]}])
        )
        with pytest.raises(RuntimeError, match="contradicts its selection pages"):
            migration._audit_submitted_anchors(bind)


def test_migration_reports_missing_retained_heads_without_blocking_upgrade() -> None:
    metadata = sa.MetaData()
    messages = sa.Table(
        "chat_messages",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("thread_id", sa.Uuid(), nullable=False),
        sa.Column("role", sa.String(), nullable=False),
        sa.Column("metadata_json", sa.JSON()),
    )
    checkpoints = sa.Table(
        "checkpoints",
        metadata,
        sa.Column("thread_id", sa.Text(), nullable=False),
        sa.Column("checkpoint_ns", sa.Text(), nullable=False),
        sa.Column("checkpoint_id", sa.Text(), nullable=False),
    )
    engine = sa.create_engine("sqlite://")
    metadata.create_all(engine)
    thread_id = uuid4()
    assistant_id = uuid4()
    with engine.begin() as bind:
        bind.execute(
            messages.insert().values(
                id=assistant_id,
                thread_id=thread_id,
                role="ai",
                metadata_json={"checkpoint_id": "checkpoint-present"},
            )
        )
        bind.execute(
            checkpoints.insert().values(
                thread_id=f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}",
                checkpoint_ns="",
                checkpoint_id="checkpoint-present",
            )
        )
        assert migration._audit_same_database_checkpoint_heads(bind) is True
        bind.execute(checkpoints.delete())
        with pytest.warns(RuntimeWarning, match=str(assistant_id)):
            assert migration._audit_same_database_checkpoint_heads(bind) is True
        assert bind.scalar(sa.select(sa.func.count()).select_from(checkpoints)) == 0
        assert bind.scalar(
            sa.select(messages.c.metadata_json).where(messages.c.id == assistant_id)
        ) == {"checkpoint_id": "checkpoint-present"}
        checkpoints.drop(bind)
        assert migration._audit_same_database_checkpoint_heads(bind) is False


def test_migration_diagnostic_does_not_gate_on_unsupported_checkpoint_schema() -> None:
    metadata = sa.MetaData()
    messages = sa.Table(
        "chat_messages",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("thread_id", sa.Uuid(), nullable=False),
        sa.Column("role", sa.String(), nullable=False),
        sa.Column("metadata_json", sa.JSON()),
    )
    sa.Table(
        "checkpoints",
        metadata,
        sa.Column("unsupported_identity", sa.Text(), nullable=False),
    )
    engine = sa.create_engine("sqlite://")
    metadata.create_all(engine)
    assistant_id = uuid4()
    with engine.begin() as bind:
        bind.execute(
            messages.insert().values(
                id=assistant_id,
                thread_id=uuid4(),
                role="ai",
                metadata_json={"checkpoint_id": "preserved-head"},
            )
        )

        with pytest.warns(RuntimeWarning, match="unsupported schema"):
            assert migration._audit_same_database_checkpoint_heads(bind) is True

        assert bind.scalar(
            sa.select(messages.c.metadata_json).where(messages.c.id == assistant_id)
        ) == {"checkpoint_id": "preserved-head"}


def test_migration_checkpoint_diagnostic_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = sa.MetaData()
    messages = sa.Table(
        "chat_messages",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("thread_id", sa.Uuid(), nullable=False),
        sa.Column("role", sa.String(), nullable=False),
        sa.Column("metadata_json", sa.JSON()),
    )
    sa.Table(
        "checkpoints",
        metadata,
        sa.Column("thread_id", sa.Text(), nullable=False),
        sa.Column("checkpoint_ns", sa.Text(), nullable=False),
        sa.Column("checkpoint_id", sa.Text(), nullable=False),
    )
    engine = sa.create_engine("sqlite://")
    metadata.create_all(engine)
    monkeypatch.setattr(migration, "_CHECKPOINT_DIAGNOSTIC_LIMIT", 2)
    checkpoint_selects: list[str] = []

    def record_checkpoint_select(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        if (
            statement.lstrip().upper().startswith("SELECT")
            and "checkpoints" in statement
        ):
            checkpoint_selects.append(statement)

    sa.event.listen(engine, "before_cursor_execute", record_checkpoint_select)
    thread_id = uuid4()
    assistant_ids = [UUID(int=index) for index in range(1, 4)]
    with engine.begin() as bind:
        bind.execute(
            messages.insert(),
            [
                {
                    "id": assistant_id,
                    "thread_id": thread_id,
                    "role": "ai",
                    "metadata_json": {"checkpoint_id": f"head-{index}"},
                }
                for index, assistant_id in enumerate(assistant_ids, start=1)
            ],
        )

        with pytest.warns(RuntimeWarning) as warning_records:
            assert migration._audit_same_database_checkpoint_heads(bind) is True

    [warning_record] = [
        record
        for record in warning_records
        if "checkpoint-head diagnostic completed" in str(record.message)
    ]
    message = str(warning_record.message)
    assert "audited_assistant_count=2" in message
    assert "missing_retained_head_count=2" in message
    assert "truncated=True" in message
    assert str(assistant_ids[0]) in message
    assert str(assistant_ids[1]) in message
    assert str(assistant_ids[2]) not in message
    assert len(checkpoint_selects) == 1


def test_same_database_upgrade_keeps_missing_checkpoint_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "compact-chat-missing-checkpoint.sqlite3",
    ) as (_, config, engine):
        Base.metadata.create_all(engine)
        command.stamp(config, "0082_compact_chat")
        command.downgrade(config, "0081_drop_sql_observability")
        project_id = uuid4()
        thread_id = uuid4()
        assistant_id = uuid4()
        turn_id = uuid4()
        projects = sa.table(
            "projects",
            sa.column("id", sa.Uuid()),
            sa.column("name", sa.String()),
        )
        threads = sa.table(
            "chat_threads",
            sa.column("id", sa.Uuid()),
            sa.column("project_id", sa.Uuid()),
            sa.column("title", sa.String()),
        )
        messages = sa.table(
            "chat_messages",
            sa.column("id", sa.Uuid()),
            sa.column("thread_id", sa.Uuid()),
            sa.column("role", sa.String()),
            sa.column("content", sa.Text()),
            sa.column("canonical_index", sa.Integer()),
            sa.column("metadata_json", sa.JSON()),
            sa.column("turn_id", sa.Uuid()),
        )
        checkpoints = sa.Table(
            "checkpoints",
            sa.MetaData(),
            sa.Column("thread_id", sa.Text(), nullable=False),
            sa.Column("checkpoint_ns", sa.Text(), nullable=False),
            sa.Column("checkpoint_id", sa.Text(), nullable=False),
        )
        checkpoints.create(engine)
        with engine.begin() as bind:
            bind.execute(projects.insert().values(id=project_id, name="Retained"))
            bind.execute(
                threads.insert().values(
                    id=thread_id,
                    project_id=project_id,
                    title="Retained",
                )
            )
            bind.execute(
                messages.insert().values(
                    id=assistant_id,
                    thread_id=thread_id,
                    role="ai",
                    content="Retained answer",
                    canonical_index=0,
                    metadata_json={"checkpoint_id": "missing-head"},
                    turn_id=turn_id,
                )
            )

        with pytest.warns(RuntimeWarning, match=str(assistant_id)):
            command.upgrade(config, "0082_compact_chat")

        with engine.begin() as bind:
            assert bind.scalar(sa.text("SELECT version_num FROM alembic_version")) == (
                "0082_compact_chat"
            )
            assert bind.scalar(
                sa.select(messages.c.metadata_json).where(messages.c.id == assistant_id)
            ) == {
                "ui_parts": [
                    {"type": "text", "text": "Retained answer", "state": "done"}
                ],
                "checkpoint_id": "missing-head",
            }
            assert bind.scalar(sa.select(sa.func.count()).select_from(checkpoints)) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("checkpoint_available", "expected_status"),
    [
        (True, RetainedCheckpointStatus.PRESENT),
        (False, RetainedCheckpointStatus.MISSING_CHECKPOINT),
    ],
)
async def test_external_checkpoint_preflight_classifies_present_and_missing_heads(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    *,
    checkpoint_available: bool,
    expected_status: RetainedCheckpointStatus,
) -> None:
    _, thread_id = await app_factory.create_thread()
    assistant_id = uuid4()
    turn_id = uuid4()
    async with session_factory() as session:
        stage_synthetic_chat_message(
            session,
            message_id=assistant_id,
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="",
            turn_id=turn_id,
            metadata_json={"checkpoint_id": "retained-checkpoint"},
        )
        await session.commit()

    class _Resolver:
        async def resolve_canonical_head(
            self,
            *,
            thread_id: object,
            assistant_message: object,
        ) -> object:
            del thread_id, assistant_message
            if not checkpoint_available:
                raise CanonicalCheckpointError("checkpoint is absent")
            return object()

    async with session_factory() as session:
        report = await audit_retained_checkpoint_heads(
            session=session,
            checkpoint_history=_Resolver(),  # type: ignore[arg-type]
        )

    assert len(report.entries) == 1
    assert report.entries[0].status is expected_status
    assert report.entries[0].checkpoint_id == "retained-checkpoint"
    assert bool(report.unsupported) is (not checkpoint_available)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "corruption",
    [
        None,
        "config_thread",
        "metadata_thread",
        "config_namespace",
        "metadata_namespace",
        "checkpoint_id",
        "turn",
        "producer",
        "non_ai",
    ],
)
async def test_checkpoint_preflight_enforces_canonical_head_semantics(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    corruption: str | None,
) -> None:
    _, thread_id = await app_factory.create_thread()
    assistant_id = uuid4()
    turn_id = uuid4()
    checkpoint_id = "canonical-head"
    async with session_factory() as session:
        stage_synthetic_chat_message(
            session,
            message_id=assistant_id,
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content="",
            turn_id=turn_id,
            metadata_json={"checkpoint_id": checkpoint_id},
        )
        await session.commit()

    checkpoint = CheckpointTuple(
        config={
            "configurable": {
                "thread_id": (
                    "wrong-thread"
                    if corruption == "config_thread"
                    else f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}"
                ),
                "checkpoint_ns": ("wrong" if corruption == "config_namespace" else ""),
                "checkpoint_id": (
                    "wrong-checkpoint"
                    if corruption == "checkpoint_id"
                    else checkpoint_id
                ),
            }
        },
        checkpoint={
            "channel_values": {
                "messages": [
                    (
                        HumanMessage(content="not complete")
                        if corruption == "non_ai"
                        else AIMessage(content="complete", id=str(assistant_id))
                    )
                ]
            }
        },  # type: ignore[arg-type]
        metadata={
            CHAT_THREAD_ID_METADATA_KEY: (
                str(uuid4()) if corruption == "metadata_thread" else str(thread_id)
            ),
            CHAT_TURN_ID_METADATA_KEY: str(
                uuid4() if corruption == "turn" else turn_id
            ),
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(
                uuid4() if corruption == "producer" else assistant_id
            ),
            PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: (
                "wrong"
                if corruption == "metadata_namespace"
                else PDF_CHAT_CHECKPOINT_NS
            ),
        },
    )

    class _Checkpointer:
        async def aget_tuple(self, config: object) -> CheckpointTuple:
            del config
            return checkpoint

    async with session_factory() as session:
        report = await audit_retained_checkpoint_heads(
            session=session,
            checkpoint_history=PdfChatCheckpointHistory(
                checkpointer=_Checkpointer()  # type: ignore[arg-type]
            ),
        )

    if corruption is None:
        assert report.entries[0].status is RetainedCheckpointStatus.PRESENT
        require_retained_checkpoint_heads(report)
    else:
        assert report.entries[0].status is RetainedCheckpointStatus.MISSING_CHECKPOINT
        with pytest.raises(RetainedCheckpointPreflightError):
            require_retained_checkpoint_heads(report)


@pytest.mark.asyncio
async def test_regeneration_input_is_loaded_from_checkpoint_messages() -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    human_id = uuid4()
    assistant_id = uuid4()
    checkpoint_id = "checkpoint-1"
    checkpoint = CheckpointTuple(
        config={
            "configurable": {
                "thread_id": f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}",
                "checkpoint_ns": "",
                "checkpoint_id": checkpoint_id,
            }
        },
        checkpoint={
            "channel_values": {
                "messages": [
                    SystemMessage(content="generated page context"),
                    HumanMessage(content="original", id=str(human_id)),
                    AIMessage(content="answer", id=str(assistant_id)),
                ]
            }
        },  # type: ignore[arg-type]
        metadata={
            CHAT_THREAD_ID_METADATA_KEY: str(thread_id),
            CHAT_TURN_ID_METADATA_KEY: str(turn_id),
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(assistant_id),
            PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
        },
    )

    class _Checkpointer:
        async def aget_tuple(self, config: object) -> CheckpointTuple:
            del config
            return checkpoint

    assistant = ChatMessage(
        id=assistant_id,
        thread_id=thread_id,
        role=ChatMessageRole.ai,
        content="",
        canonical_index=1,
        metadata_json={"checkpoint_id": checkpoint_id},
        turn_id=turn_id,
    )

    history = PdfChatCheckpointHistory(
        checkpointer=_Checkpointer()  # type: ignore[arg-type]
    )
    with pytest.raises(CanonicalCheckpointError, match="truncated"):
        await history.replay_turn_input(
            thread_id=thread_id,
            canonical_final_assistant=assistant,
            human_message_id=human_id,
            replacement_human_content="edited",
        )

    replay = await history.replay_turn_input(
        thread_id=thread_id,
        canonical_final_assistant=assistant,
        human_message_id=human_id,
        replacement_human_content="edited",
        allow_clean_root=True,
    )

    assert replay.base is None
    assert isinstance(replay.messages[-1], HumanMessage)
    assert replay.messages[-1].content == "edited"
    assert all(not isinstance(message, AIMessage) for message in replay.messages)


@pytest.mark.asyncio
async def test_unanswered_noninitial_retry_rejects_truncated_ancestry() -> None:
    thread_id = uuid4()
    turn_id = uuid4()
    human_id = uuid4()
    assistant_run_id = uuid4()
    checkpoint_id = "checkpoint-unanswered"
    checkpoint = CheckpointTuple(
        config={
            "configurable": {
                "thread_id": f"{PDF_CHAT_CHECKPOINT_NS}:{thread_id}",
                "checkpoint_ns": "",
                "checkpoint_id": checkpoint_id,
            }
        },
        checkpoint={
            "channel_values": {
                "messages": [HumanMessage(content="retry", id=str(human_id))]
            }
        },  # type: ignore[arg-type]
        metadata={
            CHAT_THREAD_ID_METADATA_KEY: str(thread_id),
            CHAT_TURN_ID_METADATA_KEY: str(turn_id),
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY: str(assistant_run_id),
            PDF_CHAT_CHECKPOINT_NS_METADATA_KEY: PDF_CHAT_CHECKPOINT_NS,
        },
    )

    class _Checkpointer:
        async def alist(self, config: object, *, filter: object):
            del config, filter
            yield checkpoint

        async def aget_tuple(self, config: object) -> CheckpointTuple:
            del config
            return checkpoint

    human = ChatMessage(
        id=human_id,
        thread_id=thread_id,
        role=ChatMessageRole.human,
        content="retry",
        canonical_index=2,
        metadata_json=None,
        turn_id=turn_id,
    )
    with pytest.raises(CanonicalCheckpointError, match="truncated"):
        await PdfChatCheckpointHistory(
            checkpointer=_Checkpointer()  # type: ignore[arg-type]
        ).replay_unanswered_turn_input(
            thread_id=thread_id,
            human_message=human,
        )
