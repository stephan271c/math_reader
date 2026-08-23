from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from app.chat.context.assistant_metadata import AssistantMessageMetadataV4
from tests.app.db.migration_test_support import load_migration_module
from tests.postgres_support import isolated_postgres_migration_url


def _entry(
    source: str,
    *,
    canonical_text: str | None = None,
) -> dict[str, object]:
    entry: dict[str, object] = {
        "source": source,
        "article_id": f"{source}:synthetic",
        "upstream_source_key": "synthetic/source",
        "title": "Synthetic source",
        "canonical_url": "https://example.test/synthetic",
        "section_label_or_tag": None,
        "exact_model_visible_text": "Rendered historical text.",
        "result_kind": "search",
    }
    if canonical_text is not None:
        entry["canonical_text"] = canonical_text
    return entry


def _external_part(entries: list[dict[str, object]]) -> dict[str, object]:
    return {
        "type": "data-external-source-tool-result",
        "id": "external-1",
        "data": {
            "result_kind": "search",
            "entries": entries,
            "source_statuses": [],
        },
    }


def _migration():
    return load_migration_module("0079_migrate_external_source_chat_artifacts.py")


def test_unaffected_and_current_artifacts_lift_without_semantic_changes() -> None:
    migration = _migration()
    current_entry = _entry("nlab", canonical_text="Canonical source text.")
    raw = {
        "message_schema_version": 3,
        "ui_parts": [
            {"type": "text", "text": "Transcript text.", "state": "done"},
            _external_part([current_entry]),
        ],
    }

    migrated = migration._migrate_assistant_metadata_v4(raw)

    assert migrated == {**raw, "message_schema_version": 4}
    hydrated = AssistantMessageMetadataV4.model_validate(migrated)
    assert hydrated.message_schema_version == 4


def test_legacy_local_artifact_is_removed_without_relabeling_rendered_text() -> None:
    migration = _migration()
    raw = {
        "message_schema_version": 3,
        "ui_parts": [
            {"type": "text", "text": "Transcript survives.", "state": "done"},
            _external_part([_entry("wikipedia")]),
            {"type": "step-start"},
        ],
    }

    migrated = migration._migrate_assistant_metadata_v4(raw)

    assert migrated == {
        "message_schema_version": 4,
        "ui_parts": [
            {"type": "text", "text": "Transcript survives.", "state": "done"},
            {"type": "step-start"},
        ],
    }
    assert "Rendered historical text." not in repr(migrated)


def test_legacy_arxiv_artifact_lifts_exact_rendered_text_to_canonical() -> None:
    migration = _migration()
    raw = {
        "message_schema_version": 3,
        "ui_parts": [_external_part([_entry("arxiv")])],
    }

    migrated = migration._migrate_assistant_metadata_v4(raw)

    entry = migrated["ui_parts"][0]["data"]["entries"][0]
    assert entry["canonical_text"] == "Rendered historical text."
    AssistantMessageMetadataV4.model_validate(migrated)


def test_removing_only_ui_part_uses_valid_omitted_representation() -> None:
    migrated = _migration()._migrate_assistant_metadata_v4(
        {
            "message_schema_version": 3,
            "ui_parts": [_external_part([_entry("stacks")])],
        }
    )

    assert migrated == {"message_schema_version": 4}
    assert AssistantMessageMetadataV4.model_validate(migrated).ui_parts == ()


def test_migrated_history_retains_display_and_checkpoint_reference() -> None:
    turn_id = uuid4()
    assistant_id = uuid4()
    migrated = _migration()._migrate_assistant_metadata_v4(
        {
            "message_schema_version": 3,
            "ui_parts": [
                {"type": "text", "text": "Synthetic answer.", "state": "done"},
                _external_part([_entry("nlab")]),
            ],
            "canonical_checkpoint": {
                "checkpoint_id": "synthetic-checkpoint",
                "turn_id": str(turn_id),
                "producer_assistant_run_id": str(assistant_id),
            },
        }
    )

    historical = AssistantMessageMetadataV4.model_validate(migrated)
    assert historical.model_dump(mode="json", exclude_unset=True)["ui_parts"] == [
        {"type": "text", "text": "Synthetic answer.", "state": "done"}
    ]
    ref = historical.canonical_checkpoint
    assert ref is not None
    assert ref.checkpoint_id == "synthetic-checkpoint"
    assert ref.turn_id == turn_id
    assert ref.producer_assistant_run_id == assistant_id


@pytest.mark.parametrize(
    "metadata",
    [
        {"message_schema_version": 2},
        {
            "message_schema_version": 3,
            "ui_parts": [
                _external_part([{**_entry("nlab"), "unknown_historical_field": True}])
            ],
        },
        {
            "message_schema_version": 3,
            "ui_parts": [_external_part([_entry("unknown")])],
        },
    ],
)
def test_unknown_historical_shapes_abort(metadata: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _migration()._migrate_assistant_metadata_v4(metadata)


def test_upgrade_audits_every_row_before_first_write() -> None:
    migration = _migration()
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    messages = sa.Table(
        "chat_messages",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("metadata_json", sa.JSON()),
    )
    metadata.create_all(engine)
    good_id = uuid4()
    bad_id = uuid4()
    with engine.begin() as connection:
        connection.execute(
            messages.insert(),
            [
                {
                    "id": good_id,
                    "role": "ai",
                    "metadata_json": {"message_schema_version": 3},
                },
                {
                    "id": bad_id,
                    "role": "ai",
                    "metadata_json": {"message_schema_version": 2},
                },
            ],
        )
        migration.op = SimpleNamespace(get_bind=lambda: connection)
        with pytest.raises(RuntimeError, match=str(bad_id)):
            migration.upgrade()
        stored = dict(
            connection.execute(sa.select(messages.c.id, messages.c.metadata_json)).all()
        )
    engine.dispose()

    assert stored[good_id] == {"message_schema_version": 3}
    assert stored[bad_id] == {"message_schema_version": 2}


def test_sqlite_upgrade_lifts_persisted_assistant_row() -> None:
    migration = _migration()
    engine = sa.create_engine("sqlite://")
    metadata = sa.MetaData()
    messages = sa.Table(
        "chat_messages",
        metadata,
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("metadata_json", sa.JSON()),
    )
    metadata.create_all(engine)
    message_id = uuid4()
    with engine.begin() as connection:
        connection.execute(
            messages.insert().values(
                id=message_id,
                role="ai",
                metadata_json={
                    "message_schema_version": 3,
                    "ui_parts": [_external_part([_entry("nlab")])],
                },
            )
        )
        migration.op = SimpleNamespace(get_bind=lambda: connection)
        migration.upgrade()
        stored = connection.execute(
            sa.select(messages.c.metadata_json).where(messages.c.id == message_id)
        ).scalar_one()
    engine.dispose()

    assert stored == {"message_schema_version": 4}
    AssistantMessageMetadataV4.model_validate(stored)


@pytest.mark.postgres
def test_postgres_upgrade_lifts_jsonb_artifacts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration = _migration()
    with isolated_postgres_migration_url() as migration_url:
        engine = sa.create_engine(migration_url)
        metadata = sa.MetaData()
        messages = sa.Table(
            "chat_messages",
            metadata,
            sa.Column("id", sa.Uuid(), primary_key=True),
            sa.Column("role", sa.String(16), nullable=False),
            sa.Column("metadata_json", postgresql.JSONB(), nullable=False),
        )
        metadata.create_all(engine)
        message_id = uuid4()
        try:
            with engine.begin() as connection, monkeypatch.context() as patch:
                connection.execute(
                    messages.insert().values(
                        id=message_id,
                        role="ai",
                        metadata_json={
                            "message_schema_version": 3,
                            "ui_parts": [_external_part([_entry("arxiv")])],
                        },
                    )
                )
                patch.setattr(
                    migration,
                    "op",
                    SimpleNamespace(get_bind=lambda: connection),
                )
                migration.upgrade()
                stored = connection.scalar(
                    sa.select(messages.c.metadata_json).where(
                        messages.c.id == message_id
                    )
                )
        finally:
            engine.dispose()

    assert stored is not None
    entry = stored["ui_parts"][0]["data"]["entries"][0]
    assert entry["canonical_text"] == "Rendered historical text."
    AssistantMessageMetadataV4.model_validate(stored)
