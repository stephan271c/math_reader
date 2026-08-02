from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
import sqlalchemy as sa
from sqlalchemy import inspect, select

from tests.app.db.migration_test_support import migration_database


LEGACY_REVISION = "0058_rag_keyword_bm25"
REVISION = "0059_simplify_diagnostics"


def test_upgrade_consolidates_diagnostics_and_preserves_normalized_usage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "simplify-diagnostic-schema.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)
        diagnostics = _table(engine, "observability_events")
        usage = _table(engine, "llm_usage_events")
        diagnostic_id = uuid4()
        document_id = uuid4()
        usage_id = uuid4()
        with engine.begin() as connection:
            connection.execute(
                diagnostics.insert().values(
                    id=diagnostic_id.hex,
                    level="warning",
                    event_type="pipeline.failed",
                    message="failed",
                    request_id="req-1",
                    document_id=document_id.hex,
                    pipeline_phase="ocr",
                    payload_json={"stage": "parse", "attempt": 2},
                )
            )
            connection.execute(
                usage.insert().values(
                    id=usage_id.hex,
                    operation="statement_extraction",
                    request_id="req-cost-1",
                    document_id=document_id.hex,
                    pipeline_phase="statement_extraction",
                    llm_call_id="call-1",
                    provider="openrouter",
                    model="provider/model",
                    success=False,
                    input_tokens=11,
                    cached_input_tokens=3,
                    output_tokens=7,
                    reasoning_tokens=2,
                    total_tokens=18,
                    duration_ms=321,
                    cost=Decimal("0.12345678"),
                    cost_source="litellm_response",
                    error_type="ProviderError",
                    error_message="bounded provider failure",
                    raw_usage_json={"secret": "discard"},
                    raw_response_metadata_json={"metadata": "discard"},
                    observability_metadata_json={"trace": "discard"},
                )
            )

        command.upgrade(config, REVISION)

        diagnostic_columns = _columns(engine, "observability_events")
        assert diagnostic_columns == {
            "id",
            "created_at",
            "level",
            "event_type",
            "message",
            "status",
            "duration_ms",
            "error_type",
            "error_message",
            "correlation_json",
            "payload_json",
        }
        assert _indexes(engine, "observability_events") == {
            "ix_observability_events_created_at",
            "ix_observability_events_event_type_created_at",
        }
        diagnostics = _table(engine, "observability_events")
        with engine.connect() as connection:
            row = (
                connection.execute(
                    select(diagnostics).where(diagnostics.c.id == diagnostic_id.hex)
                )
                .mappings()
                .one()
            )
        assert row["correlation_json"] == {
            "document_id": str(document_id),
            "pipeline_phase": "ocr",
            "request_id": "req-1",
        }
        assert row["payload_json"] == {"stage": "parse", "attempt": 2}

        usage_columns = _columns(engine, "llm_usage_events")
        assert {
            "raw_usage_json",
            "raw_response_metadata_json",
            "observability_metadata_json",
        }.isdisjoint(usage_columns)
        assert _indexes(engine, "llm_usage_events") == {
            "ix_llm_usage_events_created_at",
            "ix_llm_usage_events_provider_model_created_at",
        }
        usage = _table(engine, "llm_usage_events")
        with engine.connect() as connection:
            row = (
                connection.execute(select(usage).where(usage.c.id == usage_id.hex))
                .mappings()
                .one()
            )
        assert row["provider"] == "openrouter"
        assert row["model"] == "provider/model"
        assert row["request_id"] == "req-cost-1"
        assert str(row["document_id"]) in {document_id.hex, str(document_id)}
        assert row["pipeline_phase"] == "statement_extraction"
        assert row["llm_call_id"] == "call-1"
        assert row["success"] is False
        assert row["input_tokens"] == 11
        assert row["cached_input_tokens"] == 3
        assert row["output_tokens"] == 7
        assert row["reasoning_tokens"] == 2
        assert row["total_tokens"] == 18
        assert row["duration_ms"] == 321
        assert row["cost"] == Decimal("0.12345678")
        assert row["cost_source"] == "litellm_response"
        assert row["error_type"] == "ProviderError"
        assert row["error_message"] == "bounded provider failure"

        command.downgrade(config, LEGACY_REVISION)
        diagnostics = _table(engine, "observability_events")
        usage = _table(engine, "llm_usage_events")
        with engine.connect() as connection:
            legacy_diagnostic = (
                connection.execute(
                    select(diagnostics).where(diagnostics.c.id == diagnostic_id.hex)
                )
                .mappings()
                .one()
            )
            legacy_usage = (
                connection.execute(select(usage).where(usage.c.id == usage_id.hex))
                .mappings()
                .one()
            )
        assert legacy_diagnostic["request_id"] == "req-1"
        assert str(legacy_diagnostic["document_id"]) in {
            document_id.hex,
            str(document_id),
        }
        assert legacy_diagnostic["pipeline_phase"] == "ocr"
        assert legacy_usage["raw_usage_json"] is None
        assert legacy_usage["raw_response_metadata_json"] is None
        assert legacy_usage["observability_metadata_json"] is None

        command.upgrade(config, REVISION)
        diagnostics = _table(engine, "observability_events")
        with engine.connect() as connection:
            reupgraded_correlation = connection.scalar(
                select(diagnostics.c.correlation_json).where(
                    diagnostics.c.id == diagnostic_id.hex
                )
            )
        assert reupgraded_correlation == {
            "document_id": str(document_id),
            "pipeline_phase": "ocr",
            "request_id": "req-1",
        }


def test_clean_upgrade_and_downgrade_have_consistent_shapes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "simplify-diagnostic-roundtrip.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, REVISION)
        assert "correlation_json" in _columns(engine, "observability_events")
        command.downgrade(config, LEGACY_REVISION)
        assert "correlation_json" not in _columns(engine, "observability_events")
        assert {
            "raw_usage_json",
            "raw_response_metadata_json",
            "observability_metadata_json",
        }.issubset(_columns(engine, "llm_usage_events"))


def _table(engine: sa.Engine, name: str) -> sa.Table:
    return sa.Table(name, sa.MetaData(), autoload_with=engine)


def _columns(engine: sa.Engine, table_name: str) -> set[str]:
    return {str(column["name"]) for column in inspect(engine).get_columns(table_name)}


def _indexes(engine: sa.Engine, table_name: str) -> set[str]:
    return {str(index["name"]) for index in inspect(engine).get_indexes(table_name)}
