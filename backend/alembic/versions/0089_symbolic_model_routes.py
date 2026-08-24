"""cut checkpoints over to symbolic provider/model references

Revision ID: 0089_symbolic_model_routes
Revises: 0088_compact_rag
"""

from __future__ import annotations

from collections.abc import Mapping
from uuid import UUID

from alembic import op
from langchain_core.messages import BaseMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
import sqlalchemy as sa

revision = "0089_symbolic_model_routes"
down_revision = "0088_compact_rag"
branch_labels = None
depends_on = None

_MODEL_EXECUTION_REF_KEY = "math_reader_model_execution_ref"
_REASONING_EFFORTS = frozenset(
    {"default", "none", "minimal", "low", "medium", "high", "xhigh", "max"}
)
_PROVIDER_BY_ADAPTER = {
    "openai_compatible": "openai-compatible",
    "openai": "openai",
    "openrouter": "openrouter",
    "anthropic": "anthropic",
    "zai": "zai",
}


def upgrade() -> None:
    _rewrite_checkpoint_execution_refs(op.get_bind())


def downgrade() -> None:
    raise RuntimeError(
        "0089_symbolic_model_routes irreversibly removes synthetic checkpoint "
        "model UUIDs. Restore a pre-upgrade backup to roll back."
    )


def _rewrite_checkpoint_execution_refs(connection: sa.engine.Connection) -> None:
    tables = set(sa.inspect(connection).get_table_names())
    expected = {"checkpoint_blobs", "checkpoint_writes"}
    present = expected & tables
    if not present:
        return
    if present != expected:
        raise RuntimeError("LangGraph checkpoint storage has an unsupported schema.")
    serializer = JsonPlusSerializer()
    blobs = sa.table(
        "checkpoint_blobs",
        sa.column("thread_id", sa.Text()),
        sa.column("checkpoint_ns", sa.Text()),
        sa.column("channel", sa.Text()),
        sa.column("version", sa.Text()),
        sa.column("type", sa.Text()),
        sa.column("blob", sa.LargeBinary()),
    )
    writes = sa.table(
        "checkpoint_writes",
        sa.column("thread_id", sa.Text()),
        sa.column("checkpoint_ns", sa.Text()),
        sa.column("checkpoint_id", sa.Text()),
        sa.column("task_id", sa.Text()),
        sa.column("idx", sa.Integer()),
        sa.column("type", sa.Text()),
        sa.column("blob", sa.LargeBinary()),
    )
    _rewrite_rows(
        connection,
        serializer,
        blobs,
        ("thread_id", "checkpoint_ns", "channel", "version"),
    )
    _rewrite_rows(
        connection,
        serializer,
        writes,
        ("thread_id", "checkpoint_ns", "checkpoint_id", "task_id", "idx"),
    )


def _rewrite_rows(
    connection: sa.engine.Connection,
    serializer: JsonPlusSerializer,
    table: sa.TableClause,
    identity_columns: tuple[str, ...],
) -> None:
    for row in connection.execute(sa.select(table)).mappings():
        if row["blob"] is None:
            continue
        identity = "/".join(str(row[name]) for name in identity_columns)
        try:
            decoded = serializer.loads_typed((str(row["type"]), bytes(row["blob"])))
        except Exception as exc:
            raise RuntimeError(
                f"checkpoint value {identity} cannot be audited"
            ) from exc
        rewritten, changed = _rewrite_value(decoded, identity)
        if not changed:
            continue
        encoded_type, encoded_blob = serializer.dumps_typed(rewritten)
        predicate = sa.and_(*(table.c[name] == row[name] for name in identity_columns))
        connection.execute(
            table.update().where(predicate).values(type=encoded_type, blob=encoded_blob)
        )


def _rewrite_value(value: object, identity: str) -> tuple[object, bool]:
    if isinstance(value, BaseMessage):
        metadata = dict(value.response_metadata)
        if _MODEL_EXECUTION_REF_KEY not in metadata:
            return value, False
        metadata[_MODEL_EXECUTION_REF_KEY] = _symbolic_ref(
            metadata[_MODEL_EXECUTION_REF_KEY], identity
        )
        return value.model_copy(update={"response_metadata": metadata}), True
    if isinstance(value, list):
        items = [_rewrite_value(item, identity) for item in value]
        changed = any(item_changed for _item, item_changed in items)
        return ([item for item, _changed in items] if changed else value), changed
    if isinstance(value, tuple):
        rewritten, changed = _rewrite_value(list(value), identity)
        return (tuple(rewritten) if changed else value), changed
    if isinstance(value, Mapping):
        snapshot_version = value.get("version")
        snapshot_keys = {
            "version",
            "frozen_model_context",
            "selections",
            "project_documents_added",
            "project_documents_changed",
            "mentioned_statements",
            "emitted_reading_position",
            "last_announced_reading_position",
        }
        if (
            type(snapshot_version) is int
            and snapshot_version == 3
            and set(value) == snapshot_keys | {"requested_model_route"}
        ):
            requested = value["requested_model_route"]
            if requested is not None:
                _symbolic_ref(requested, identity)
            return {
                key: (4 if key == "version" else item)
                for key, item in value.items()
                if key != "requested_model_route"
            }, True
        if (
            type(snapshot_version) is int
            and snapshot_version == 2
            and set(value) == snapshot_keys
        ):
            return {
                key: (4 if key == "version" else item) for key, item in value.items()
            }, True
        items = {key: _rewrite_value(item, identity) for key, item in value.items()}
        changed = any(item_changed for _item, item_changed in items.values())
        return (
            {key: item for key, (item, _changed) in items.items()} if changed else value
        ), changed
    return value, False


def _symbolic_ref(value: object, identity: str) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise RuntimeError(f"checkpoint value {identity} has invalid model identity")
    version = value.get("schema_version")
    if version == 3 and set(value) == {
        "schema_version",
        "provider_slug",
        "remote_model_id",
        "compatibility",
    }:
        compatibility = value["compatibility"]
        adapter = (
            compatibility.get("adapter_family")
            if isinstance(compatibility, Mapping)
            else None
        )
        return {
            "schema_version": 3,
            "provider_slug": _identity(value["provider_slug"], 64, identity),
            "remote_model_id": _identity(value["remote_model_id"], 512, identity),
            "compatibility": _compatibility(
                compatibility,
                _identity(adapter, 64, identity),
                identity,
            ),
        }
    expected = {
        "schema_version",
        "provider_id",
        "model_id",
        "remote_model_id",
        "adapter_family",
        "compatibility_version",
        "reasoning_mode",
        "compatibility",
    }
    if type(version) is not int or version not in {1, 2} or set(value) != expected:
        raise RuntimeError(
            f"checkpoint value {identity} has unsupported model identity"
        )
    try:
        UUID(str(value["provider_id"]))
        UUID(str(value["model_id"]))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"checkpoint value {identity} has invalid model identity"
        ) from exc
    adapter = _identity(value["adapter_family"], 64, identity)
    provider_slug = _PROVIDER_BY_ADAPTER.get(adapter, adapter)
    remote_model_id = _identity(value["remote_model_id"], 512, identity)
    if version == 1:
        compatibility_version = value["compatibility_version"]
        reasoning_mode = value["reasoning_mode"]
        if (
            value["compatibility"] is not None
            or (
                compatibility_version is not None
                and (
                    isinstance(compatibility_version, bool)
                    or not isinstance(compatibility_version, int)
                    or not 1 <= compatibility_version <= 65535
                )
            )
            or (
                reasoning_mode is not None
                and (
                    not isinstance(reasoning_mode, str)
                    or not reasoning_mode
                    or len(reasoning_mode) > 64
                    or "\x00" in reasoning_mode
                )
            )
        ):
            raise RuntimeError(f"checkpoint value {identity} has invalid compatibility")
        compatibility = {
            "adapter_family": f"legacy_{adapter}"[:64],
            "adapter_version": compatibility_version or 1,
            "reasoning_effort": None,
            "thinking_mode": None,
            "preserve_thinking": False,
        }
    else:
        if (
            value["compatibility_version"] is not None
            or value["reasoning_mode"] is not None
        ):
            raise RuntimeError(f"checkpoint value {identity} has invalid compatibility")
        compatibility = _compatibility(value["compatibility"], adapter, identity)
    return {
        "schema_version": 3,
        "provider_slug": provider_slug,
        "remote_model_id": remote_model_id,
        "compatibility": compatibility,
    }


def _compatibility(value: object, adapter: str, identity: str) -> dict[str, object]:
    expected = {
        "adapter_family",
        "adapter_version",
        "reasoning_effort",
        "thinking_mode",
        "preserve_thinking",
    }
    if (
        not isinstance(value, Mapping)
        or set(value) != expected
        or value["adapter_family"] != adapter
    ):
        raise RuntimeError(f"checkpoint value {identity} has invalid compatibility")
    version = value["adapter_version"]
    reasoning = value["reasoning_effort"]
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or not 1 <= version <= 65535
        or reasoning not in _REASONING_EFFORTS | {None}
        or value["thinking_mode"] not in {None, "enabled", "disabled"}
        or not isinstance(value["preserve_thinking"], bool)
    ):
        raise RuntimeError(f"checkpoint value {identity} has invalid compatibility")
    return dict(value)


def _identity(value: object, limit: int, identity: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value) > limit
        or "\x00" in value
    ):
        raise RuntimeError(f"checkpoint value {identity} has invalid model identity")
    return value
