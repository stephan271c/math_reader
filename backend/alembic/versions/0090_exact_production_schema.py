"""enforce the exact production storage contract

Revision ID: 0090_exact_production_schema
Revises: 0089_immutable_model_routes
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0090_exact_production_schema"
down_revision = "0089_immutable_model_routes"
branch_labels = None
depends_on = None

_VECTOR_TABLES = ("document_chunks", "external_source_search_chunks")
_REASONING_EFFORTS = {
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
    "default",
}
_REBUILT_CONSTRAINT_NAMES = {
    (
        "arxiv_document_sources",
        "arxiv_document_sources_v2_document_id_fkey",
    ): "arxiv_document_sources_document_id_fkey",
    (
        "arxiv_document_sources",
        "arxiv_document_sources_v2_pkey",
    ): "arxiv_document_sources_pkey",
    (
        "document_statement_extraction_parts",
        "document_statement_extraction_parts_v2_document_id_fkey",
    ): "document_statement_extraction_parts_document_id_fkey",
    (
        "document_statement_extraction_parts",
        "document_statement_extraction_parts_v2_pkey",
    ): "document_statement_extraction_parts_pkey",
    (
        "llm_provider_connections",
        "llm_provider_connections_v2_pkey",
    ): "llm_provider_connections_pkey",
    (
        "llm_provider_connections",
        "llm_provider_connections_v2_provider_id_fkey",
    ): "llm_provider_connections_provider_id_fkey",
    (
        "llm_provider_models",
        "llm_provider_models_v2_pkey",
    ): "llm_provider_models_pkey",
    (
        "llm_provider_models",
        "llm_provider_models_v2_provider_id_fkey",
    ): "llm_provider_models_provider_id_fkey",
    (
        "llm_provider_models",
        "llm_provider_models_v2_route_fingerprint_key",
    ): "llm_provider_models_route_fingerprint_key",
    (
        "llm_task_selections",
        "llm_task_selections_v2_model_id_fkey",
    ): "llm_task_selections_model_id_fkey",
    (
        "llm_task_selections",
        "llm_task_selections_v2_pkey",
    ): "llm_task_selections_pkey",
}
# Complete positive-decision snapshot captured from LiteLLM 1.83.0 at cutover.
# Every admitted catalog identity that produced a control is listed exactly;
# absent identities intentionally produce no inferred control. The two Z.ai
# identities absent from that dependency catalog preserve product overrides.
_PINNED_1_83_MODEL_CONTROL_GROUPS = (
    (
        ("effort", ("low", "high", "max"), "max"),
        (("zai", "glm-5.3"),),
    ),
    (
        ("effort", ("low", "medium", "high"), "medium"),
        (
            ("openai", "o1"),
            ("openai", "o1-2024-12-17"),
            ("openai", "o1-pro"),
            ("openai", "o1-pro-2025-03-19"),
            ("openai", "o3"),
            ("openai", "o3-2025-04-16"),
            ("openai", "o3-mini"),
            ("openai", "o3-mini-2025-01-31"),
            ("openai", "o3-pro"),
            ("openai", "o3-pro-2025-06-10"),
            ("openai", "o4-mini"),
            ("openai", "o4-mini-2025-04-16"),
            ("openrouter", "anthropic/claude-3.7-sonnet"),
            ("openrouter", "anthropic/claude-haiku-4.5"),
            ("openrouter", "anthropic/claude-opus-4"),
            ("openrouter", "anthropic/claude-opus-4.1"),
            ("openrouter", "anthropic/claude-opus-4.5"),
            ("openrouter", "anthropic/claude-sonnet-4"),
            ("openrouter", "anthropic/claude-sonnet-4.5"),
            ("openrouter", "deepseek/deepseek-chat-v3.1"),
            ("openrouter", "deepseek/deepseek-r1"),
            ("openrouter", "deepseek/deepseek-r1-0528"),
            ("openrouter", "deepseek/deepseek-v3.2"),
            ("openrouter", "deepseek/deepseek-v4-pro"),
            ("openrouter", "deepseek/deepseek-v4-pro-0813"),
            ("openrouter", "google/gemini-3-flash-preview"),
            ("openrouter", "google/gemini-3-pro-preview"),
            ("openrouter", "google/gemini-3.1-flash-lite"),
            ("openrouter", "google/gemini-3.1-flash-lite-preview"),
            ("openrouter", "google/gemini-3.1-pro-preview"),
            ("openrouter", "minimax/minimax-m2"),
            ("openrouter", "minimax/minimax-m2.1"),
            ("openrouter", "minimax/minimax-m2.5"),
            ("openrouter", "nvidia/nemotron-3.5-lightning"),
            ("openrouter", "openai/gpt-5"),
            ("openrouter", "openai/gpt-5-chat"),
            ("openrouter", "openai/gpt-5-codex"),
            ("openrouter", "openai/gpt-5-mini"),
            ("openrouter", "openai/gpt-5-nano"),
            ("openrouter", "openai/gpt-5.1-codex-max"),
            ("openrouter", "openai/gpt-5.2"),
            ("openrouter", "openai/gpt-5.2-codex"),
            ("openrouter", "openai/gpt-5.2-pro"),
            ("openrouter", "openai/gpt-oss-120b"),
            ("openrouter", "openai/gpt-oss-20b"),
            ("openrouter", "openai/o3-mini"),
            ("openrouter", "openai/o3-mini-high"),
            ("openrouter", "qwen/qwen3-235b-a22b-thinking-2507"),
            ("openrouter", "qwen/qwen3-coder-plus"),
            ("openrouter", "qwen/qwen3.5-122b-a10b"),
            ("openrouter", "qwen/qwen3.5-27b"),
            ("openrouter", "qwen/qwen3.5-35b-a3b"),
            ("openrouter", "qwen/qwen3.5-397b-a17b"),
            ("openrouter", "qwen/qwen3.5-flash-02-23"),
            ("openrouter", "qwen/qwen3.5-plus-02-15"),
            ("openrouter", "qwen/qwen3.6-plus"),
            ("openrouter", "x-ai/grok-4"),
            ("openrouter", "xiaomi/mimo-v2-flash"),
            ("openrouter", "xiaomi/mimo-v2.5"),
            ("openrouter", "xiaomi/mimo-v2.5-pro"),
            ("openrouter", "z-ai/glm-4.6"),
            ("openrouter", "z-ai/glm-4.6:exacto"),
            ("openrouter", "z-ai/glm-4.7"),
            ("openrouter", "z-ai/glm-4.7-flash"),
            ("openrouter", "z-ai/glm-5"),
            ("openrouter", "z-ai/glm-5.1"),
        ),
    ),
    (
        ("effort", ("low", "medium", "high", "max"), "medium"),
        (
            ("openrouter", "anthropic/claude-opus-4.6"),
            ("openrouter", "anthropic/claude-sonnet-4.6"),
        ),
    ),
    (
        ("effort", ("low", "medium", "high", "xhigh", "max"), "medium"),
        (
            ("openrouter", "anthropic/claude-opus-4.7"),
            ("openrouter", "anthropic/claude-opus-5"),
        ),
    ),
    (
        ("effort", ("medium", "high", "xhigh"), "medium"),
        (
            ("openai", "gpt-5.5-pro"),
            ("openai", "gpt-5.5-pro-2026-04-23"),
        ),
    ),
    (
        ("effort", ("minimal", "low", "medium", "high"), "medium"),
        (
            ("openai", "gpt-5"),
            ("openai", "gpt-5-2025-08-07"),
            ("openai", "gpt-5-codex"),
            ("openai", "gpt-5-mini"),
            ("openai", "gpt-5-mini-2025-08-07"),
            ("openai", "gpt-5-nano"),
            ("openai", "gpt-5-nano-2025-08-07"),
            ("openai", "gpt-5-pro"),
            ("openai", "gpt-5-pro-2025-10-06"),
            ("openai", "gpt-5.1-codex"),
            ("openai", "gpt-5.1-codex-mini"),
            ("openai", "gpt-5.2-chat-latest"),
            ("openai", "gpt-5.3-chat-latest"),
            ("openai", "gpt-5.3-codex"),
            ("openai", "gpt-5.6-cyber"),
        ),
    ),
    (
        ("effort", ("minimal", "low", "medium", "high", "xhigh"), "medium"),
        (
            ("openai", "gpt-5.1-codex-max"),
            ("openai", "gpt-5.2-codex"),
            ("openai", "gpt-5.2-pro"),
            ("openai", "gpt-5.2-pro-2025-12-11"),
            ("openai", "gpt-5.4-pro"),
            ("openai", "gpt-5.4-pro-2026-03-05"),
        ),
    ),
    (
        ("effort", ("none", "low", "medium", "high", "xhigh"), "medium"),
        (
            ("openai", "gpt-5.4-mini"),
            ("openai", "gpt-5.4-mini-2026-03-17"),
            ("openai", "gpt-5.4-nano"),
            ("openai", "gpt-5.4-nano-2026-03-17"),
            ("openai", "gpt-5.5"),
            ("openai", "gpt-5.5-2026-04-23"),
            ("openai", "gpt-5.6"),
            ("openai", "gpt-5.6-luna"),
            ("openai", "gpt-5.6-sol"),
            ("openai", "gpt-5.6-terra"),
        ),
    ),
    (
        ("effort", ("none", "minimal", "low", "medium", "high"), "medium"),
        (
            ("anthropic", "claude-3-7-sonnet-20250219"),
            ("anthropic", "claude-4-opus-20250514"),
            ("anthropic", "claude-4-sonnet-20250514"),
            ("anthropic", "claude-haiku-4-5"),
            ("anthropic", "claude-haiku-4-5-20251001"),
            ("anthropic", "claude-opus-4-1"),
            ("anthropic", "claude-opus-4-1-20250805"),
            ("anthropic", "claude-opus-4-20250514"),
            ("anthropic", "claude-opus-4-5"),
            ("anthropic", "claude-opus-4-5-20251101"),
            ("anthropic", "claude-sonnet-4-20250514"),
            ("anthropic", "claude-sonnet-4-5"),
            ("anthropic", "claude-sonnet-4-5-20250929"),
            ("openai", "gpt-5.1"),
            ("openai", "gpt-5.1-2025-11-13"),
            ("openai", "gpt-5.1-chat-latest"),
        ),
    ),
    (
        ("effort", ("none", "minimal", "low", "medium", "high", "max"), "medium"),
        (
            ("anthropic", "claude-opus-4-6"),
            ("anthropic", "claude-opus-4-6-20260205"),
            ("anthropic", "claude-sonnet-4-6"),
        ),
    ),
    (
        ("effort", ("none", "minimal", "low", "medium", "high", "xhigh"), "medium"),
        (
            ("openai", "gpt-5.2"),
            ("openai", "gpt-5.2-2025-12-11"),
            ("openai", "gpt-5.4"),
            ("openai", "gpt-5.4-2026-03-05"),
        ),
    ),
    (
        (
            "effort",
            ("none", "minimal", "low", "medium", "high", "xhigh", "max"),
            "medium",
        ),
        (
            ("anthropic", "claude-fable-5"),
            ("anthropic", "claude-mythos-5"),
            ("anthropic", "claude-mythos-preview"),
            ("anthropic", "claude-opus-4-7"),
            ("anthropic", "claude-opus-4-7-20260416"),
            ("anthropic", "claude-opus-4-8"),
            ("anthropic", "claude-opus-5"),
            ("anthropic", "claude-sonnet-5"),
        ),
    ),
    (
        ("toggle", ("none", "default"), "default"),
        (
            ("zai", "glm-4.5"),
            ("zai", "glm-4.5-air"),
            ("zai", "glm-4.5-airx"),
            ("zai", "glm-4.5-flash"),
            ("zai", "glm-4.5-x"),
            ("zai", "glm-4.5v"),
            ("zai", "glm-4.6"),
            ("zai", "glm-4.7"),
            ("zai", "glm-4.7-flash"),
            ("zai", "glm-5"),
            ("zai", "glm-5-code"),
            ("zai", "glm-5-turbo"),
            ("zai", "glm-5.1"),
        ),
    ),
)
_PINNED_1_83_MODEL_CONTROLS = {
    identity: control
    for control, identities in _PINNED_1_83_MODEL_CONTROL_GROUPS
    for identity in identities
}


def upgrade() -> None:
    connection = op.get_bind()
    model_execution_facts = _prepare_model_execution_facts(connection)
    duplicate_memberships = int(
        connection.scalar(
            sa.text(
                """
                SELECT count(*) FROM (
                    SELECT project_id, document_id
                    FROM project_documents
                    GROUP BY project_id, document_id
                    HAVING count(*) > 1
                ) AS duplicate_memberships
                """
            )
        )
        or 0
    )
    if duplicate_memberships:
        raise RuntimeError(
            f"0090 found {duplicate_memberships} duplicate project-document "
            "membership key(s). Reconcile duplicate memberships before retrying; "
            "no schema changes were applied."
        )
    if connection.dialect.name == "postgresql":
        for table_name in _VECTOR_TABLES:
            mismatched = int(
                connection.scalar(
                    sa.text(
                        f"SELECT count(*) FROM {table_name} "
                        "WHERE embedding IS NOT NULL AND vector_dims(embedding) <> 1024"
                    )
                )
                or 0
            )
            if mismatched:
                raise RuntimeError(
                    f"0090 found {mismatched} {table_name} embedding row(s) "
                    "outside the required 1024-dimensional storage contract. "
                    "Rebuild those derived embeddings before retrying; no schema "
                    "changes were applied."
                )

    _write_model_execution_facts(connection, model_execution_facts)
    if (
        not sa.inspect(connection)
        .get_pk_constraint("project_documents")
        .get("constrained_columns")
    ):
        op.create_primary_key(
            "project_documents_pkey",
            "project_documents",
            ["project_id", "document_id"],
        )
    if connection.dialect.name == "postgresql":
        _canonicalize_rebuild_constraint_names(connection)
    if connection.dialect.name == "postgresql":
        for table_name in _VECTOR_TABLES:
            op.execute(
                sa.text(
                    f"ALTER TABLE {table_name} ALTER COLUMN embedding "
                    "TYPE vector(1024) USING embedding::vector(1024)"
                )
            )

    op.drop_index(
        "ix_external_source_chunks_document",
        table_name="external_source_search_chunks",
    )
    op.drop_index(
        "ix_external_source_nlab_aliases_document",
        table_name="external_source_nlab_aliases",
    )
    for table_name in (
        "document_artifacts",
        "document_alignment_pages",
        "external_source_settings",
    ):
        with op.batch_alter_table(table_name) as batch:
            batch.drop_column("updated_at")
            batch.drop_column("created_at")
    with op.batch_alter_table("chat_threads") as batch:
        batch.drop_column("created_at")
    with op.batch_alter_table("project_documents") as batch:
        batch.drop_column("updated_at")
    with op.batch_alter_table("projects") as batch:
        batch.drop_column("updated_at")


def downgrade() -> None:
    raise RuntimeError(
        "0090 is irreversible because it discards unowned provider capability "
        "metadata while freezing the versioned execution facts. Restore a "
        "pre-0090 backup to roll back."
    )


def _prepare_model_execution_facts(
    connection: sa.engine.Connection,
) -> list[tuple[str, dict[str, object], str]]:
    rows = connection.execute(
        sa.text(
            "SELECT id, provider_slug, adapter_family, base_url, remote_model_id, "
            "capability_hints, context_limit, output_limit "
            "FROM llm_provider_models ORDER BY id"
        )
    ).mappings()
    prepared: list[tuple[str, dict[str, object], str]] = []
    invalid_ids: list[str] = []
    fingerprints: dict[str, list[str]] = {}
    for row in rows:
        model_id = str(row["id"])
        raw_hints = row["capability_hints"]
        if connection.dialect.name != "postgresql" and isinstance(raw_hints, str):
            try:
                raw_hints = json.loads(raw_hints)
            except json.JSONDecodeError:
                invalid_ids.append(model_id)
                continue
        if not isinstance(raw_hints, Mapping):
            invalid_ids.append(model_id)
            continue
        try:
            facts = _canonical_execution_facts(
                provider_slug=row["provider_slug"],
                remote_model_id=row["remote_model_id"],
                raw_hints=raw_hints,
            )
            fingerprint = _route_fingerprint(row, facts)
        except (TypeError, ValueError):
            invalid_ids.append(model_id)
            continue
        prepared.append((model_id, facts, fingerprint))
        fingerprints.setdefault(fingerprint, []).append(model_id)
    if invalid_ids:
        raise RuntimeError(
            "0090 cannot canonicalize model execution facts for "
            f"{len(invalid_ids)} model identity row(s): "
            f"{_bounded_identities(invalid_ids)}. No schema changes were applied."
        )
    duplicate_ids = [
        model_id
        for model_ids in fingerprints.values()
        if len(model_ids) > 1
        for model_id in model_ids
    ]
    if duplicate_ids:
        raise RuntimeError(
            "0090 found canonical execution-route collisions for "
            f"{len(duplicate_ids)} model identity row(s): "
            f"{_bounded_identities(duplicate_ids)}. Reconcile duplicate identities "
            "before retrying; no schema changes were applied."
        )
    return prepared


def _write_model_execution_facts(
    connection: sa.engine.Connection,
    rows: list[tuple[str, dict[str, object], str]],
) -> None:
    if not rows:
        return
    temporary = sa.text(
        "UPDATE llm_provider_models SET route_fingerprint = :fingerprint WHERE id = :id"
    )
    for model_id, _facts, _fingerprint in rows:
        connection.execute(
            temporary,
            {
                "id": model_id,
                "fingerprint": hashlib.sha256(f"0090:{model_id}".encode()).hexdigest(),
            },
        )
    canonical = sa.text(
        "UPDATE llm_provider_models SET capability_hints = :facts, "
        "route_fingerprint = :fingerprint WHERE id = :id"
    ).bindparams(
        sa.bindparam(
            "facts",
            type_=(
                postgresql.JSONB()
                if connection.dialect.name == "postgresql"
                else sa.JSON()
            ),
        )
    )
    for model_id, facts, fingerprint in rows:
        connection.execute(
            canonical,
            {"id": model_id, "facts": facts, "fingerprint": fingerprint},
        )


def _route_fingerprint(row: Mapping[str, object], facts: Mapping[str, object]) -> str:
    canonical = json.dumps(
        {
            "adapter_family": row["adapter_family"],
            "base_url": row["base_url"],
            "capability_hints": facts,
            "context_limit": row["context_limit"],
            "output_limit": row["output_limit"],
            "provider_slug": row["provider_slug"],
            "remote_model_id": row["remote_model_id"],
        },
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _canonical_execution_facts(
    *,
    provider_slug: object,
    remote_model_id: object,
    raw_hints: Mapping[object, object],
) -> dict[str, object]:
    """Freeze execution facts without importing mutable runtime model metadata."""

    if not isinstance(provider_slug, str) or not isinstance(remote_model_id, str):
        raise TypeError("model route identity must be textual")
    if "schema_version" in raw_hints:
        return _validate_v1_execution_facts(raw_hints)

    explicit = raw_hints.get("reasoning_control")
    if explicit is not None:
        control = _validate_reasoning_control(explicit)
    else:
        control = _release_pinned_reasoning_control(
            provider_slug=provider_slug,
            remote_model_id=remote_model_id,
        )
        supported = raw_hints.get("supported_parameters")
        if supported is not None and (
            not isinstance(supported, list)
            or not all(isinstance(item, str) for item in supported)
        ):
            raise TypeError("supported_parameters must be an array of strings")
        if control is None:
            if isinstance(supported, list) and "reasoning_effort" in supported:
                control = {
                    "kind": "effort",
                    "options": ["low", "medium", "high"],
                    "default": "medium",
                }
            elif isinstance(supported, list) and "thinking" in supported:
                control = {
                    "kind": "toggle",
                    "options": ["none", "default"],
                    "default": "default",
                }
    return {"schema_version": 1, "reasoning_control": control}


def _release_pinned_reasoning_control(
    *,
    provider_slug: str,
    remote_model_id: str,
) -> dict[str, object] | None:
    """Return one exact release-pinned decision without family inference."""

    value = _PINNED_1_83_MODEL_CONTROLS.get(
        (provider_slug.strip().lower(), remote_model_id.strip().lower())
    )
    if value is None:
        return None
    kind, options, default = value
    return {"kind": kind, "options": list(options), "default": default}


def _validate_v1_execution_facts(
    value: Mapping[object, object],
) -> dict[str, object]:
    if set(value) != {"schema_version", "reasoning_control"}:
        raise ValueError("model execution facts must have the exact V1 fields")
    version = value["schema_version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError("model execution facts have an unsupported version")
    raw_control = value["reasoning_control"]
    return {
        "schema_version": 1,
        "reasoning_control": (
            None if raw_control is None else _validate_reasoning_control(raw_control)
        ),
    }


def _validate_reasoning_control(value: object) -> dict[str, object]:
    if not isinstance(value, Mapping) or set(value) != {
        "kind",
        "options",
        "default",
    }:
        raise ValueError("reasoning control must have the exact V1 fields")
    kind = value["kind"]
    options = value["options"]
    default = value["default"]
    if (
        not isinstance(kind, str)
        or kind not in {"effort", "toggle"}
        or not isinstance(options, list)
        or not options
        or not all(isinstance(option, str) for option in options)
        or not isinstance(default, str)
    ):
        raise TypeError("reasoning control contains invalid scalar types")
    if (
        len(set(options)) != len(options)
        or any(option not in _REASONING_EFFORTS for option in options)
        or default not in options
        or (kind == "effort" and "default" in options)
        or (kind == "toggle" and options != ["none", "default"])
    ):
        raise ValueError("reasoning control contains invalid values")
    return {"kind": kind, "options": list(options), "default": default}


def _bounded_identities(identities: list[str]) -> str:
    shown = identities[:10]
    suffix = "" if len(identities) <= 10 else ", ..."
    return ", ".join(shown) + suffix


def _canonicalize_rebuild_constraint_names(
    connection: sa.engine.Connection,
) -> None:
    """Remove temporary-table spellings left by atomic rebuild migrations."""

    preparer = connection.dialect.identifier_preparer
    lookup = sa.text(
        """
        SELECT EXISTS (
            SELECT 1
            FROM pg_constraint AS con
            JOIN pg_class AS table_class ON table_class.oid = con.conrelid
            JOIN pg_namespace AS namespace
              ON namespace.oid = table_class.relnamespace
            WHERE namespace.nspname = current_schema()
              AND table_class.relname = :table_name
              AND con.conname = :constraint_name
        )
        """
    )
    for (table_name, old_name), new_name in _REBUILT_CONSTRAINT_NAMES.items():
        if not connection.scalar(
            lookup,
            {"table_name": table_name, "constraint_name": old_name},
        ):
            continue
        connection.execute(
            sa.text(
                f"ALTER TABLE {preparer.quote(table_name)} "
                f"RENAME CONSTRAINT {preparer.quote(old_name)} "
                f"TO {preparer.quote(new_name)}"
            )
        )
