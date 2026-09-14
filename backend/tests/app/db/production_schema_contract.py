"""Exact, test-owned PostgreSQL production catalog contract.

The checked JSON manifest is the single schema inventory.  This module owns its
catalog projection, exact comparator, coverage annotations, and Markdown renderer;
production code deliberately does not import it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import copy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from sqlalchemy.engine import Connection

MANIFEST_PATH = Path(__file__).with_name("production_schema_manifest.json")
REPORT_PATH = Path(__file__).parents[4] / "docs" / "production-schema.md"
TEST_EXPECTED_SHARED_TABLES = frozenset(
    {
        "alembic_version",
        "checkpoint_blobs",
        "checkpoint_migrations",
        "checkpoint_writes",
        "checkpoints",
    }
)
EXPECTED_PRODUCTION_EXTENSIONS = frozenset({"pg_textsearch", "plpgsql", "vector"})

_RELATION_KIND_LABELS = {
    "r": "ordinary_table",
    "p": "partitioned_table",
    "v": "view",
    "m": "materialized_view",
    "S": "sequence",
    "f": "foreign_table",
}


@dataclass(frozen=True, slots=True)
class TableAuthority:
    purpose: str
    reader: str
    maintenance: str
    retention: str


@dataclass(frozen=True, slots=True)
class JsonContract:
    owner: str
    contract: str
    versioning: str


@dataclass(frozen=True, slots=True)
class TimestampBehavior:
    purpose: str
    writer: str


# Exact-cover annotations: tests prove there are neither omissions nor stale keys.
TABLE_AUTHORITIES: dict[str, TableAuthority] = {
    "project_markdown_artifacts": TableAuthority(
        "Current generated Markdown with stable project/filename identity",
        "project artifact API and virtual-file backend",
        "project artifact service commits each overwrite and exact edit",
        "project lifetime, independent of originating chats",
    ),
    "document_search_metadata": TableAuthority(
        "First coarse OCR chunk title, terms, concepts, and independent extraction state",
        "project document search and metadata worker",
        "generation-fenced metadata extraction admission and completion",
        "document lifetime; replaced with current OCR generation",
    ),
    "arxiv_document_sources": TableAuthority(
        "Exact imported arXiv identity",
        "arXiv repository",
        "replace with document import identity",
        "document lifetime",
    ),
    "arxiv_read_snapshot_chat_references": TableAuthority(
        "Retention pins from durable assistant artifacts to exact arXiv snapshots",
        "arXiv snapshot cleanup",
        "chat repository on assistant persistence and fork",
        "chat-message lifetime",
    ),
    "arxiv_read_snapshots": TableAuthority(
        "Immutable normalized Markdown for exact-version arXiv line reads",
        "arXiv research service",
        "first successful read and bounded daily cleanup",
        "configured inactivity retention unless pinned by a retained chat artifact",
    ),
    "chat_messages": TableAuthority(
        "Visible canonical conversation messages, human-owned LangGraph input-checkpoint references, plus rebuildable normalized search text",
        "chat history, replay, and per-message built-in PostgreSQL FTS",
        "chat repository on create, checkpoint admission, completion, edit, replacement, and fork via app.chat.search_projection",
        "thread lifetime; the projection deletes with its message row",
    ),
    "chat_thread_creation_requests": TableAuthority(
        "Consumed idempotency receipts",
        "thread-create admission",
        "chat repository",
        "project lifetime",
    ),
    "chat_threads": TableAuthority(
        "Conversation identity and mutable title/head state",
        "chat routes and repository",
        "chat repository",
        "project lifetime",
    ),
    "document_alignment_pages": TableAuthority(
        "Current generation-owned alignment cache",
        "selection/alignment reader",
        "alignment publisher",
        "replaced by generation; document lifetime",
    ),
    "document_artifacts": TableAuthority(
        "One current PDF/OCR/annotation artifact projection",
        "document, alignment, and RAG repositories",
        "document pipeline and annotation service",
        "document lifetime",
    ),
    "document_chat_anchors": TableAuthority(
        "Stable and submitted chat selection provenance",
        "chat/selection repositories",
        "chat anchor service",
        "thread/document lifetime",
    ),
    "document_chunks": TableAuthority(
        "Final RAG text plus derived search vectors",
        "RAG retrieval",
        "generation-fenced RAG publisher",
        "replaced by document generation",
    ),
    "document_statement_edges": TableAuthority(
        "Normalized statement reference graph",
        "statement index",
        "all-or-nothing statement publisher",
        "replaced by document generation",
    ),
    "document_statement_extraction_parts": TableAuthority(
        "Paid extraction chunk checkpoint",
        "statement extraction resume",
        "checkpoint cache",
        "temporary; expires_at and publication cleanup",
    ),
    "document_statement_labels": TableAuthority(
        "Normalized statement lookup aliases",
        "statement search/resolution",
        "all-or-nothing statement publisher",
        "replaced by document generation",
    ),
    "document_statements": TableAuthority(
        "Published statement text and Markdown ranges",
        "statement search/context and RAG",
        "all-or-nothing statement publisher",
        "replaced by document generation",
    ),
    "document_tex_source_checkpoints": TableAuthority(
        "Generation-fenced TeX input checkpoint",
        "statement extraction",
        "checkpoint cache",
        "temporary; expires_at and publication cleanup",
    ),
    "documents": TableAuthority(
        "Document identity and processing state machine",
        "project/document/pipeline services",
        "document pipeline",
        "until last project membership is removed",
    ),
    "external_source_documents": TableAuthority(
        "Canonical mutable external-source snapshot",
        "external-source tools and retrieval",
        "source synchronization replace",
        "until next source snapshot",
    ),
    "external_source_catalog_identities": TableAuthority(
        "Compact resolver candidate projection",
        "external-source catalog and invalidation",
        "source synchronization replace",
        "parent snapshot lifetime",
    ),
    "external_source_nlab_aliases": TableAuthority(
        "Derived nLab alias lookup",
        "external-source catalog",
        "source synchronization replace",
        "parent snapshot lifetime",
    ),
    "external_source_reference_edges": TableAuthority(
        "Compact cross-source reference projection",
        "external-source reader",
        "source synchronization replace",
        "parent snapshot lifetime",
    ),
    "external_source_resolution_dependencies": TableAuthority(
        "Resolver lookup dependencies for targeted invalidation",
        "external-source publication",
        "source synchronization replace",
        "parent snapshot lifetime",
    ),
    "external_source_projection_generations": TableAuthority(
        "Monotonic invalidation generation allocator",
        "external-source publication",
        "external-source repository",
        "durable singleton",
    ),
    "external_source_projection_stale": TableAuthority(
        "Coalesced logical-key projection repair work",
        "external-source synchronizers",
        "identity publication and generation-fenced repair",
        "until observed repair publication",
    ),
    "external_source_search_chunks": TableAuthority(
        "Derived external-source search passages/vectors",
        "external-source retrieval",
        "source synchronization replace",
        "parent snapshot lifetime",
    ),
    "external_source_sections": TableAuthority(
        "Authoritative structural offsets into source Markdown",
        "external-source tools/catalog",
        "source synchronization replace",
        "parent snapshot lifetime",
    ),
    "external_source_settings": TableAuthority(
        "Version-fenced product source preferences",
        "settings and sync admission",
        "settings service",
        "durable singleton per source",
    ),
    "external_source_sync_states": TableAuthority(
        "Source commit, upstream-check history, attempt eligibility, and queued/running ownership",
        "sync scheduler/workers",
        "external-source synchronization",
        "durable singleton per indexed source",
    ),
    "llm_provider_connections": TableAuthority(
        "Current encrypted provider credential, protocol-neutral base URL, and bounded account discovery observation",
        "LLM registry execution",
        "connection service",
        "provider lifetime; rotated in place",
    ),
    "llm_model_context_preferences": TableAuthority(
        "Provider/model context limit (null or 2 through 2,147,483,647) and nullable automatic-compaction override",
        "LLM admission, context accounting, and model settings",
        "model context settings service",
        "provider lifetime; manual-model deletion removes its exact preference",
    ),
    "llm_provider_models": TableAuthority(
        "Sparse enabled, selected, manual, or account-discovered model identities and explicit inference protocol",
        "model picker, task selection validation, and adapter construction",
        "model enablement and explicit discovery/manual model commands",
        "provider lifetime; disconnected entries remain dormant",
    ),
    "llm_providers": TableAuthority(
        "Global provider product identity and adapter definition",
        "LLM registry",
        "built-in provider seed maintenance",
        "application lifetime",
    ),
    "llm_task_selections": TableAuthority(
        "Selected symbolic provider/model pair and reasoning",
        "LLM task resolution",
        "task selection command",
        "durable singleton per configured task",
    ),
    "project_documents": TableAuthority(
        "Ordered project/document membership",
        "project document listings",
        "project repository",
        "membership lifetime",
    ),
    "projects": TableAuthority(
        "Workspace identity",
        "project routes",
        "project repository",
        "until user deletion",
    ),
}

JSON_CONTRACTS: dict[str, JsonContract] = {
    "project_markdown_artifacts.citation_provenance": JsonContract(
        "app.projects.artifact_citations",
        "original PDF and external source evidence referenced by generated Markdown",
        "strict version 1 discriminated evidence models; independent of originating chat",
    ),
    "document_search_metadata.key_terms": JsonContract(
        "document metadata extraction",
        "bounded source-supported term strings",
        "current structured extraction contract",
    ),
    "document_search_metadata.concepts": JsonContract(
        "document metadata extraction",
        "bounded source-supported concept phrases",
        "current structured extraction contract",
    ),
    "document_search_metadata.provenance": JsonContract(
        "document metadata extraction",
        "captured extraction reference, first-chunk offsets, and prompt version",
        "prompt version; source ownership uses the document generation and OCR revision",
    ),
    "chat_messages.parts_json": JsonContract(
        "app.chat.message_parts",
        "ordered original Markdown/LaTeX product transcript",
        "strict schema_version 1 codec; search_text is its derived math_english_v1 projection",
    ),
    "chat_messages.metadata_json": JsonContract(
        "app.chat.context.message_metadata_types and app.chat.context.assistant_metadata",
        "role-discriminated human/assistant metadata",
        "strict current codecs; migrated before steady reads",
    ),
    "chat_threads.metadata_json": JsonContract(
        "app.chat.thread_workspace_state and app.chat.repository",
        "thread workspace state plus fork-naming scalars",
        "workspace schema_version is strict; repository owns the closed fork metadata keys",
    ),
    "document_alignment_pages.alignment_json": JsonContract(
        "doc_processing.layout.alignment",
        "one page alignment shard",
        "alignment_version column plus strict field hydration",
    ),
    "document_artifacts.annotations_json": JsonContract(
        "app.documents.schemas",
        "annotation snapshot",
        "version field and strict request/response schema",
    ),
    "document_artifacts.ocr_blocks_json": JsonContract(
        "doc_processing.layout.artifacts.ocr_blocks",
        "OCR block payload",
        "typed payload version",
    ),
    "document_artifacts.pdf_line_index_json": JsonContract(
        "doc_processing.layout.artifacts.pdf_line_index",
        "PDF line index payload",
        "pdf_line_index_version column",
    ),
    "document_chat_anchors.pages_json": JsonContract(
        "app.chat.context.selection_types",
        "compact selection pages/rectangles",
        "strict canonical selection codec",
    ),
    "document_chunks.statement_part_memberships_json": JsonContract(
        "app.rag.chunk_contracts",
        "statement-part membership projection",
        "strict current payload",
    ),
    "document_statement_extraction_parts.normalized_result_json": JsonContract(
        "doc_processing statement extraction",
        "normalized paid chunk result",
        "temporary checkpoint contract; discarded after publish",
    ),
    "documents.processing_progress_json": JsonContract(
        "app.documents.progress",
        "bounded current processing progress",
        "strict Pydantic contract; nullable state projection",
    ),
    "documents.statement_extraction_config_reference_json": JsonContract(
        "app.ingestion.extraction_config_handoff",
        "secret-free symbolic provider/model, normalized reasoning effort, and chunk limit retained only for pending statement publication/repair",
        "closed queue payload; cleared when pending statement work settles",
    ),
    "llm_provider_models.capability_hints": JsonContract(
        "app.llm_registry.model_capabilities.StoredModelCapabilitiesV1",
        "revisioned supported protocols, preferred protocol, reasoning control, and bounded source revisions",
        "strict V1 cache decoded with its mirrored api_protocol; replaced atomically on current publication",
    ),
    "llm_provider_connections.discovery_overlay_json": JsonContract(
        "app.llm_registry.discovery_overlay V1",
        "bounded secret-free account model identity/display plus revisioned capability observation",
        "strict V1 document; stale versions decode empty and connection identity changes clear it",
    ),
}

TIMESTAMP_BEHAVIORS: dict[str, TimestampBehavior] = {
    "project_markdown_artifacts.created_at": TimestampBehavior(
        "stable artifact creation time", "database default"
    ),
    "project_markdown_artifacts.updated_at": TimestampBehavior(
        "current artifact content/title write time",
        "project artifact service database clock",
    ),
    "document_search_metadata.updated_at": TimestampBehavior(
        "Metadata task/result last mutation", "metadata repository application clock"
    ),
    "document_search_metadata.lease_expires_at": TimestampBehavior(
        "Metadata execution ownership expiration", "metadata admission and worker"
    ),
    "arxiv_read_snapshots.fetched_at": TimestampBehavior(
        "successful renderer acquisition time", "arXiv research service"
    ),
    "arxiv_read_snapshots.last_read_at": TimestampBehavior(
        "snapshot inactivity retention boundary", "arXiv snapshot repository"
    ),
    "chat_threads.updated_at": TimestampBehavior(
        "conversation activity order and optimistic observation",
        "chat repository on visible mutation",
    ),
    "document_statement_extraction_parts.expires_at": TimestampBehavior(
        "temporary checkpoint retention boundary", "checkpoint publisher"
    ),
    "document_tex_source_checkpoints.expires_at": TimestampBehavior(
        "temporary source retention boundary", "checkpoint publisher"
    ),
    "documents.statement_extraction_lease_expires_at": TimestampBehavior(
        "renewable statement-worker ownership", "pipeline state service"
    ),
    "external_source_sync_states.last_successful_check_at": TimestampBehavior(
        "last fully reconciled successful upstream check; unknown historical times remain null",
        "source worker on upstream-check completion",
    ),
    "external_source_sync_states.last_attempt_started_at": TimestampBehavior(
        "latest execution start, distinct from time spent queued", "source worker"
    ),
    "external_source_sync_states.lease_expires_at": TimestampBehavior(
        "renewable source-sync ownership", "sync scheduler/worker"
    ),
    "external_source_sync_states.next_run_at": TimestampBehavior(
        "next attempt eligibility including success schedule, retries, and pending repair",
        "sync scheduler/worker",
    ),
    "project_documents.created_at": TimestampBehavior(
        "stable project membership pagination order", "database default"
    ),
    "projects.created_at": TimestampBehavior(
        "stable project listing order", "database default"
    ),
}

DROPPED_INDEX_RATIONALE = {
    "ix_external_source_chunks_document": "uq_external_source_chunk_key already begins with document_id; test_parent_child_replacement_plans_use_leading_unique_indexes proves production-shaped replacement selects/deletes use it.",
    "ix_external_source_nlab_aliases_document": "uq_external_source_nlab_alias already begins with document_id; test_parent_child_replacement_plans_use_leading_unique_indexes proves production-shaped replacement selects/deletes use it.",
}


class CatalogMismatch(AssertionError):
    """An exact application-owned catalog comparison failed."""


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def compare_catalog(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> None:
    """Compare canonical JSON catalogs exactly, including row multiplicity.

    Mismatch details deliberately contain only schema-object identities and counts.
    Catalog definitions can contain SQL literals, so echoing complete rows would make
    this test oracle an accidental diagnostic channel for application data.
    """

    if expected == actual:
        return
    messages: list[str] = []
    for section in sorted(set(expected) | set(actual)):
        expected_rows = Counter(_stable_json(row) for row in expected.get(section, []))
        actual_rows = Counter(_stable_json(row) for row in actual.get(section, []))
        missing = sorted((expected_rows - actual_rows).elements())
        unexpected = sorted((actual_rows - expected_rows).elements())
        if missing:
            messages.append(
                f"{section}: missing {_summarize_catalog_rows(section, missing)}"
            )
        if unexpected:
            messages.append(
                f"{section}: unexpected {_summarize_catalog_rows(section, unexpected)}"
            )
    if not messages:
        return
    raise CatalogMismatch("Production catalog mismatch:\n" + "\n".join(messages))


def with_unexpected_object(
    catalog: Mapping[str, Any],
    *,
    section: str,
    row: Mapping[str, Any],
) -> dict[str, Any]:
    """Inject one app-owned catalog row without mutating the authority."""

    if section not in {
        "extensions",
        "tables",
        "views",
        "materialized_views",
        "sequences",
        "foreign_tables",
        "constraints",
        "indexes",
        "functions",
        "triggers",
    }:
        raise ValueError(f"Unsupported negative-fixture section {section!r}.")
    changed = copy.deepcopy(catalog)
    changed[section].append(dict(row))
    changed[section].sort(key=_stable_json)
    return changed


def capture_postgres_catalog(connection: Connection) -> dict[str, Any]:
    """Capture every application-owned object in the connection's current schema."""

    schema = connection.scalar(sa.text("SELECT current_schema()"))
    parameters = {"schema": schema}
    extensions = [
        {"name": name}
        for (name,) in connection.execute(
            sa.text("SELECT extname FROM pg_extension ORDER BY extname")
        ).all()
    ]
    relation_rows = connection.execute(
        sa.text(
            """
            SELECT c.relname, c.relkind,
                   COALESCE(c.reloptions, ARRAY[]::text[]), c.relpersistence
            FROM pg_class AS c
            JOIN pg_namespace AS n ON n.oid = c.relnamespace
            WHERE n.nspname = :schema
              AND c.relkind IN ('r', 'p', 'v', 'm', 'S', 'f')
              AND NOT EXISTS (
                SELECT 1 FROM pg_depend AS d
                JOIN pg_extension AS e ON e.oid = d.refobjid
                WHERE d.classid = 'pg_class'::regclass AND d.objid = c.oid
                  AND d.refclassid = 'pg_extension'::regclass
                  AND d.deptype = 'e'
              )
            ORDER BY c.relname
            """
        ),
        parameters,
    ).all()
    all_tables = {
        name
        for name, kind, _options, _persistence in relation_rows
        if kind in {"r", "p"}
    }
    # This test-owned oracle is intentionally independent of Alembic's production
    # ownership constant; a separate test proves the two exact sets agree.
    app_tables = all_tables - TEST_EXPECTED_SHARED_TABLES
    app_column_relations = {
        name
        for name, kind, _options, _persistence in relation_rows
        if kind in {"r", "p", "v", "m", "f"}
        and (kind not in {"r", "p"} or name in app_tables)
    }

    tables = [
        {
            "name": name,
            "kind": _RELATION_KIND_LABELS[kind],
            "reloptions": sorted(options or []),
            "persistence": persistence,
        }
        for name, kind, options, persistence in relation_rows
        if kind in {"r", "p"} and name in app_tables
    ]
    views = [
        {
            "name": name,
            "reloptions": sorted(options or []),
            "persistence": persistence,
        }
        for name, kind, options, persistence in relation_rows
        if kind == "v"
    ]
    materialized_views = [
        {
            "name": name,
            "reloptions": sorted(options or []),
            "persistence": persistence,
        }
        for name, kind, options, persistence in relation_rows
        if kind == "m"
    ]
    relation_persistence = {
        name: persistence for name, _kind, _options, persistence in relation_rows
    }
    app_sequence_names = {
        name for name, kind, _options, _persistence in relation_rows if kind == "S"
    }
    sequences = [
        {
            "name": name,
            "type": type_name,
            "start": start,
            "increment": increment,
            "minimum": minimum,
            "maximum": maximum,
            "cache": cache,
            "cycle": cycle,
            "reloptions": sorted(options or []),
            "persistence": relation_persistence[name],
            "owned_by": (
                None
                if owner_table is None
                else {
                    "schema": ("current" if owner_schema == schema else owner_schema),
                    "table": owner_table,
                    "column": owner_column,
                    "dependency": ownership_dependency,
                }
            ),
        }
        for name, type_name, start, increment, maximum, minimum, cache, cycle, options, owner_schema, owner_table, owner_column, ownership_dependency in connection.execute(
            sa.text(
                """
                SELECT sequence.relname,
                       pg_catalog.format_type(definition.seqtypid, NULL),
                       definition.seqstart, definition.seqincrement,
                       definition.seqmax, definition.seqmin,
                       definition.seqcache, definition.seqcycle,
                       COALESCE(sequence.reloptions, ARRAY[]::text[]),
                       owner_namespace.nspname, owner.relname,
                       attribute.attname, dependency.deptype
                FROM pg_class AS sequence
                JOIN pg_namespace AS namespace
                  ON namespace.oid = sequence.relnamespace
                JOIN pg_sequence AS definition
                  ON definition.seqrelid = sequence.oid
                LEFT JOIN pg_depend AS dependency
                  ON dependency.classid = 'pg_class'::regclass
                 AND dependency.objid = sequence.oid
                 AND dependency.refclassid = 'pg_class'::regclass
                 AND dependency.deptype IN ('a', 'i')
                LEFT JOIN pg_class AS owner
                  ON owner.oid = dependency.refobjid
                LEFT JOIN pg_namespace AS owner_namespace
                  ON owner_namespace.oid = owner.relnamespace
                LEFT JOIN pg_attribute AS attribute
                  ON attribute.attrelid = dependency.refobjid
                 AND attribute.attnum = dependency.refobjsubid
                WHERE namespace.nspname = :schema
                  AND sequence.relkind = 'S'
                ORDER BY sequence.relname
                """
            ),
            parameters,
        ).all()
        if name in app_sequence_names
    ]
    foreign_tables = [
        {
            "name": name,
            "reloptions": sorted(options or []),
            "persistence": persistence,
        }
        for name, kind, options, persistence in relation_rows
        if kind == "f"
    ]
    columns = [
        {
            "table": table,
            "name": name,
            "type": type_name,
            "nullable": not not_null,
            "default": _normalize_sql(default),
            "generated": generated or "",
            "identity": identity or "",
            "collation": collation,
        }
        for table, name, _position, type_name, not_null, default, generated, identity, collation in connection.execute(
            sa.text(
                """
                SELECT c.relname, a.attname, a.attnum,
                       pg_catalog.format_type(a.atttypid, a.atttypmod),
                       a.attnotnull, pg_get_expr(ad.adbin, ad.adrelid, true),
                       a.attgenerated, a.attidentity,
                       CASE WHEN a.attcollation = 0 THEN NULL
                            ELSE collation_namespace.nspname || '.' ||
                                 declared_collation.collname
                       END
                FROM pg_attribute AS a
                JOIN pg_class AS c ON c.oid = a.attrelid
                JOIN pg_namespace AS n ON n.oid = c.relnamespace
                LEFT JOIN pg_attrdef AS ad
                  ON ad.adrelid = a.attrelid AND ad.adnum = a.attnum
                LEFT JOIN pg_collation AS declared_collation
                  ON declared_collation.oid = a.attcollation
                LEFT JOIN pg_namespace AS collation_namespace
                  ON collation_namespace.oid = declared_collation.collnamespace
                WHERE n.nspname = :schema
                  AND c.relkind IN ('r', 'p', 'v', 'm', 'f')
                  AND a.attnum > 0 AND NOT a.attisdropped
                ORDER BY c.relname, a.attnum
                """
            ),
            parameters,
        ).all()
        if table in app_column_relations
    ]
    constraints = [
        {
            "table": table,
            "name": name,
            "kind": kind,
            "definition": _normalize_sql(definition),
            "deferrable": deferrable,
            "deferred": deferred,
            "validated": validated,
        }
        for table, name, kind, definition, deferrable, deferred, validated in connection.execute(
            sa.text(
                """
                SELECT c.relname, con.conname, con.contype,
                       pg_get_constraintdef(con.oid, true), con.condeferrable,
                       con.condeferred, con.convalidated
                FROM pg_constraint AS con
                JOIN pg_class AS c ON c.oid = con.conrelid
                JOIN pg_namespace AS n ON n.oid = c.relnamespace
                WHERE n.nspname = :schema AND con.contype <> 'n'
                ORDER BY c.relname, con.conname
                """
            ),
            parameters,
        ).all()
        if table in app_tables
    ]
    indexes: list[dict[str, Any]] = []
    for row in connection.execute(
        sa.text(
            """
            SELECT t.relname, i.relname, x.indisunique, x.indisprimary,
                   x.indisvalid, x.indisready, am.amname,
                   pg_get_expr(x.indpred, x.indrelid, true),
                   COALESCE(i.reloptions, ARRAY[]::text[]), x.indnkeyatts,
                   x.indnatts, x.indoption::smallint[], x.indclass::oid[],
                   x.indcollation::oid[], x.indnullsnotdistinct
            FROM pg_index AS x
            JOIN pg_class AS i ON i.oid = x.indexrelid
            JOIN pg_class AS t ON t.oid = x.indrelid
            JOIN pg_namespace AS n ON n.oid = t.relnamespace
            JOIN pg_am AS am ON am.oid = i.relam
            WHERE n.nspname = :schema
            ORDER BY t.relname, i.relname
            """
        ),
        parameters,
    ).all():
        table = row[0]
        if table not in app_tables | {view["name"] for view in materialized_views}:
            continue
        elements: list[dict[str, Any]] = []
        for position in range(row[10]):
            expression = connection.scalar(
                sa.text(
                    "SELECT pg_get_indexdef(to_regclass(:index_name), :position, true)"
                ),
                {"index_name": row[1], "position": position + 1},
            )
            option = row[11][position] if position < len(row[11]) else 0
            opclass_oid = row[12][position] if position < len(row[12]) else 0
            collation_oid = row[13][position] if position < len(row[13]) else 0
            elements.append(
                {
                    "expression": _normalize_sql(expression),
                    "included": position >= row[9],
                    "direction": None
                    if position >= row[9]
                    else ("desc" if option & 1 else "asc"),
                    "nulls": None
                    if position >= row[9]
                    else ("first" if option & 2 else "last"),
                    "opclass": _regclass_name(connection, "pg_opclass", opclass_oid),
                    "collation": _regclass_name(
                        connection, "pg_collation", collation_oid
                    ),
                }
            )
        index = {
            "table": table,
            "name": row[1],
            "unique": row[2],
            "primary": row[3],
            "valid": row[4],
            "ready": row[5],
            "method": row[6],
            "predicate": _normalize_sql(row[7]),
            "reloptions": sorted(row[8] or []),
            "elements": elements,
            "nulls_not_distinct": row[14],
        }
        indexes.append(index)
    enums = [
        {"name": name, "values": values}
        for name, values in connection.execute(
            sa.text(
                """
                SELECT t.typname, array_agg(e.enumlabel ORDER BY e.enumsortorder)
                FROM pg_type AS t
                JOIN pg_namespace AS n ON n.oid = t.typnamespace
                JOIN pg_enum AS e ON e.enumtypid = t.oid
                WHERE n.nspname = :schema
                  AND NOT EXISTS (
                    SELECT 1 FROM pg_depend AS d
                    WHERE d.classid = 'pg_type'::regclass AND d.objid = t.oid
                      AND d.refclassid = 'pg_extension'::regclass
                      AND d.deptype = 'e'
                  )
                GROUP BY t.typname ORDER BY t.typname
                """
            ),
            parameters,
        ).all()
    ]
    functions = [
        {
            "name": name,
            "identity_arguments": args,
            "definition": _normalize_sql(definition),
        }
        for name, args, definition in connection.execute(
            sa.text(
                """
                SELECT p.proname, pg_get_function_identity_arguments(p.oid),
                       pg_get_functiondef(p.oid)
                FROM pg_proc AS p
                JOIN pg_namespace AS n ON n.oid = p.pronamespace
                WHERE n.nspname = :schema
                  AND NOT EXISTS (
                    SELECT 1 FROM pg_depend AS d
                    WHERE d.classid = 'pg_proc'::regclass AND d.objid = p.oid
                      AND d.refclassid = 'pg_extension'::regclass
                      AND d.deptype = 'e'
                  )
                ORDER BY p.proname, pg_get_function_identity_arguments(p.oid)
                """
            ),
            parameters,
        ).all()
    ]
    triggers = [
        {"table": table, "name": name, "definition": _normalize_sql(definition)}
        for table, name, definition in connection.execute(
            sa.text(
                """
                SELECT c.relname, t.tgname, pg_get_triggerdef(t.oid, true)
                FROM pg_trigger AS t
                JOIN pg_class AS c ON c.oid = t.tgrelid
                JOIN pg_namespace AS n ON n.oid = c.relnamespace
                WHERE n.nspname = :schema AND NOT t.tgisinternal
                  AND NOT EXISTS (
                    SELECT 1 FROM pg_depend AS d
                    WHERE d.classid = 'pg_trigger'::regclass AND d.objid = t.oid
                      AND d.refclassid = 'pg_extension'::regclass
                      AND d.deptype = 'e'
                  )
                ORDER BY c.relname, t.tgname
                """
            ),
            parameters,
        ).all()
        if table in app_column_relations
    ]
    return {
        "extensions": extensions,
        "tables": tables,
        "views": views,
        "materialized_views": materialized_views,
        "sequences": sequences,
        "foreign_tables": foreign_tables,
        "columns": columns,
        "constraints": constraints,
        "indexes": indexes,
        "enums": enums,
        "functions": functions,
        "triggers": triggers,
    }


def render_report(manifest: Mapping[str, Any]) -> str:
    """Render the checked developer report byte-for-byte from one authority."""

    columns_by_table: dict[str, list[Mapping[str, Any]]] = {}
    for column in manifest["columns"]:
        columns_by_table.setdefault(column["table"], []).append(column)
    indexes_by_table: dict[str, list[Mapping[str, Any]]] = {}
    for index in manifest["indexes"]:
        indexes_by_table.setdefault(index["table"], []).append(index)
    json_by_table: dict[str, list[tuple[str, JsonContract]]] = {}
    for key, contract in JSON_CONTRACTS.items():
        table, column = key.split(".", 1)
        json_by_table.setdefault(table, []).append((column, contract))
    lines = [
        "# Production schema",
        "",
        "This report is generated from the exact PostgreSQL catalog manifest and its exact-cover ownership annotations. Edit the manifest/annotations, then regenerate; do not hand-edit this file.",
        "",
        "`0001_current_schema` is the sole clean-install baseline and includes the current scheduling and ownership fields. The revision remains unchanged. The running development database was updated directly in place while retaining existing corpus data, due dates, and leases; already stamped databases do not replay changes to the baseline during an Alembic upgrade. Historical successful-check and attempt times remain unknown, and legacy leases retain their expiry.",
        "",
        "Shared ownership is limited to the Alembic table (`alembic_version`) and LangGraph checkpoint tables (`checkpoint_migrations`, `checkpoints`, `checkpoint_blobs`, `checkpoint_writes`). PostgreSQL extension-owned objects are compared through their installed extension boundary, not claimed by the application.",
        "",
        "Installed extensions: "
        + ", ".join(f"`{row['name']}`" for row in manifest["extensions"])
        + ".",
        "",
        "Application-owned non-table relations: "
        + ", ".join(
            f"{kind.replace('_', ' ')} `{row['name']}` "
            f"(persistence `{row['persistence']}`)"
            for section, kind in (
                ("views", "view"),
                ("materialized_views", "materialized_view"),
                ("sequences", "sequence"),
                ("foreign_tables", "foreign_table"),
            )
            for row in manifest[section]
        )
        + ".",
        "",
    ]
    for table in manifest["tables"]:
        name = table["name"]
        authority = TABLE_AUTHORITIES[name]
        lines.extend(
            [
                f"## `{name}`",
                "",
                authority.purpose + ".",
                "",
                f"- Reader: {authority.reader}.",
                f"- Maintenance: {authority.maintenance}.",
                f"- Retention: {authority.retention}.",
                f"- Persistence: `{table['persistence']}`.",
                "- Columns: "
                + ", ".join(
                    f"`{column['name']}` {column['type']}"
                    + (" nullable" if column["nullable"] else " not null")
                    + (
                        ""
                        if column["collation"] is None
                        else f" collate `{column['collation']}`"
                    )
                    for column in columns_by_table[name]
                )
                + ".",
                "- Indexes: "
                + ", ".join(
                    f"`{index['name']}` "
                    + (
                        "unique NULLS NOT DISTINCT"
                        if index["unique"] and index["nulls_not_distinct"]
                        else "unique NULLS DISTINCT"
                        if index["unique"]
                        else "non-unique"
                    )
                    for index in indexes_by_table.get(name, [])
                )
                + ".",
            ]
        )
        for column, contract in sorted(json_by_table.get(name, [])):
            lines.append(
                f"- JSON `{column}`: {contract.contract}; owner `{contract.owner}`; {contract.versioning}."
            )
        lines.append("")
    lines.extend(["## Timestamp behaviors", ""])
    for key, behavior in sorted(TIMESTAMP_BEHAVIORS.items()):
        lines.append(f"- `{key}`: {behavior.purpose}; writer: {behavior.writer}.")
    lines.extend(["", "## Deliberate denormalization and dropped indexes", ""])
    lines.append(
        "Search text, embeddings, normalized titles, content hashes, and compact lookup rows are measured read/index projections owned by replace-all publishers; canonical document Markdown and statement rows remain their authority."
    )
    lines.append("")
    for name, rationale in sorted(DROPPED_INDEX_RATIONALE.items()):
        lines.append(f"- `{name}`: {rationale}")
    lines.extend(["", "## Query-plan contracts", ""])
    lines.append(
        "- Document RAG BM25 top-k planning is enforced by `test_production_shaped_keyword_plans_use_bm25_index_at_both_scopes`; project- and document-scoped plans must use `ix_document_chunks_search_text_english_bm25` without a chunk sequential scan."
    )
    lines.append(
        "- External-source BM25 top-k planning is enforced by `test_production_shaped_external_source_plan_uses_bm25_index`; the source-scoped plan must use `ix_external_source_chunks_search_text_english_bm25` without a chunk sequential scan."
    )
    lines.append(
        "- Chat message text is filtered through the expression GIN index `ix_chat_messages_search_text_simple_fts_gin` and ranked with built-in `ts_rank_cd` normalization option 0; PostgreSQL's built-in `simple` configuration preserves the math_english_v1 normalized lexemes without English stemming or stop-word removal, and `app.chat.search_projection` updates that projection in the same transaction as canonical create, completion, edit, replacement, and fork mutations."
    )
    lines.append(
        "- External-source child replacement planning is enforced by `test_parent_child_replacement_plans_use_leading_unique_indexes`; select/delete predicates on `document_id` must use `uq_external_source_chunk_key` and `uq_external_source_nlab_alias` after the redundant child indexes are dropped."
    )
    lines.append("")
    return "\n".join(lines)


def write_manifest_and_report(connection: Connection) -> None:
    """Regenerate both checked files from one reviewed live PostgreSQL catalog."""

    manifest = capture_postgres_catalog(connection)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(render_report(manifest), encoding="utf-8")


def _normalize_sql(value: str | None) -> str | None:
    if value is None:
        return None
    return value.replace("\r\n", "\n").replace("\r", "\n").strip()


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _summarize_catalog_rows(section: str, rows: list[str]) -> str:
    identity_keys = {
        "columns": ("table", "name"),
        "constraints": ("table", "name"),
        "indexes": ("table", "name"),
        "triggers": ("table", "name"),
        "functions": ("name", "identity_arguments"),
    }.get(section, ("name",))
    identities = Counter(
        _stable_json(
            {
                key: parsed[key]
                for key in identity_keys
                if key in parsed
                and isinstance(parsed[key], (str, int, bool, type(None)))
            }
            or {"identity": "unidentified"}
        )
        for row in rows
        for parsed in (json.loads(row),)
    )
    return (
        "["
        + ", ".join(
            f"{identity} x{count}" for identity, count in sorted(identities.items())
        )
        + "]"
    )


def _regclass_name(connection: Connection, catalog: str, oid: int) -> str | None:
    if not oid:
        return None
    return connection.scalar(
        sa.text(
            f"SELECT n.nspname || '.' || c.{'opcname' if catalog == 'pg_opclass' else 'collname'} FROM {catalog} AS c JOIN pg_namespace AS n ON n.oid = c.{'opcnamespace' if catalog == 'pg_opclass' else 'collnamespace'} WHERE c.oid = :oid"
        ),
        {"oid": oid},
    )


__all__ = [
    "CatalogMismatch",
    "DROPPED_INDEX_RATIONALE",
    "EXPECTED_PRODUCTION_EXTENSIONS",
    "JSON_CONTRACTS",
    "MANIFEST_PATH",
    "REPORT_PATH",
    "TEST_EXPECTED_SHARED_TABLES",
    "TABLE_AUTHORITIES",
    "TIMESTAMP_BEHAVIORS",
    "capture_postgres_catalog",
    "compare_catalog",
    "load_manifest",
    "render_report",
    "with_unexpected_object",
    "write_manifest_and_report",
]
