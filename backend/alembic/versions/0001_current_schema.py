"""establish current schema baseline

Revision ID: 0001_current_schema
Revises:
Create Date: 2026-08-24 13:45:17.053590
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from pgvector.sqlalchemy import Vector

# revision identifiers, used by Alembic.
revision = "0001_current_schema"
down_revision = None
branch_labels = None
depends_on = None


_LLM_PROVIDERS = (
    ("zai", "Z.ai", "zai", "https://api.z.ai/api/paas/v4", "remote"),
    ("openai", "OpenAI", "openai", "https://api.openai.com/v1", "remote"),
    ("openai-compatible", "OpenAI-compatible", "openai_compatible", None, "manual"),
    (
        "openrouter",
        "OpenRouter",
        "openrouter",
        "https://openrouter.ai/api/v1",
        "remote",
    ),
    ("opencode", "OpenCode Zen", "openai_compatible", None, "remote"),
    ("anthropic", "Anthropic", "anthropic", "https://api.anthropic.com/v1", "remote"),
    (
        "deepseek",
        "DeepSeek",
        "openai_compatible",
        "https://api.deepseek.com",
        "remote",
    ),
    ("xai", "xAI", "openai_compatible", "https://api.x.ai/v1", "remote"),
    (
        "groq",
        "Groq",
        "openai_compatible",
        "https://api.groq.com/openai/v1",
        "remote",
    ),
    (
        "mistral",
        "Mistral AI",
        "openai_compatible",
        "https://api.mistral.ai/v1",
        "remote",
    ),
    (
        "together_ai",
        "Together AI",
        "openai_compatible",
        "https://api.together.xyz/v1",
        "remote",
    ),
    (
        "cerebras",
        "Cerebras",
        "openai_compatible",
        "https://api.cerebras.ai/v1",
        "remote",
    ),
)
_EXTERNAL_SOURCE_SETTINGS = (
    ("nlab", True),
    ("stacks", True),
    ("arxiv", True),
    ("wikipedia", False),
)


def _require_pg_textsearch_preload(bind: sa.Connection) -> None:
    configured = bind.scalar(
        sa.text("SELECT current_setting('shared_preload_libraries')")
    )
    libraries = {item.strip() for item in str(configured or "").split(",")}
    if "pg_textsearch" not in libraries:
        raise RuntimeError(
            "The baseline requires pg_textsearch in shared_preload_libraries."
        )


def _require_postgresql(bind: sa.Connection) -> None:
    if bind.dialect.name != "postgresql":
        raise RuntimeError("The Math Reader schema baseline requires PostgreSQL.")


def upgrade() -> None:
    bind = op.get_bind()
    _require_postgresql(bind)
    _require_pg_textsearch_preload(bind)
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_textsearch")

    json_type = postgresql.JSONB()
    string_list_type = postgresql.ARRAY(sa.Text())
    embedding_type = Vector(1024)

    op.create_table(
        "documents",
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column(
            "title_origin", sa.String(length=16), server_default="user", nullable=False
        ),
        sa.Column(
            "original_filename", sa.String(length=255, collation="C"), nullable=False
        ),
        sa.Column(
            "media_type",
            sa.String(length=255),
            server_default="application/pdf",
            nullable=False,
        ),
        sa.Column("pipeline_generation_id", sa.Uuid(), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "uploaded",
                "ocr_pending",
                "ocr_ready",
                "statements_pending",
                "statements_ready",
                "indexing_pending",
                "chunks_pending",
                "indexed",
                "failed",
                "statement_failed",
                "indexing_failed",
                name="documentstatus",
                native_enum=False,
                length=32,
            ),
            nullable=False,
        ),
        sa.Column("processing_progress_json", json_type, nullable=True),
        sa.Column("statement_extraction_task_id", sa.String(length=255), nullable=True),
        sa.Column(
            "statement_extraction_lease_expires_at",
            sa.DateTime(timezone=True),
            nullable=True,
        ),
        sa.Column(
            "statement_extraction_config_reference_json", json_type, nullable=True
        ),
        sa.Column(
            "rag_indexing_state",
            sa.Enum(
                "queued",
                "active",
                "completed",
                "interrupted",
                name="ragindexingstate",
                native_enum=False,
            ),
            nullable=True,
        ),
        sa.Column("rag_indexing_run_token", sa.Uuid(), nullable=True),
        sa.Column("rag_embedding_plan_key", sa.String(length=64), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column(
            "statement_extraction_protocol",
            sa.String(length=32),
            nullable=True,
        ),
        sa.CheckConstraint(
            "(statement_extraction_task_id IS NULL) = (statement_extraction_lease_expires_at IS NULL)",
            name="ck_documents_statement_extraction_lease_pair",
        ),
        sa.CheckConstraint(
            "statement_extraction_protocol IN "
            "('chat_completions', 'responses', 'mixed')",
            name="ck_documents_statement_extraction_protocol",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("id", "original_filename", name="uq_documents_id_filename"),
    )
    op.create_index("ix_documents_status", "documents", ["status"], unique=False)
    op.create_index(
        "ix_documents_identity_simple_fts_gin",
        "documents",
        [
            sa.text(
                "to_tsvector('simple', regexp_replace(lower((title || ' ' || original_filename) COLLATE \"default\"), '[^[:alnum:]]+', ' ', 'g'))"
            )
        ],
        postgresql_using="gin",
    )
    op.create_index(
        "ix_documents_filename_lower",
        "documents",
        [sa.text('lower(original_filename COLLATE "default")')],
    )
    op.create_table(
        "document_search_metadata",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("source_revision", sa.Integer(), nullable=False),
        sa.Column("source_generation_id", sa.Uuid(), nullable=False),
        sa.Column("attempt_id", sa.Uuid(), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("extracted_title", sa.String(255), nullable=True),
        sa.Column("key_terms", json_type, nullable=False),
        sa.Column("concepts", json_type, nullable=False),
        sa.Column("provenance", json_type, nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'succeeded', 'failed')",
            name="ck_document_search_metadata_status",
        ),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("document_id"),
    )
    op.create_index(
        "ix_document_search_metadata_simple_fts_gin",
        "document_search_metadata",
        [
            sa.text(
                "to_tsvector('simple', regexp_replace(lower(coalesce(extracted_title, '') || ' ' || key_terms::text || ' ' || concepts::text), '[^[:alnum:]]+', ' ', 'g'))"
            )
        ],
        postgresql_using="gin",
    )

    op.create_table(
        "external_source_documents",
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("source_key", sa.String(length=1024), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("normalized_title", sa.Text(), nullable=False),
        sa.Column("canonical_url", sa.Text(), nullable=False),
        sa.Column("markdown", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("index_fingerprint", sa.String(length=256), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.CheckConstraint(
            "source IN ('nlab', 'stacks', 'wikipedia')",
            name="ck_external_source_documents_source",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "source", "source_key", name="uq_external_source_document_key"
        ),
    )
    op.create_index(
        "ix_external_source_documents_source_normalized_title",
        "external_source_documents",
        ["source", "normalized_title"],
        unique=False,
    )
    op.create_index(
        "uq_external_source_nlab_canonical_url",
        "external_source_documents",
        ["canonical_url"],
        unique=True,
        postgresql_where=sa.text("source = 'nlab'"),
    )
    op.create_table(
        "arxiv_read_snapshots",
        sa.Column("versioned_arxiv_id", sa.String(length=72), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("markdown", sa.Text(), nullable=False),
        sa.Column("renderer", sa.String(length=16), nullable=False),
        sa.Column("converter_fingerprint", sa.String(length=128), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_read_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "last_read_at >= fetched_at",
            name="ck_arxiv_read_snapshots_read_after_fetch",
        ),
        sa.CheckConstraint(
            "renderer IN ('official', 'ar5iv')",
            name="ck_arxiv_read_snapshots_renderer",
        ),
        sa.PrimaryKeyConstraint("versioned_arxiv_id"),
    )
    op.create_index(
        "ix_arxiv_read_snapshots_last_read_at",
        "arxiv_read_snapshots",
        ["last_read_at"],
        unique=False,
    )
    op.create_table(
        "external_source_projection_generations",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("generation", sa.BigInteger(), nullable=False),
        sa.CheckConstraint(
            "id = 1", name="ck_external_source_projection_generation_id"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "external_source_projection_stale",
        sa.Column("owner_source", sa.String(length=32), nullable=False),
        sa.Column("owner_source_key", sa.String(length=1024), nullable=False),
        sa.Column("generation", sa.BigInteger(), nullable=False),
        sa.PrimaryKeyConstraint("owner_source", "owner_source_key"),
    )
    op.create_table(
        "external_source_settings",
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("preference_version", sa.Integer(), nullable=False),
        sa.CheckConstraint(
            "source IN ('nlab', 'stacks', 'arxiv', 'wikipedia')",
            name="ck_external_source_settings_source",
        ),
        sa.CheckConstraint(
            "preference_version >= 1", name="ck_external_source_settings_version"
        ),
        sa.PrimaryKeyConstraint("source"),
    )
    op.create_table(
        "external_source_sync_states",
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("upstream_commit", sa.String(length=256), nullable=True),
        sa.Column("completed_index_fingerprint", sa.String(length=256), nullable=True),
        sa.Column("reconciliation_incomplete", sa.Boolean(), nullable=False),
        sa.Column("next_run_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("lease_token", sa.Uuid(), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_error_code", sa.String(length=64), nullable=True),
        sa.Column(
            "last_successful_check_at", sa.DateTime(timezone=True), nullable=True
        ),
        sa.Column("last_attempt_started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ownership_kind", sa.String(length=16), nullable=True),
        sa.Column("admission_preference_version", sa.Integer(), nullable=True),
        sa.CheckConstraint(
            "ownership_kind IS NULL OR ownership_kind IN ('queued', 'running')",
            name="ck_external_source_sync_states_ownership_kind",
        ),
        sa.CheckConstraint(
            "source IN ('nlab', 'stacks', 'wikipedia')",
            name="ck_external_source_sync_states_source",
        ),
        sa.CheckConstraint(
            "(lease_token IS NULL) = (lease_expires_at IS NULL)",
            name="ck_external_source_sync_states_lease_pair",
        ),
        sa.PrimaryKeyConstraint("source"),
    )
    op.create_table(
        "llm_providers",
        sa.Column("slug", sa.String(length=64), nullable=False),
        sa.Column("display_name", sa.String(length=128), nullable=False),
        sa.Column("adapter_family", sa.String(length=64), nullable=False),
        sa.Column("default_base_url", sa.String(length=2048), nullable=True),
        sa.Column("discovery_capability", sa.String(length=32), nullable=False),
        sa.PrimaryKeyConstraint("slug"),
    )
    op.create_table(
        "llm_task_selections",
        sa.Column("task_kind", sa.String(length=64), nullable=False),
        sa.Column("provider_slug", sa.String(length=64), nullable=False),
        sa.Column("remote_model_id", sa.String(length=512), nullable=False),
        sa.Column("reasoning_effort", sa.String(length=32), nullable=True),
        sa.CheckConstraint(
            "reasoning_effort IS NULL OR reasoning_effort IN ('default', 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')",
            name="ck_llm_task_selections_reasoning_effort",
        ),
        sa.CheckConstraint(
            "task_kind IN ('agent_chat', 'statement_extraction', "
            "'subagent_default', 'title_generation')",
            name="ck_llm_task_selections_task_kind",
        ),
        sa.PrimaryKeyConstraint("task_kind"),
    )
    op.create_table(
        "llm_model_context_preferences",
        sa.Column("provider_slug", sa.String(length=64), nullable=False),
        sa.Column("remote_model_id", sa.String(length=512), nullable=False),
        sa.Column("context_limit_tokens", sa.Integer(), nullable=True),
        sa.Column("compaction_threshold_tokens_override", sa.Integer(), nullable=True),
        sa.CheckConstraint(
            "context_limit_tokens IS NULL OR "
            "(context_limit_tokens >= 2 AND context_limit_tokens <= 2147483647)",
            name="ck_llm_model_context_preferences_limit",
        ),
        sa.CheckConstraint(
            "compaction_threshold_tokens_override IS NULL OR "
            "(context_limit_tokens IS NOT NULL AND "
            "compaction_threshold_tokens_override >= 1 AND "
            "compaction_threshold_tokens_override <= context_limit_tokens)",
            name="ck_llm_model_context_preferences_override",
        ),
        sa.ForeignKeyConstraint(
            ["provider_slug"], ["llm_providers.slug"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("provider_slug", "remote_model_id"),
    )
    op.create_table(
        "projects",
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name", name="uq_project_name"),
    )
    op.create_table(
        "project_markdown_artifacts",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("filename", sa.String(length=255, collation="C"), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column(
            "citation_provenance",
            postgresql.JSONB(),
            server_default=sa.text('\'{"version": 1, "sources": []}\'::jsonb'),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "char_length(filename) > 3 AND right(filename, 3) = '.md' "
            "AND position('/' in filename) = 0 "
            "AND position(chr(92) in filename) = 0 "
            "AND filename !~ '[[:cntrl:]]'",
            name="ck_project_markdown_artifacts_flat_filename",
        ),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "project_id", "filename", name="uq_project_markdown_artifacts_filename"
        ),
    )
    op.create_index(
        "ix_project_markdown_artifacts_project_id_id",
        "project_markdown_artifacts",
        ["project_id", "id"],
        unique=False,
    )
    op.create_table(
        "arxiv_document_sources",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("arxiv_id", sa.String(length=72), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("document_id"),
    )
    op.create_table(
        "chat_threads",
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column(
            "canonical_revision", sa.Integer(), server_default="0", nullable=False
        ),
        sa.Column(
            "stable_anchor_initialized",
            sa.Boolean(),
            server_default="false",
            nullable=False,
        ),
        sa.Column("metadata_json", json_type, nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.CheckConstraint("trim(title) <> ''", name="ck_chat_threads_title_not_blank"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_chat_threads_project_id", "chat_threads", ["project_id"], unique=False
    )
    op.create_table(
        "document_alignment_pages",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("page_index", sa.Integer(), nullable=False),
        sa.Column("alignment_version", sa.Integer(), nullable=False),
        sa.Column("pipeline_generation_id", sa.Uuid(), nullable=False),
        sa.Column("ocr_revision", sa.Integer(), nullable=False),
        sa.Column("alignment_build_id", sa.Uuid(), nullable=False),
        sa.Column("alignment_json", json_type, nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("document_id", "page_index"),
    )
    op.create_table(
        "document_artifacts",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("source_pdf", sa.LargeBinary(), nullable=True),
        sa.Column("annotations_json", json_type, nullable=False),
        sa.Column("ocr_markdown", sa.Text(), nullable=True),
        sa.Column("ocr_raw_result", sa.Text(), nullable=True),
        sa.Column(
            "ocr_blocks_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column(
            "pdf_line_index_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
        ),
        sa.Column("pdf_line_index_version", sa.Integer(), nullable=True),
        sa.Column("ocr_revision", sa.Integer(), nullable=False),
        sa.Column("annotation_revision", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("document_id"),
    )
    op.create_table(
        "document_chunks",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_id", sa.String(length=255), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("search_text", sa.Text(), nullable=False),
        sa.Column("markdown_start_offset", sa.Integer(), nullable=False),
        sa.Column("markdown_end_offset", sa.Integer(), nullable=False),
        sa.Column("statement_part_memberships_json", json_type, nullable=False),
        sa.Column("embedding", embedding_type, nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.CheckConstraint(
            "markdown_start_offset >= 0 AND markdown_start_offset < markdown_end_offset",
            name="ck_document_chunks_markdown_offsets",
        ),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("document_id", "chunk_id", name="uq_document_chunk_id"),
    )
    op.create_index(
        "ix_document_chunks_embedding_hnsw_ip",
        "document_chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_ip_ops"},
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_where=sa.text("embedding IS NOT NULL"),
    )
    op.create_index(
        "ix_document_chunks_search_text_english_bm25",
        "document_chunks",
        ["search_text"],
        unique=False,
        postgresql_using="bm25",
        postgresql_with={"text_config": "'english'"},
    )
    op.create_table(
        "document_statement_extraction_parts",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("pipeline_generation_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_id", sa.String(length=64), nullable=False),
        sa.Column("input_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("normalized_result_json", json_type, nullable=True),
        sa.Column("raw_responses", sa.Text(), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("document_id", "pipeline_generation_id", "chunk_id"),
    )
    op.create_index(
        "ix_document_statement_extraction_parts_expiry",
        "document_statement_extraction_parts",
        ["expires_at"],
        unique=False,
    )
    op.create_table(
        "document_statements",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("statement_index", sa.Integer(), nullable=False),
        sa.Column("statement_type", sa.String(length=64), nullable=False),
        sa.Column("author_label", sa.String(length=255), nullable=True),
        sa.Column("system_number", sa.String(length=255), nullable=False),
        sa.Column("statement_text", sa.Text(), nullable=False),
        sa.Column("proof_text", sa.Text(), nullable=True),
        sa.Column("markdown_start_offset", sa.Integer(), nullable=False),
        sa.Column("markdown_end_offset", sa.Integer(), nullable=False),
        sa.Column("proof_markdown_start_offset", sa.Integer(), nullable=True),
        sa.Column("proof_markdown_end_offset", sa.Integer(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.CheckConstraint(
            "((proof_text IS NULL AND proof_markdown_start_offset IS NULL AND proof_markdown_end_offset IS NULL) OR (proof_text IS NOT NULL AND proof_markdown_start_offset IS NOT NULL AND proof_markdown_end_offset IS NOT NULL AND proof_markdown_start_offset >= 0 AND proof_markdown_start_offset < proof_markdown_end_offset))",
            name="ck_doc_statements_proof_markdown_offsets",
        ),
        sa.CheckConstraint(
            "length(trim(statement_type)) > 0",
            name="ck_document_statements_statement_type_nonempty",
        ),
        sa.CheckConstraint(
            "length(trim(system_number)) > 0",
            name="ck_document_statements_system_number_nonempty",
        ),
        sa.CheckConstraint(
            "markdown_start_offset >= 0 AND markdown_start_offset < markdown_end_offset",
            name="ck_doc_statements_markdown_offsets",
        ),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id",
            "statement_index",
            name="uq_document_statements_document_statement_index",
        ),
    )
    op.create_index(
        "ix_document_statements_markdown_offsets",
        "document_statements",
        ["document_id", "markdown_start_offset", "markdown_end_offset"],
        unique=False,
    )
    op.create_table(
        "document_tex_source_checkpoints",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("pipeline_generation_id", sa.Uuid(), nullable=False),
        sa.Column("source_archive", sa.LargeBinary(), nullable=False),
        sa.Column("source_magic_type", sa.String(length=32), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("document_id", "pipeline_generation_id"),
    )
    op.create_index(
        "ix_document_tex_source_checkpoints_expiry",
        "document_tex_source_checkpoints",
        ["expires_at"],
        unique=False,
    )
    op.create_table(
        "external_source_catalog_identities",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("target_source", sa.String(length=32), nullable=False),
        sa.Column("lookup_kind", sa.String(length=16), nullable=False),
        sa.Column("lookup_identity", sa.Text(), nullable=False),
        sa.Column("lookup_hash", sa.String(length=64), nullable=False),
        sa.Column("scope_source_key", sa.String(length=1024), nullable=False),
        sa.Column("target_source_key", sa.String(length=1024), nullable=False),
        sa.Column("target_title", sa.Text(), nullable=False),
        sa.Column("target_section_key", sa.String(length=1024), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id",
            "target_source",
            "lookup_kind",
            "scope_source_key",
            "lookup_hash",
            "target_source_key",
            "target_section_key",
            name="uq_external_source_catalog_identity",
        ),
    )
    op.create_index(
        "ix_external_source_catalog_identity_lookup",
        "external_source_catalog_identities",
        ["target_source", "lookup_kind", "scope_source_key", "lookup_hash"],
        unique=False,
    )
    op.create_table(
        "external_source_nlab_aliases",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("alias", sa.Text(), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id", "alias", name="uq_external_source_nlab_alias"
        ),
    )
    op.create_index(
        "ix_external_source_nlab_aliases_alias",
        "external_source_nlab_aliases",
        ["alias"],
        unique=False,
    )
    op.create_table(
        "external_source_reference_edges",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("target_source", sa.String(length=32), nullable=False),
        sa.Column("target_source_key", sa.String(length=1024), nullable=False),
        sa.Column("target_section_key", sa.String(length=1024), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_external_source_reference_edges_document",
        "external_source_reference_edges",
        ["document_id"],
        unique=False,
    )
    op.create_index(
        "ix_external_source_reference_edges_target",
        "external_source_reference_edges",
        ["target_source", "target_source_key"],
        unique=False,
    )
    op.create_index(
        "uq_external_source_reference_edge_page",
        "external_source_reference_edges",
        ["document_id", "target_source", "target_source_key"],
        unique=True,
        postgresql_where=sa.text("target_section_key IS NULL"),
    )
    op.create_index(
        "uq_external_source_reference_edge_section",
        "external_source_reference_edges",
        ["document_id", "target_source", "target_source_key", "target_section_key"],
        unique=True,
        postgresql_where=sa.text("target_section_key IS NOT NULL"),
    )
    op.create_table(
        "external_source_resolution_dependencies",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("target_source", sa.String(length=32), nullable=False),
        sa.Column("lookup_kind", sa.String(length=16), nullable=False),
        sa.Column("lookup_identity", sa.Text(), nullable=False),
        sa.Column("lookup_hash", sa.String(length=64), nullable=False),
        sa.Column("scope_source_key", sa.String(length=1024), nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id",
            "target_source",
            "lookup_kind",
            "scope_source_key",
            "lookup_hash",
            name="uq_external_source_resolution_dependency",
        ),
    )
    op.create_index(
        "ix_external_source_resolution_dependency_lookup",
        "external_source_resolution_dependencies",
        ["target_source", "lookup_kind", "scope_source_key", "lookup_hash"],
        unique=False,
    )
    op.create_table(
        "external_source_search_chunks",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_key", sa.String(length=1024), nullable=False),
        sa.Column("represented_section_keys", string_list_type, nullable=False),
        sa.Column("kind", sa.String(length=64), nullable=False),
        sa.Column("heading_path", string_list_type, nullable=False),
        sa.Column("model_text", sa.Text(), nullable=False),
        sa.Column("display_markdown", sa.Text(), nullable=False),
        sa.Column("search_text", sa.Text(), nullable=False),
        sa.Column("start_offset", sa.Integer(), nullable=False),
        sa.Column("end_offset", sa.Integer(), nullable=False),
        sa.Column("embedding", embedding_type, nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.CheckConstraint(
            "start_offset >= 0 AND end_offset > start_offset",
            name="ck_external_source_chunks_offsets",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id", "chunk_key", name="uq_external_source_chunk_key"
        ),
    )
    op.create_index(
        "ix_external_source_chunks_embedding_hnsw",
        "external_source_search_chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_ip_ops"},
    )
    op.create_index(
        "ix_external_source_chunks_search_text_english_bm25",
        "external_source_search_chunks",
        ["search_text"],
        unique=False,
        postgresql_using="bm25",
        postgresql_with={"text_config": "'english'"},
    )
    op.create_table(
        "external_source_sections",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("section_key", sa.String(length=1024), nullable=False),
        sa.Column("kind", sa.String(length=64), nullable=False),
        sa.Column("title", sa.Text(), nullable=True),
        sa.Column("heading_path", string_list_type, nullable=False),
        sa.Column("parent_key", sa.String(length=1024), nullable=True),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("start_offset", sa.Integer(), nullable=False),
        sa.Column("end_offset", sa.Integer(), nullable=False),
        sa.Column("tag", sa.String(length=32), nullable=True),
        sa.Column("label", sa.Text(), nullable=True),
        sa.Column("linked_section_keys", string_list_type, nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.CheckConstraint(
            "start_offset >= 0 AND end_offset >= start_offset",
            name="ck_external_source_sections_offsets",
        ),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id", "section_key", name="uq_external_source_section_key"
        ),
    )
    op.create_index(
        "ix_external_source_sections_tag_document",
        "external_source_sections",
        ["tag", "document_id"],
        unique=False,
    )
    op.create_table(
        "llm_provider_connections",
        sa.Column("provider_slug", sa.String(length=64), nullable=False),
        sa.Column("base_url_override", sa.String(length=2048), nullable=True),
        sa.Column("api_key_ciphertext", sa.Text(), nullable=False),
        sa.Column("enabled", sa.Boolean(), server_default="true", nullable=False),
        sa.Column("discovery_overlay_json", json_type, nullable=True),
        sa.ForeignKeyConstraint(
            ["provider_slug"], ["llm_providers.slug"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("provider_slug"),
    )
    op.create_table(
        "llm_provider_models",
        sa.Column("provider_slug", sa.String(length=64), nullable=False),
        sa.Column("remote_model_id", sa.String(length=512), nullable=False),
        sa.Column("display_name", sa.String(length=512), nullable=False),
        sa.Column("capability_hints", json_type, nullable=False),
        sa.Column("discovery_source", sa.String(length=32), nullable=False),
        sa.Column(
            "api_protocol",
            sa.String(length=32),
            server_default=sa.text("'chat_completions'"),
            nullable=False,
        ),
        sa.Column(
            "enabled",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "api_protocol IN ('chat_completions', 'responses')",
            name="ck_llm_provider_models_api_protocol",
        ),
        sa.ForeignKeyConstraint(
            ["provider_slug"], ["llm_providers.slug"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("provider_slug", "remote_model_id"),
    )
    op.create_table(
        "project_documents",
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column(
            "original_filename", sa.String(length=255, collation="C"), nullable=False
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("CURRENT_TIMESTAMP"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["document_id", "original_filename"],
            ["documents.id", "documents.original_filename"],
            name="fk_project_documents_document_filename",
            ondelete="CASCADE",
            onupdate="CASCADE",
        ),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("project_id", "document_id"),
        sa.UniqueConstraint(
            "project_id", "original_filename", name="uq_project_documents_filename"
        ),
    )
    op.create_table(
        "chat_messages",
        sa.Column("thread_id", sa.Uuid(), nullable=False),
        sa.Column(
            "role",
            sa.Enum(
                "human", "ai", name="chatmessagerole", native_enum=False, length=16
            ),
            nullable=False,
        ),
        sa.Column("canonical_index", sa.Integer(), server_default="0", nullable=False),
        sa.Column("metadata_json", json_type, nullable=True),
        sa.Column("input_checkpoint_id", sa.String(length=128), nullable=True),
        sa.Column("turn_id", sa.Uuid(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("parts_json", json_type, nullable=False),
        sa.Column("search_text", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["thread_id"], ["chat_threads.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_chat_messages_thread_id", "chat_messages", ["thread_id"], unique=False
    )
    op.create_index(
        "ix_chat_messages_turn_id", "chat_messages", ["turn_id"], unique=False
    )
    op.create_index(
        "ix_chat_messages_search_text_simple_fts_gin",
        "chat_messages",
        [sa.text("to_tsvector('simple'::regconfig, search_text)")],
        unique=False,
        postgresql_using="gin",
    )
    op.create_table(
        "arxiv_read_snapshot_chat_references",
        sa.Column("message_id", sa.Uuid(), nullable=False),
        sa.Column("versioned_arxiv_id", sa.String(length=72), nullable=False),
        sa.ForeignKeyConstraint(
            ["message_id"], ["chat_messages.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["versioned_arxiv_id"],
            ["arxiv_read_snapshots.versioned_arxiv_id"],
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("message_id", "versioned_arxiv_id"),
    )
    op.create_index(
        "ix_arxiv_read_snapshot_chat_references_snapshot",
        "arxiv_read_snapshot_chat_references",
        ["versioned_arxiv_id"],
        unique=False,
    )
    op.create_table(
        "chat_thread_creation_requests",
        sa.Column("project_id", sa.Uuid(), nullable=False),
        sa.Column("idempotency_key_digest", sa.String(length=64), nullable=False),
        sa.Column("payload_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("thread_id", sa.Uuid(), nullable=True),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["thread_id"], ["chat_threads.id"], ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "project_id",
            "idempotency_key_digest",
            name="uq_chat_thread_creation_requests_project_key",
        ),
    )
    op.create_index(
        "ix_chat_thread_creation_requests_thread_id",
        "chat_thread_creation_requests",
        ["thread_id"],
        unique=False,
    )
    op.create_table(
        "document_statement_edges",
        sa.Column("source_statement_id", sa.Uuid(), nullable=False),
        sa.Column("target_statement_id", sa.Uuid(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.CheckConstraint(
            "ordinal >= 0", name="ck_document_statement_edges_ordinal_nonnegative"
        ),
        sa.ForeignKeyConstraint(
            ["source_statement_id"], ["document_statements.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["target_statement_id"], ["document_statements.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("source_statement_id", "target_statement_id"),
        sa.UniqueConstraint(
            "source_statement_id",
            "ordinal",
            name="uq_document_statement_edges_source_ordinal",
        ),
    )
    op.create_index(
        "ix_document_statement_edges_target",
        "document_statement_edges",
        ["target_statement_id"],
        unique=False,
    )
    op.create_table(
        "document_statement_labels",
        sa.Column("document_statement_id", sa.Uuid(), nullable=False),
        sa.Column("label_kind", sa.String(length=32), nullable=False),
        sa.Column("normalized_type", sa.String(length=64), nullable=False),
        sa.Column("normalized_label", sa.String(length=255), nullable=False),
        sa.ForeignKeyConstraint(
            ["document_statement_id"], ["document_statements.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint(
            "document_statement_id", "label_kind", "normalized_type", "normalized_label"
        ),
    )
    op.create_index(
        "ix_document_statement_labels_lookup",
        "document_statement_labels",
        ["normalized_type", "normalized_label"],
        unique=False,
    )
    op.create_table(
        "document_chat_anchors",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("thread_id", sa.Uuid(), nullable=False),
        sa.Column("message_id", sa.Uuid(), nullable=True),
        sa.Column("selection_index", sa.Integer(), nullable=True),
        sa.Column(
            "source",
            sa.Enum(
                "manual",
                "submitted_selection",
                "thread_anchor",
                name="documentchatanchorsource",
                native_enum=False,
                length=32,
            ),
            nullable=False,
        ),
        sa.Column("selected_text", sa.Text(), nullable=True),
        sa.Column("pages_json", json_type, nullable=False),
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.CheckConstraint(
            "source != 'manual' OR selection_index IS NULL",
            name="ck_document_chat_anchors_manual_selection_index_null",
        ),
        sa.CheckConstraint(
            "source != 'submitted_selection' OR (message_id IS NOT NULL AND selection_index IS NOT NULL)",
            name="ck_document_chat_anchors_linked_submitted_selection_index",
        ),
        sa.CheckConstraint(
            "source != 'thread_anchor' OR selection_index IS NULL",
            name="ck_document_chat_anchors_thread_anchor_selection_index_null",
        ),
        sa.CheckConstraint(
            "selection_index IS NULL OR selection_index >= 0",
            name="ck_document_chat_anchors_selection_index_nonnegative",
        ),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["message_id"], ["chat_messages.id"], ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(["thread_id"], ["chat_threads.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_document_chat_anchors_document_id",
        "document_chat_anchors",
        ["document_id"],
        unique=False,
    )
    op.create_index(
        "ix_document_chat_anchors_document_thread_anchor",
        "document_chat_anchors",
        ["document_id", "id"],
        unique=False,
        postgresql_where=sa.text("source = 'thread_anchor'"),
    )
    op.create_index(
        "ix_document_chat_anchors_thread_document_submitted",
        "document_chat_anchors",
        ["thread_id", "document_id", "id"],
        unique=False,
        postgresql_where=sa.text(
            "source = 'submitted_selection' AND message_id IS NOT NULL"
        ),
    )
    op.create_index(
        "ix_document_chat_anchors_thread_id",
        "document_chat_anchors",
        ["thread_id"],
        unique=False,
    )
    op.create_index(
        "uq_document_chat_anchors_submitted_selection_message_index",
        "document_chat_anchors",
        ["thread_id", "message_id", "selection_index"],
        unique=True,
        postgresql_where=sa.text(
            "source = 'submitted_selection' AND message_id IS NOT NULL"
        ),
    )
    op.create_index(
        "uq_document_chat_anchors_thread_anchor",
        "document_chat_anchors",
        ["thread_id"],
        unique=True,
        postgresql_where=sa.text("source = 'thread_anchor'"),
    )

    providers = sa.table(
        "llm_providers",
        sa.column("slug", sa.String()),
        sa.column("display_name", sa.String()),
        sa.column("adapter_family", sa.String()),
        sa.column("default_base_url", sa.String()),
        sa.column("discovery_capability", sa.String()),
    )
    op.bulk_insert(
        providers,
        [
            {
                "slug": slug,
                "display_name": display_name,
                "adapter_family": adapter_family,
                "default_base_url": default_base_url,
                "discovery_capability": discovery_capability,
            }
            for (
                slug,
                display_name,
                adapter_family,
                default_base_url,
                discovery_capability,
            ) in _LLM_PROVIDERS
        ],
    )
    settings = sa.table(
        "external_source_settings",
        sa.column("source", sa.String()),
        sa.column("enabled", sa.Boolean()),
        sa.column("preference_version", sa.Integer()),
    )
    op.bulk_insert(
        settings,
        [
            {"source": source, "enabled": enabled, "preference_version": 1}
            for source, enabled in _EXTERNAL_SOURCE_SETTINGS
        ],
    )
    op.execute(
        sa.text(
            "INSERT INTO external_source_projection_generations (id, generation) "
            "VALUES (1, 0)"
        )
    )


def downgrade() -> None:
    _require_postgresql(op.get_bind())
    op.drop_index(
        "uq_document_chat_anchors_thread_anchor",
        table_name="document_chat_anchors",
        postgresql_where=sa.text("source = 'thread_anchor'"),
    )
    op.drop_index(
        "uq_document_chat_anchors_submitted_selection_message_index",
        table_name="document_chat_anchors",
        postgresql_where=sa.text(
            "source = 'submitted_selection' AND message_id IS NOT NULL"
        ),
    )
    op.drop_index(
        "ix_document_chat_anchors_thread_id", table_name="document_chat_anchors"
    )
    op.drop_index(
        "ix_document_chat_anchors_thread_document_submitted",
        table_name="document_chat_anchors",
        postgresql_where=sa.text(
            "source = 'submitted_selection' AND message_id IS NOT NULL"
        ),
    )
    op.drop_index(
        "ix_document_chat_anchors_document_thread_anchor",
        table_name="document_chat_anchors",
        postgresql_where=sa.text("source = 'thread_anchor'"),
    )
    op.drop_index(
        "ix_document_chat_anchors_document_id", table_name="document_chat_anchors"
    )
    op.drop_table("document_chat_anchors")
    op.drop_index(
        "ix_document_statement_labels_lookup", table_name="document_statement_labels"
    )
    op.drop_table("document_statement_labels")
    op.drop_index(
        "ix_document_statement_edges_target", table_name="document_statement_edges"
    )
    op.drop_table("document_statement_edges")
    op.drop_index(
        "ix_chat_thread_creation_requests_thread_id",
        table_name="chat_thread_creation_requests",
    )
    op.drop_table("chat_thread_creation_requests")
    op.drop_index(
        "ix_arxiv_read_snapshot_chat_references_snapshot",
        table_name="arxiv_read_snapshot_chat_references",
    )
    op.drop_table("arxiv_read_snapshot_chat_references")
    op.drop_index("ix_chat_messages_turn_id", table_name="chat_messages")
    op.drop_index("ix_chat_messages_thread_id", table_name="chat_messages")
    op.drop_table("chat_messages")
    op.drop_table("project_documents")
    op.drop_table("llm_provider_models")
    op.drop_table("llm_provider_connections")
    op.drop_index(
        "ix_external_source_sections_tag_document",
        table_name="external_source_sections",
    )
    op.drop_table("external_source_sections")
    op.drop_index(
        "ix_external_source_chunks_search_text_english_bm25",
        table_name="external_source_search_chunks",
        postgresql_using="bm25",
        postgresql_with={"text_config": "'english'"},
    )
    op.drop_index(
        "ix_external_source_chunks_embedding_hnsw",
        table_name="external_source_search_chunks",
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_ip_ops"},
    )
    op.drop_table("external_source_search_chunks")
    op.drop_index(
        "ix_external_source_resolution_dependency_lookup",
        table_name="external_source_resolution_dependencies",
    )
    op.drop_table("external_source_resolution_dependencies")
    op.drop_index(
        "uq_external_source_reference_edge_section",
        table_name="external_source_reference_edges",
        postgresql_where=sa.text("target_section_key IS NOT NULL"),
    )
    op.drop_index(
        "uq_external_source_reference_edge_page",
        table_name="external_source_reference_edges",
        postgresql_where=sa.text("target_section_key IS NULL"),
    )
    op.drop_index(
        "ix_external_source_reference_edges_target",
        table_name="external_source_reference_edges",
    )
    op.drop_index(
        "ix_external_source_reference_edges_document",
        table_name="external_source_reference_edges",
    )
    op.drop_table("external_source_reference_edges")
    op.drop_index(
        "ix_external_source_nlab_aliases_alias",
        table_name="external_source_nlab_aliases",
    )
    op.drop_table("external_source_nlab_aliases")
    op.drop_index(
        "ix_external_source_catalog_identity_lookup",
        table_name="external_source_catalog_identities",
    )
    op.drop_table("external_source_catalog_identities")
    op.drop_index(
        "ix_document_tex_source_checkpoints_expiry",
        table_name="document_tex_source_checkpoints",
    )
    op.drop_table("document_tex_source_checkpoints")
    op.drop_index(
        "ix_document_statements_markdown_offsets", table_name="document_statements"
    )
    op.drop_table("document_statements")
    op.drop_index(
        "ix_document_statement_extraction_parts_expiry",
        table_name="document_statement_extraction_parts",
    )
    op.drop_table("document_statement_extraction_parts")
    op.drop_index(
        "ix_document_chunks_search_text_english_bm25",
        table_name="document_chunks",
        postgresql_using="bm25",
        postgresql_with={"text_config": "'english'"},
    )
    op.drop_index(
        "ix_document_chunks_embedding_hnsw_ip",
        table_name="document_chunks",
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_ip_ops"},
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_where=sa.text("embedding IS NOT NULL"),
    )
    op.drop_table("document_chunks")
    op.drop_table("document_artifacts")
    op.drop_table("document_alignment_pages")
    op.drop_index("ix_chat_threads_project_id", table_name="chat_threads")
    op.drop_table("chat_threads")
    op.drop_table("arxiv_document_sources")
    op.drop_index(
        "ix_project_markdown_artifacts_project_id_id",
        table_name="project_markdown_artifacts",
    )
    op.drop_table("project_markdown_artifacts")
    op.drop_table("projects")
    op.drop_table("llm_model_context_preferences")
    op.drop_table("llm_task_selections")
    op.drop_table("llm_providers")
    op.drop_table("external_source_sync_states")
    op.drop_table("external_source_settings")
    op.drop_table("external_source_projection_stale")
    op.drop_table("external_source_projection_generations")
    op.drop_index(
        "ix_external_source_documents_source_normalized_title",
        table_name="external_source_documents",
    )
    op.drop_index(
        "uq_external_source_nlab_canonical_url",
        table_name="external_source_documents",
    )
    op.drop_table("external_source_documents")
    op.drop_index(
        "ix_arxiv_read_snapshots_last_read_at",
        table_name="arxiv_read_snapshots",
    )
    op.drop_table("arxiv_read_snapshots")
    op.drop_index("ix_documents_status", table_name="documents")
    op.drop_table("document_search_metadata")
    op.drop_table("documents")
    op.execute("DROP EXTENSION IF EXISTS pg_textsearch")
    op.execute("DROP EXTENSION IF EXISTS vector")
