"""compact external-source persistence to the current searchable snapshot

Revision ID: 0084_external_source_snapshot
Revises: 0083_compact_alignment
"""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from uuid import uuid4

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0084_external_source_snapshot"
down_revision = "0083_compact_alignment"
branch_labels = None
depends_on = None

BM25_INDEX_NAME = "ix_external_source_chunks_search_text_english_bm25"
HNSW_INDEX_NAME = "ix_external_source_chunks_embedding_hnsw"
CURRENT_PARSER_VERSION = "external-source-parser-v1"
CURRENT_CHUNKER_VERSION = "external-source-chunker-v1"
LOCAL_SOURCES = {"nlab", "stacks", "wikipedia"}


def _string_list_type(dialect_name: str) -> sa.types.TypeEngine[object]:
    return postgresql.ARRAY(sa.Text()) if dialect_name == "postgresql" else sa.JSON()


def _json_type(dialect_name: str) -> sa.types.TypeEngine[object]:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def upgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name
    documents = sa.table(
        "external_source_documents",
        sa.column("id", sa.Uuid()),
        sa.column("source", sa.String()),
        sa.column("markdown", sa.Text()),
        sa.column("content_hash", sa.String()),
        sa.column("parser_version", sa.String()),
        sa.column("chunker_version", sa.String()),
        sa.column("embedding_fingerprint", sa.String()),
    )
    sections = sa.table(
        "external_source_sections",
        sa.column("document_id", sa.Uuid()),
        sa.column("start_offset", sa.Integer()),
        sa.column("end_offset", sa.Integer()),
        sa.column("content", sa.Text()),
    )
    chunks = sa.table(
        "external_source_search_chunks",
        sa.column("document_id", sa.Uuid()),
        sa.column("start_offset", sa.Integer()),
        sa.column("end_offset", sa.Integer()),
        sa.column("canonical_text", sa.Text()),
        sa.column("references_json", _json_type(dialect_name)),
    )
    occurrences = sa.table(
        "external_source_link_occurrences",
        sa.column("document_id", sa.Uuid()),
        sa.column("relation", sa.String()),
        sa.column("raw_target", sa.Text()),
        sa.column("resolution_status", sa.String()),
        sa.column("target_source", sa.String()),
        sa.column("target_source_key", sa.String()),
        sa.column("target_section_key", sa.String()),
    )

    document_rows = {
        row.id: row
        for row in bind.execute(
            sa.select(
                documents.c.id,
                documents.c.source,
                documents.c.markdown,
                documents.c.content_hash,
                documents.c.parser_version,
                documents.c.chunker_version,
                documents.c.embedding_fingerprint,
            )
        )
    }
    unsafe_ids: set[object] = set()
    for row in bind.execute(sa.select(sections)):
        document = document_rows.get(row.document_id)
        if document is None or not _valid_slice(
            document.markdown,
            row.start_offset,
            row.end_offset,
            row.content,
            allow_empty=True,
        ):
            unsafe_ids.add(row.document_id)
    chunk_rows = list(bind.execute(sa.select(chunks)))
    for row in chunk_rows:
        document = document_rows.get(row.document_id)
        if document is None or not _valid_slice(
            document.markdown,
            row.start_offset,
            row.end_offset,
            row.canonical_text,
            allow_empty=False,
        ):
            unsafe_ids.add(row.document_id)
    for document_id, row in document_rows.items():
        if (
            not isinstance(row.content_hash, str)
            or len(row.content_hash) != 64
            or row.parser_version != CURRENT_PARSER_VERSION
            or row.chunker_version != CURRENT_CHUNKER_VERSION
            or not isinstance(row.embedding_fingerprint, str)
            or row.embedding_fingerprint == "pending-backfill"
        ):
            unsafe_ids.add(document_id)

    occurrence_rows = list(bind.execute(sa.select(occurrences)))
    occurrence_edges: dict[object, set[tuple[str, str, str | None]]] = defaultdict(set)
    chunk_edges: dict[object, set[tuple[str, str, str | None]]] = defaultdict(set)
    aliases_by_document: dict[object, set[str]] = defaultdict(set)
    for row in occurrence_rows:
        if row.relation == "redirect_alias":
            document = document_rows.get(row.document_id)
            alias = _nlab_alias_identity(
                document.source if document is not None else None,
                row.raw_target,
            )
            if alias is not None:
                aliases_by_document[row.document_id].add(alias)
            else:
                unsafe_ids.add(row.document_id)
        if row.relation not in {"reference", "include"}:
            continue
        if row.resolution_status != "resolved":
            continue
        identity = _compact_reference_identity(
            row.target_source,
            row.target_source_key,
            row.target_section_key,
        )
        if identity is None:
            unsafe_ids.add(row.document_id)
        else:
            occurrence_edges[row.document_id].add(identity)
    for row in chunk_rows:
        try:
            chunk_edges[row.document_id].update(
                _legacy_chunk_reference_identities(row.references_json)
            )
        except ValueError:
            unsafe_ids.add(row.document_id)
    for document_id in document_rows:
        if not _reference_authorities_match(
            occurrence_edges[document_id], chunk_edges[document_id]
        ):
            unsafe_ids.add(document_id)
    compact_edges_by_document = {
        document_id: occurrence_edges[document_id] | chunk_edges[document_id]
        for document_id in document_rows
    }

    # A legacy embedding fingerprint cannot prove that parser and chunker output
    # are current. Preserve the validated snapshot, but force every surviving
    # source through one full synchronization with the new all-output fingerprint.
    resync_sources = {row.source for row in document_rows.values()}

    if unsafe_ids:
        unsafe_sources = {
            document_rows[document_id].source
            for document_id in unsafe_ids
            if document_id in document_rows
        }
        for table in (occurrences, chunks, sections):
            bind.execute(table.delete().where(table.c.document_id.in_(unsafe_ids)))
        bind.execute(documents.delete().where(documents.c.id.in_(unsafe_ids)))
        resync_sources.update(unsafe_sources)

    if resync_sources:
        states = sa.table(
            "external_source_sync_states",
            sa.column("source", sa.String()),
            sa.column("upstream_commit", sa.String()),
            sa.column("next_run_at", sa.DateTime(timezone=True)),
            sa.column("status", sa.String()),
        )
        existing_sources = set(
            bind.execute(
                sa.select(states.c.source).where(states.c.source.in_(resync_sources))
            ).scalars()
        )
        for source in sorted(resync_sources - existing_sources):
            bind.execute(
                states.insert().values(
                    source=source,
                    upstream_commit=None,
                    next_run_at=sa.func.current_timestamp(),
                    status="idle",
                )
            )
        bind.execute(
            states.update()
            .where(states.c.source.in_(resync_sources))
            .values(upstream_commit=None, next_run_at=sa.func.current_timestamp())
        )

    op.create_table(
        "external_source_reference_edges",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("target_source", sa.String(32), nullable=False),
        sa.Column("target_source_key", sa.String(1024), nullable=False),
        sa.Column("target_section_key", sa.String(1024), nullable=True),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    for name, columns, predicate in (
        (
            "uq_external_source_reference_edge_page",
            ["document_id", "target_source", "target_source_key"],
            "target_section_key IS NULL",
        ),
        (
            "uq_external_source_reference_edge_section",
            [
                "document_id",
                "target_source",
                "target_source_key",
                "target_section_key",
            ],
            "target_section_key IS NOT NULL",
        ),
    ):
        op.create_index(
            name,
            "external_source_reference_edges",
            columns,
            unique=True,
            postgresql_where=sa.text(predicate),
            sqlite_where=sa.text(predicate),
        )
    op.create_index(
        "ix_external_source_reference_edges_document",
        "external_source_reference_edges",
        ["document_id"],
    )
    op.create_index(
        "ix_external_source_reference_edges_target",
        "external_source_reference_edges",
        ["target_source", "target_source_key"],
    )
    op.create_table(
        "external_source_nlab_aliases",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("alias", sa.Text(), nullable=False),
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
    )
    op.create_index(
        "ix_external_source_nlab_aliases_document",
        "external_source_nlab_aliases",
        ["document_id"],
    )

    edges = sa.table(
        "external_source_reference_edges",
        sa.column("id", sa.Uuid()),
        sa.column("document_id", sa.Uuid()),
        sa.column("target_source", sa.String()),
        sa.column("target_source_key", sa.String()),
        sa.column("target_section_key", sa.String()),
    )
    aliases = sa.table(
        "external_source_nlab_aliases",
        sa.column("id", sa.Uuid()),
        sa.column("document_id", sa.Uuid()),
        sa.column("alias", sa.Text()),
    )
    for document_id, identities in compact_edges_by_document.items():
        if document_id in unsafe_ids:
            continue
        for target_source, target_source_key, target_section_key in sorted(
            identities, key=lambda item: (item[0], item[1], item[2] or "")
        ):
            bind.execute(
                edges.insert().values(
                    id=uuid4(),
                    document_id=document_id,
                    target_source=target_source,
                    target_source_key=target_source_key,
                    target_section_key=target_section_key,
                )
            )
    for document_id, document_aliases in aliases_by_document.items():
        if document_id in unsafe_ids:
            continue
        for alias in sorted(document_aliases):
            bind.execute(
                aliases.insert().values(
                    id=uuid4(),
                    document_id=document_id,
                    alias=alias,
                )
            )

    with op.batch_alter_table("external_source_documents") as batch:
        batch.add_column(sa.Column("index_fingerprint", sa.String(256), nullable=True))
    fingerprinted_documents = sa.table(
        "external_source_documents",
        sa.column("id", sa.Uuid()),
        sa.column("index_fingerprint", sa.String()),
    )
    for document_id, row in document_rows.items():
        if document_id in unsafe_ids:
            continue
        legacy_fingerprint = _legacy_index_fingerprint(
            row.parser_version,
            row.chunker_version,
            row.embedding_fingerprint,
        )
        bind.execute(
            fingerprinted_documents.update()
            .where(fingerprinted_documents.c.id == document_id)
            .values(index_fingerprint=legacy_fingerprint)
        )
    with op.batch_alter_table("external_source_documents") as batch:
        batch.alter_column(
            "index_fingerprint", existing_type=sa.String(256), nullable=False
        )

    if dialect_name == "postgresql":
        op.drop_index(BM25_INDEX_NAME, table_name="external_source_search_chunks")
        op.drop_index(HNSW_INDEX_NAME, table_name="external_source_search_chunks")
    with op.batch_alter_table("external_source_search_chunks") as batch:
        batch.drop_index("ix_external_source_chunks_source")
        batch.drop_constraint("ck_external_source_chunks_source", type_="check")
        batch.drop_column("source")
        batch.drop_column("canonical_text")
        batch.drop_column("references_json")
        batch.drop_column("is_oversized")
        batch.drop_column("diagnostics")
        batch.create_check_constraint(
            "ck_external_source_chunks_offsets",
            "start_offset >= 0 AND end_offset > start_offset",
        )
        batch.create_index("ix_external_source_chunks_document", ["document_id"])
    if dialect_name == "postgresql":
        op.execute(
            f"CREATE INDEX {BM25_INDEX_NAME} ON external_source_search_chunks "
            "USING bm25 (search_text) WITH (text_config='english')"
        )
        op.execute(
            f"CREATE INDEX {HNSW_INDEX_NAME} ON external_source_search_chunks "
            "USING hnsw (embedding vector_ip_ops)"
        )

    with op.batch_alter_table("external_source_sections") as batch:
        batch.drop_index("ix_external_source_sections_source_tag")
        batch.drop_constraint("ck_external_source_sections_source", type_="check")
        batch.drop_column("source")
        batch.drop_column("content")
        batch.create_index(
            "ix_external_source_sections_tag_document", ["tag", "document_id"]
        )

    op.drop_table("external_source_link_occurrences")
    with op.batch_alter_table("external_source_documents") as batch:
        batch.drop_constraint("uq_external_source_document_public_id", type_="unique")
        batch.drop_column("public_id")
        batch.drop_column("raw_source")
        batch.drop_column("upstream_revision")
        batch.drop_column("parser_version")
        batch.drop_column("chunker_version")
        batch.drop_column("embedding_fingerprint")
        batch.drop_column("created_at")
        batch.drop_column("updated_at")
    with op.batch_alter_table("external_source_sync_states") as batch:
        batch.drop_column("last_synced_at")
        batch.drop_column("last_attempt_at")
        batch.drop_column("status")
        batch.drop_column("created_at")
        batch.drop_column("updated_at")


def downgrade() -> None:
    bind = op.get_bind()
    dialect_name = bind.dialect.name
    timestamp = sa.DateTime(timezone=True)
    now = sa.text("CURRENT_TIMESTAMP")
    empty_json = sa.text("'[]'")
    empty_string_list = sa.text("'{}'") if dialect_name == "postgresql" else empty_json

    with op.batch_alter_table("external_source_sync_states") as batch:
        batch.add_column(sa.Column("last_synced_at", timestamp, nullable=True))
        batch.add_column(sa.Column("last_attempt_at", timestamp, nullable=True))
        batch.add_column(
            sa.Column("status", sa.String(32), nullable=False, server_default="idle")
        )
        batch.add_column(
            sa.Column("created_at", timestamp, nullable=False, server_default=now)
        )
        batch.add_column(
            sa.Column("updated_at", timestamp, nullable=False, server_default=now)
        )

    with op.batch_alter_table("external_source_documents") as batch:
        batch.add_column(sa.Column("public_id", sa.String(43), nullable=True))
        batch.add_column(sa.Column("raw_source", sa.Text(), nullable=True))
        batch.add_column(sa.Column("upstream_revision", sa.String(256), nullable=True))
        batch.add_column(
            sa.Column(
                "parser_version",
                sa.String(64),
                nullable=False,
                server_default="legacy-v1",
            )
        )
        batch.add_column(
            sa.Column(
                "chunker_version",
                sa.String(64),
                nullable=False,
                server_default="legacy-v1",
            )
        )
        batch.add_column(
            sa.Column("embedding_fingerprint", sa.String(256), nullable=True)
        )
        batch.add_column(
            sa.Column("created_at", timestamp, nullable=False, server_default=now)
        )
        batch.add_column(
            sa.Column("updated_at", timestamp, nullable=False, server_default=now)
        )
    legacy_documents = sa.table(
        "external_source_documents",
        sa.column("id", sa.Uuid()),
        sa.column("source", sa.String()),
        sa.column("source_key", sa.String()),
        sa.column("title", sa.Text()),
        sa.column("markdown", sa.Text()),
        sa.column("public_id", sa.String()),
        sa.column("normalized_title", sa.Text()),
        sa.column("raw_source", sa.Text()),
        sa.column("embedding_fingerprint", sa.String()),
        sa.column("index_fingerprint", sa.String()),
    )
    from base64 import urlsafe_b64encode

    for row in bind.execute(sa.select(legacy_documents)):
        public_id = (
            urlsafe_b64encode(
                sha256(f"{row.source}\0{row.source_key}".encode()).digest()
            )
            .decode("ascii")
            .rstrip("=")
        )
        bind.execute(
            legacy_documents.update()
            .where(legacy_documents.c.id == row.id)
            .values(
                public_id=public_id,
                raw_source=row.markdown,
                embedding_fingerprint=row.index_fingerprint,
            )
        )
    with op.batch_alter_table("external_source_documents") as batch:
        for name, type_ in (
            ("public_id", sa.String(43)),
            ("raw_source", sa.Text()),
            ("embedding_fingerprint", sa.String(256)),
        ):
            batch.alter_column(name, existing_type=type_, nullable=False)
        batch.create_unique_constraint(
            "uq_external_source_document_public_id", ["source", "public_id"]
        )

    with op.batch_alter_table("external_source_sections") as batch:
        batch.drop_index("ix_external_source_sections_tag_document")
        batch.add_column(sa.Column("source", sa.String(32), nullable=True))
        batch.add_column(sa.Column("content", sa.Text(), nullable=True))
    _restore_child_projection("external_source_sections", include_content=True)
    with op.batch_alter_table("external_source_sections") as batch:
        batch.alter_column("source", existing_type=sa.String(32), nullable=False)
        batch.alter_column("content", existing_type=sa.Text(), nullable=False)
        batch.create_check_constraint(
            "ck_external_source_sections_source",
            "source IN ('nlab', 'stacks', 'wikipedia')",
        )
        batch.create_index("ix_external_source_sections_source_tag", ["source", "tag"])

    if dialect_name == "postgresql":
        op.drop_index(BM25_INDEX_NAME, table_name="external_source_search_chunks")
        op.drop_index(HNSW_INDEX_NAME, table_name="external_source_search_chunks")
    with op.batch_alter_table("external_source_search_chunks") as batch:
        batch.drop_index("ix_external_source_chunks_document")
        batch.drop_constraint("ck_external_source_chunks_offsets", type_="check")
        batch.add_column(sa.Column("source", sa.String(32), nullable=True))
        batch.add_column(sa.Column("canonical_text", sa.Text(), nullable=True))
        batch.add_column(
            sa.Column(
                "references_json",
                _json_type(dialect_name),
                nullable=False,
                server_default=empty_json,
            )
        )
        batch.add_column(
            sa.Column(
                "is_oversized", sa.Boolean(), nullable=False, server_default=sa.false()
            )
        )
        batch.add_column(
            sa.Column(
                "diagnostics",
                _string_list_type(dialect_name),
                nullable=False,
                server_default=empty_string_list,
            )
        )
    _restore_child_projection("external_source_search_chunks", include_content=True)
    with op.batch_alter_table("external_source_search_chunks") as batch:
        batch.alter_column("source", existing_type=sa.String(32), nullable=False)
        batch.alter_column("canonical_text", existing_type=sa.Text(), nullable=False)
        batch.create_check_constraint(
            "ck_external_source_chunks_source",
            "source IN ('nlab', 'stacks', 'wikipedia')",
        )
        batch.create_index("ix_external_source_chunks_source", ["source"])
    if dialect_name == "postgresql":
        op.execute(
            f"CREATE INDEX {BM25_INDEX_NAME} ON external_source_search_chunks "
            "USING bm25 (search_text) WITH (text_config='english')"
        )
        op.execute(
            f"CREATE INDEX {HNSW_INDEX_NAME} ON external_source_search_chunks "
            "USING hnsw (embedding vector_ip_ops)"
        )

    op.create_table(
        "external_source_link_occurrences",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("source", sa.String(32), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("start_offset", sa.Integer(), nullable=False),
        sa.Column("end_offset", sa.Integer(), nullable=False),
        sa.Column("syntax", sa.String(32), nullable=False),
        sa.Column("relation", sa.String(32), nullable=False),
        sa.Column("raw_target", sa.Text(), nullable=False),
        sa.Column("display_text", sa.Text(), nullable=False),
        sa.Column("fragment", sa.Text(), nullable=True),
        sa.Column("resolution_status", sa.String(32), nullable=False),
        sa.Column("target_source", sa.String(32), nullable=True),
        sa.Column("target_title", sa.Text(), nullable=True),
        sa.Column("target_source_key", sa.String(1024), nullable=True),
        sa.Column("target_section_key", sa.String(1024), nullable=True),
        sa.ForeignKeyConstraint(
            ["document_id"], ["external_source_documents.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "document_id", "ordinal", name="uq_external_source_link_occurrence_order"
        ),
        sa.CheckConstraint(
            "start_offset >= 0 AND end_offset > start_offset",
            name="ck_external_source_link_occurrence_offsets",
        ),
    )
    # Rich parser evidence cannot be reconstructed. Downgrade emits only synthetic
    # resolved occurrences for the compact identities that survived upgrade.
    _restore_synthetic_occurrences()
    op.drop_table("external_source_nlab_aliases")
    op.drop_table("external_source_reference_edges")
    with op.batch_alter_table("external_source_documents") as batch:
        batch.drop_column("index_fingerprint")


def _legacy_chunk_reference_identities(
    value: object,
) -> set[tuple[str, str, str | None]]:
    if type(value) is not list:
        raise ValueError("legacy chunk references must be a list")
    identities: set[tuple[str, str, str | None]] = set()
    required = {"source", "article", "title"}
    allowed = required | {"section_key"}
    for item in value:
        if type(item) is not dict or set(item) not in (required, allowed):
            raise ValueError("legacy chunk reference has invalid fields")
        title = item["title"]
        if type(title) is not str or not title.strip():
            raise ValueError("legacy chunk reference title is invalid")
        identity = _compact_reference_identity(
            item["source"], item["article"], item.get("section_key")
        )
        if identity is None:
            raise ValueError("legacy chunk reference identity is invalid")
        identities.add(identity)
    return identities


def _reference_authorities_match(
    occurrence_edges: set[tuple[str, str, str | None]],
    chunk_edges: set[tuple[str, str, str | None]],
) -> bool:
    """Require the two legacy reference authorities to prove the same graph."""

    return occurrence_edges == chunk_edges


def _legacy_index_fingerprint(
    parser_version: str,
    chunker_version: str,
    embedding_fingerprint: str,
) -> str:
    """Fence preserved rows from the new runtime fingerprint namespace."""

    return sha256(
        f"legacy\0{parser_version}\0{chunker_version}\0{embedding_fingerprint}".encode(
            "utf-8"
        )
    ).hexdigest()


def _compact_reference_identity(
    source: object,
    source_key: object,
    section_key: object,
) -> tuple[str, str, str | None] | None:
    if (
        type(source) is not str
        or source not in LOCAL_SOURCES
        or type(source_key) is not str
        or not source_key.strip()
        or (
            section_key is not None
            and (type(section_key) is not str or not section_key.strip())
        )
    ):
        return None
    return source, source_key, section_key


def _nlab_alias_identity(document_source: object, raw_target: object) -> str | None:
    if document_source != "nlab" or not isinstance(raw_target, str):
        return None
    alias = raw_target.strip()
    return alias or None


def _valid_slice(
    markdown: str,
    start: int,
    end: int,
    copied: str,
    *,
    allow_empty: bool,
) -> bool:
    return (
        isinstance(start, int)
        and isinstance(end, int)
        and 0 <= start <= end <= len(markdown)
        and (allow_empty or end > start)
        and markdown[start:end] == copied
    )


def _restore_child_projection(table_name: str, *, include_content: bool) -> None:
    bind = op.get_bind()
    child = sa.table(
        table_name,
        sa.column("id", sa.Uuid()),
        sa.column("document_id", sa.Uuid()),
        sa.column("source", sa.String()),
        sa.column("start_offset", sa.Integer()),
        sa.column("end_offset", sa.Integer()),
        sa.column(
            "content" if table_name.endswith("sections") else "canonical_text",
            sa.Text(),
        ),
    )
    documents = sa.table(
        "external_source_documents",
        sa.column("id", sa.Uuid()),
        sa.column("source", sa.String()),
        sa.column("markdown", sa.Text()),
    )
    document_rows = {row.id: row for row in bind.execute(sa.select(documents))}
    text_column = (
        child.c.content if table_name.endswith("sections") else child.c.canonical_text
    )
    for row in bind.execute(sa.select(child)):
        document = document_rows[row.document_id]
        bind.execute(
            child.update()
            .where(child.c.id == row.id)
            .values(
                source=document.source,
                **(
                    {
                        text_column.name: document.markdown[
                            row.start_offset : row.end_offset
                        ]
                    }
                    if include_content
                    else {}
                ),
            )
        )


def _restore_synthetic_occurrences() -> None:
    bind = op.get_bind()
    edges = sa.table(
        "external_source_reference_edges",
        sa.column("document_id", sa.Uuid()),
        sa.column("target_source", sa.String()),
        sa.column("target_source_key", sa.String()),
        sa.column("target_section_key", sa.String()),
    )
    aliases = sa.table(
        "external_source_nlab_aliases",
        sa.column("document_id", sa.Uuid()),
        sa.column("alias", sa.Text()),
    )
    documents = sa.table(
        "external_source_documents",
        sa.column("id", sa.Uuid()),
        sa.column("source", sa.String()),
    )
    sources = {row.id: row.source for row in bind.execute(sa.select(documents))}
    occurrences = sa.table(
        "external_source_link_occurrences",
        *[
            sa.column(name)
            for name in (
                "id",
                "document_id",
                "source",
                "ordinal",
                "start_offset",
                "end_offset",
                "syntax",
                "relation",
                "raw_target",
                "display_text",
                "fragment",
                "resolution_status",
                "target_source",
                "target_title",
                "target_source_key",
                "target_section_key",
            )
        ],
    )
    ordinals: dict[object, int] = {}
    for row in bind.execute(sa.select(edges)):
        ordinal = ordinals.get(row.document_id, 0)
        ordinals[row.document_id] = ordinal + 1
        bind.execute(
            occurrences.insert().values(
                id=uuid4(),
                document_id=row.document_id,
                source=sources[row.document_id],
                ordinal=ordinal,
                start_offset=0,
                end_offset=1,
                syntax="compact_edge",
                relation="reference",
                raw_target=row.target_source_key,
                display_text=row.target_source_key,
                fragment=None,
                resolution_status="resolved",
                target_source=row.target_source,
                target_title=row.target_source_key,
                target_source_key=row.target_source_key,
                target_section_key=row.target_section_key,
            )
        )
    for row in bind.execute(sa.select(aliases)):
        ordinal = ordinals.get(row.document_id, 0)
        ordinals[row.document_id] = ordinal + 1
        bind.execute(
            occurrences.insert().values(
                id=uuid4(),
                document_id=row.document_id,
                source="nlab",
                ordinal=ordinal,
                start_offset=0,
                end_offset=1,
                syntax="compact_alias",
                relation="redirect_alias",
                raw_target=row.alias,
                display_text=row.alias,
                fragment=None,
                resolution_status="unresolved",
                target_source=None,
                target_title=None,
                target_source_key=None,
                target_section_key=None,
            )
        )
