"""Bounded project metadata search with indexed, validated AND prefix queries."""

from __future__ import annotations

import base64
import binascii
from datetime import datetime
import json
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.enums import DocumentStatus, RAGIndexingState
from app.projects.repository import ProjectDocumentSummaryRow

# These expressions also define the ORM/baseline GIN indexes. Normalizing both
# source and query in PostgreSQL preserves Unicode and splits punctuation alike.
# Filename identity uses C collation; discovery retains the database's Unicode
# case and word normalization instead of inheriting the binary name collation.
_IDENTITY_VECTOR = "to_tsvector('simple', regexp_replace(lower((d.title || ' ' || d.original_filename) COLLATE \"default\"), '[^[:alnum:]]+', ' ', 'g'))"
_METADATA_VECTOR = "to_tsvector('simple', regexp_replace(lower(coalesce(m.extracted_title, '') || ' ' || m.key_terms::text || ' ' || m.concepts::text), '[^[:alnum:]]+', ' ', 'g'))"
_CURRENT = "m.document_id = d.id AND m.source_generation_id = d.pipeline_generation_id AND m.source_revision = a.ocr_revision"


def _decode_cursor(cursor: str, *, project_id: UUID, query: str) -> dict[str, object]:
    try:
        value = json.loads(base64.urlsafe_b64decode(cursor.encode()).decode())
        if not isinstance(value, dict) or set(value) != {
            "project",
            "query",
            "rank",
            "created",
            "id",
        }:
            raise ValueError
        if value["project"] != str(project_id) or value["query"] != query:
            raise ValueError
        if type(value["rank"]) is not int or value["rank"] not in range(3):
            raise ValueError
        return {
            "after_rank": value["rank"],
            "after_created": datetime.fromisoformat(value["created"]),
            "after_id": UUID(value["id"]),
        }
    except (ValueError, TypeError, KeyError, binascii.Error, UnicodeError) as exc:
        raise ValueError(
            "Invalid document search cursor for this project and query."
        ) from exc


async def search_project_documents(
    session: AsyncSession,
    *,
    project_id: UUID,
    query: str,
    limit: int,
    cursor: str | None,
) -> tuple[list[tuple[ProjectDocumentSummaryRow, str, str | None]], str | None]:
    """Read metadata only; no body, embedding, or model work occurs here."""
    normalized = await session.scalar(
        text("SELECT trim(regexp_replace(lower(:query), '[^[:alnum:]]+', ' ', 'g'))"),
        {"query": query},
    )
    terms = normalized.split()
    if any(not term.isalnum() for term in terms):
        raise ValueError("Document search terms must contain letters and digits only.")
    # Advanced syntax is deliberately just punctuation; every lexical term is ANDed.
    prefix = " & ".join(f"{term}:*" for term in dict.fromkeys(terms))
    params = {
        "project_id": project_id,
        "normalized": normalized,
        "raw": query.strip().lower(),
        "prefix": prefix,
        "first_prefix": f"{terms[0]}:*" if terms else "",
        "limit": limit + 1,
    }
    cursor_filter = ""
    if cursor:
        params.update(_decode_cursor(cursor, project_id=project_id, query=query))
        cursor_filter = "WHERE (rank > :after_rank OR (rank = :after_rank AND (created_at, id) < (:after_created, :after_id)))"
    # Punctuation-only input yields no lexical matches; an actually empty query
    # shows recent documents. Exact filename lookup retains punctuation/version.
    if query.strip() and not terms:
        return [], None
    candidates_cte = ""
    rank_sql = "0"
    match_filter = ""
    if terms:
        candidates_cte = f"""candidates AS (
            SELECT d.id FROM documents d WHERE {_IDENTITY_VECTOR} @@ to_tsquery('simple', :first_prefix)
            UNION
            SELECT m.document_id FROM document_search_metadata m WHERE {_METADATA_VECTOR} @@ to_tsquery('simple', :first_prefix)
            UNION
            SELECT d.id FROM documents d WHERE lower(d.original_filename COLLATE "default") IN (:raw, :raw || '.pdf')
            UNION
            SELECT document_id FROM arxiv_document_sources WHERE lower(arxiv_id) = :raw
        ),"""
        rank_sql = """CASE WHEN trim(regexp_replace(lower(d.title), '[^[:alnum:]]+', ' ', 'g')) = :normalized
            OR trim(regexp_replace(lower(coalesce(m.extracted_title, '')), '[^[:alnum:]]+', ' ', 'g')) = :normalized THEN 0
            WHEN to_tsvector('simple', regexp_replace(lower(d.title || ' ' || coalesce(m.extracted_title, '')), '[^[:alnum:]]+', ' ', 'g')) @@ to_tsquery('simple', :prefix) THEN 1 ELSE 2 END"""
        match_filter = f"""AND d.id IN (SELECT id FROM candidates)
            AND (({_IDENTITY_VECTOR} || coalesce({_METADATA_VECTOR}, ''::tsvector)) @@ to_tsquery('simple', :prefix)
              OR lower(d.original_filename COLLATE "default") IN (:raw, :raw || '.pdf') OR lower(s.arxiv_id) = :raw)"""
    statement = text(f"""WITH {candidates_cte} ranked AS (
        SELECT d.id, d.title, d.status, d.processing_progress_json, d.rag_indexing_state,
            d.statement_extraction_task_id, d.statement_extraction_lease_expires_at,
            state.status AS metadata_task_status, state.lease_expires_at AS metadata_lease_expires_at,
            d.original_filename, s.arxiv_id,
            p.created_at, {rank_sql} AS rank
        FROM documents d
        JOIN project_documents p ON p.document_id = d.id
        LEFT JOIN document_artifacts a ON a.document_id = d.id
        LEFT JOIN document_search_metadata state ON state.document_id = d.id AND state.source_generation_id = d.pipeline_generation_id AND state.source_revision = a.ocr_revision
        LEFT JOIN document_search_metadata m ON {_CURRENT} AND m.status = 'succeeded'
        LEFT JOIN arxiv_document_sources s ON s.document_id = d.id
        WHERE p.project_id = :project_id {match_filter}
    ) SELECT * FROM ranked {cursor_filter} ORDER BY rank, created_at DESC, id DESC LIMIT :limit""")
    records = list((await session.execute(statement, params)).mappings())
    page = records[:limit]
    next_cursor = None
    if len(records) > limit:
        last = page[-1]
        value = {
            "project": str(project_id),
            "query": query,
            "rank": last["rank"],
            "created": last["created_at"].isoformat(),
            "id": str(last["id"]),
        }
        next_cursor = base64.urlsafe_b64encode(
            json.dumps(value, separators=(",", ":")).encode()
        ).decode()
    items = [
        (
            ProjectDocumentSummaryRow(
                id=row["id"],
                title=row["title"],
                status=DocumentStatus(row["status"]),
                processing_progress_json=row["processing_progress_json"],
                rag_indexing_state=RAGIndexingState(row["rag_indexing_state"])
                if row["rag_indexing_state"]
                else None,
                statement_extraction_task_id=row["statement_extraction_task_id"],
                statement_extraction_lease_expires_at=row[
                    "statement_extraction_lease_expires_at"
                ],
                metadata_task_status=row["metadata_task_status"],
                metadata_lease_expires_at=row["metadata_lease_expires_at"],
            ),
            row["original_filename"],
            row["arxiv_id"],
        )
        for row in page
    ]
    return items, next_cursor
