"""remove obsolete runtime fingerprints

Revision ID: 0064_remove_runtime_fingerprints
Revises: 0063_simplify_rag_resume
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from uuid import UUID

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0064_remove_runtime_fingerprints"
down_revision = "0063_simplify_rag_resume"
branch_labels = None
depends_on = None


_LEGACY_SNAPSHOT_DIGEST_KEYS = (
    "checksum_sha256",
    "source_pdf_sha256",
    "ocr_markdown_sha256",
    "ocr_blocks_sha256",
)
_MODEL_DOCUMENT_STATUSES = frozenset(
    {"no_ocr_markdown", "ocr_markdown_no_rag_chunks", "fully_indexed"}
)
_OCR_READY_STATUSES = frozenset(
    {
        "ocr_ready",
        "statements_pending",
        "statements_ready",
        "indexing_pending",
        "chunks_pending",
        "indexed",
        "indexing_failed",
        "statement_failed",
    }
)


class _DocumentIdentity:
    __slots__ = (
        "pipeline_generation_id",
        "ocr_revision",
        "checksum_sha256",
        "source_pdf_sha256",
        "ocr_markdown_sha256",
        "ocr_blocks_sha256",
    )

    def __init__(
        self,
        *,
        pipeline_generation_id: str,
        ocr_revision: int,
        checksum_sha256: object,
        source_pdf_sha256: object,
        ocr_markdown_sha256: object,
        ocr_blocks_sha256: object,
    ) -> None:
        self.pipeline_generation_id = pipeline_generation_id
        self.ocr_revision = ocr_revision
        self.checksum_sha256 = checksum_sha256
        self.source_pdf_sha256 = source_pdf_sha256
        self.ocr_markdown_sha256 = ocr_markdown_sha256
        self.ocr_blocks_sha256 = ocr_blocks_sha256


def _json_type(dialect_name: str) -> sa.types.TypeEngine[Any]:
    return postgresql.JSONB() if dialect_name == "postgresql" else sa.JSON()


def _require_object(value: object, *, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RuntimeError(f"{context} is not an object")
    return value


def _strict_nonnegative_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _canonical_uuid(value: object, *, context: str) -> str:
    try:
        return str(UUID(str(value)))
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError(f"{context} is not a UUID") from exc


def _document_identity_by_id(bind: sa.Connection) -> dict[str, _DocumentIdentity]:
    documents = sa.table(
        "documents",
        sa.column("id", sa.Uuid()),
        sa.column("pipeline_generation_id", sa.Uuid()),
        sa.column("checksum_sha256", sa.String()),
    )
    artifacts = sa.table(
        "document_artifacts",
        sa.column("document_id", sa.Uuid()),
        sa.column("ocr_revision", sa.Integer()),
        sa.column("source_pdf_sha256", sa.String()),
        sa.column("ocr_markdown_sha256", sa.String()),
        sa.column("ocr_blocks_sha256", sa.String()),
    )
    rows = bind.execute(
        sa.select(
            documents.c.id,
            documents.c.pipeline_generation_id,
            documents.c.checksum_sha256,
            sa.func.coalesce(artifacts.c.ocr_revision, 0).label("ocr_revision"),
            artifacts.c.source_pdf_sha256,
            artifacts.c.ocr_markdown_sha256,
            artifacts.c.ocr_blocks_sha256,
        ).outerjoin(artifacts, artifacts.c.document_id == documents.c.id)
    )
    identities: dict[str, _DocumentIdentity] = {}
    for row in rows:
        document_id = _canonical_uuid(row.id, context="stored document ID")
        generation_id = _canonical_uuid(
            row.pipeline_generation_id,
            context=f"document {document_id} pipeline generation ID",
        )
        if not _strict_nonnegative_int(row.ocr_revision):
            raise RuntimeError(
                f"document {document_id} OCR revision is not a non-negative integer"
            )
        identities[document_id] = _DocumentIdentity(
            pipeline_generation_id=generation_id,
            ocr_revision=row.ocr_revision,
            checksum_sha256=row.checksum_sha256,
            source_pdf_sha256=row.source_pdf_sha256,
            ocr_markdown_sha256=row.ocr_markdown_sha256,
            ocr_blocks_sha256=row.ocr_blocks_sha256,
        )
    return identities


def _legacy_snapshot_matches_current(
    snapshot: Mapping[str, object],
    identity: _DocumentIdentity,
) -> bool:
    current_digests = (
        identity.checksum_sha256,
        identity.source_pdf_sha256,
        identity.ocr_markdown_sha256,
        identity.ocr_blocks_sha256,
    )
    legacy_digests = _legacy_snapshot_digests(snapshot)
    return legacy_digests is not None and legacy_digests == current_digests


def _legacy_snapshot_digests(
    snapshot: Mapping[str, object],
) -> tuple[str | None, ...] | None:
    digests: list[str | None] = []
    for key in _LEGACY_SNAPSHOT_DIGEST_KEYS:
        if key not in snapshot:
            return None
        digest = snapshot[key]
        if digest is None:
            if key == "checksum_sha256":
                return None
        elif not _is_canonical_sha256(digest):
            return None
        digests.append(digest)
    return tuple(digests)


def _is_canonical_sha256(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and value == value.lower()
        and all(character in "0123456789abcdef" for character in value)
    )


def _legacy_snapshot_has_ocr(snapshot: Mapping[str, object]) -> bool:
    digests = _legacy_snapshot_digests(snapshot)
    if digests is None:
        return False
    return bool(digests[2] is not None or snapshot["status"] in _OCR_READY_STATUSES)


def _historical_generation_id(current_generation_id: str) -> str:
    current = UUID(current_generation_id)
    return str(UUID(int=current.int ^ 1))


def _rewrite_snapshot(
    value: object,
    *,
    identities: Mapping[str, _DocumentIdentity],
    legacy: bool,
    context: str,
) -> dict[str, Any] | None:
    snapshot = _require_object(value, context=context)
    document_id = snapshot.get("id")
    if not isinstance(document_id, str):
        return None
    try:
        lookup_id = str(UUID(document_id))
    except ValueError:
        # Historical snapshots were not foreign-key backed. A malformed or
        # deleted reference is an orphan, not a reason to strand the upgrade.
        return None
    identity = identities.get(lookup_id)
    if identity is None:
        return None

    if not all(isinstance(snapshot.get(key), str) for key in ("title", "status")):
        raise RuntimeError(f"{context} title or status is invalid")

    pipeline_generation_id: str | None = None
    if not legacy:
        if not isinstance(snapshot.get("pipeline_generation_id"), str) or not (
            _strict_nonnegative_int(snapshot.get("ocr_revision"))
        ):
            raise RuntimeError(f"{context} generation or OCR revision is invalid")
        pipeline_generation_id = _canonical_uuid(
            snapshot["pipeline_generation_id"],
            context=f"{context} pipeline generation ID",
        )
        return {
            "id": document_id,
            "title": snapshot["title"],
            "status": snapshot["status"],
            "pipeline_generation_id": pipeline_generation_id,
            "ocr_revision": snapshot["ocr_revision"],
        }

    legacy_digests = _legacy_snapshot_digests(snapshot)
    if legacy_digests is None and snapshot["status"] in _OCR_READY_STATUSES:
        # The five-field snapshot contract derives OCR availability from both
        # revision and status. Malformed legacy identity cannot conservatively
        # represent an OCR-ready historical snapshot, so omit it.
        return None
    historical_has_ocr = _legacy_snapshot_has_ocr(snapshot)
    current_identity_preserves_ocr = bool(
        identity.ocr_revision > 0 or snapshot["status"] in _OCR_READY_STATUSES
    )
    identity_matches = _legacy_snapshot_matches_current(snapshot, identity)
    if identity_matches and historical_has_ocr == current_identity_preserves_ocr:
        pipeline_generation_id = identity.pipeline_generation_id
        ocr_revision = identity.ocr_revision
    else:
        pipeline_generation_id = _historical_generation_id(
            identity.pipeline_generation_id
        )
        ocr_revision = 1 if historical_has_ocr else 0
    return {
        "id": document_id,
        "title": snapshot["title"],
        "status": snapshot["status"],
        "pipeline_generation_id": pipeline_generation_id,
        "ocr_revision": ocr_revision,
    }


def _rewrite_snapshot_array(
    value: object,
    *,
    identities: Mapping[str, _DocumentIdentity],
    legacy: bool,
    context: str,
) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise RuntimeError(f"{context} is not an array")
    rewritten: list[dict[str, Any]] = []
    for index, raw_snapshot in enumerate(value):
        snapshot = _rewrite_snapshot(
            raw_snapshot,
            identities=identities,
            legacy=legacy,
            context=f"{context} entry {index}",
        )
        if snapshot is not None:
            rewritten.append(snapshot)
    return rewritten


def _rewrite_baseline(
    value: object,
    *,
    identities: Mapping[str, _DocumentIdentity],
) -> dict[str, Any]:
    baseline = _require_object(value, context="stored chat context baseline")
    version = baseline.get("schemaVersion")
    if type(version) is not int or version not in {3, 4}:
        raise RuntimeError("stored chat context baseline has an unsupported version")
    if "initialCurrentPdf" not in baseline:
        raise RuntimeError("stored chat context baseline has no initial current PDF")
    return {
        "schemaVersion": 4,
        "projectDocumentSnapshots": _rewrite_snapshot_array(
            baseline["projectDocumentSnapshots"],
            identities=identities,
            legacy=version == 3,
            context="stored baseline project snapshots",
        ),
        "initialCurrentPdf": baseline["initialCurrentPdf"],
    }


def _rewrite_ledger(
    value: object,
    *,
    identities: Mapping[str, _DocumentIdentity],
) -> dict[str, Any]:
    ledger = _require_object(value, context="stored project document ledger")
    version = ledger.get("schema_version")
    if type(version) is not int or version not in {1, 2}:
        raise RuntimeError("stored project document ledger has an unsupported version")
    return {
        "schema_version": 2,
        "snapshots": _rewrite_snapshot_array(
            ledger["snapshots"],
            identities=identities,
            legacy=version == 1,
            context="stored project document ledger snapshots",
        ),
    }


def _rewrite_project_document_events(
    value: object,
    *,
    identities: Mapping[str, _DocumentIdentity],
    legacy: bool,
    context: str,
) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise RuntimeError(f"{context} is not an array")
    rewritten: list[dict[str, Any]] = []
    for index, raw_event in enumerate(value):
        event_context = f"{context} entry {index}"
        event = _require_object(raw_event, context=event_context)
        snapshot = _rewrite_snapshot(
            event.get("snapshot"),
            identities=identities,
            legacy=legacy,
            context=f"{event_context} snapshot",
        )
        if snapshot is None:
            continue
        model_status = event.get("model_status")
        if not isinstance(model_status, str) or (
            model_status not in _MODEL_DOCUMENT_STATUSES
        ):
            raise RuntimeError(f"{event_context} model status is invalid")
        rewritten.append({"snapshot": snapshot, "model_status": model_status})
    return rewritten


def _rewrite_turn_context(
    value: object,
    *,
    identities: Mapping[str, _DocumentIdentity],
) -> dict[str, Any]:
    snapshot = _require_object(value, context="stored human turn context")
    version = snapshot.get("version")
    if type(version) is not int or version not in {1, 2}:
        raise RuntimeError("stored human turn context has an unsupported version")
    retained_fields = (
        "frozen_model_context",
        "selections",
        "mentioned_statements",
        "emitted_reading_position",
        "last_announced_reading_position",
    )
    missing = next((field for field in retained_fields if field not in snapshot), None)
    if missing is not None:
        raise RuntimeError(f"stored human turn context has no {missing}")
    return {
        "version": 2,
        "frozen_model_context": snapshot["frozen_model_context"],
        "selections": snapshot["selections"],
        "project_documents_added": _rewrite_project_document_events(
            snapshot.get("project_documents_added"),
            identities=identities,
            legacy=version == 1,
            context="stored human turn context project_documents_added",
        ),
        "project_documents_changed": _rewrite_project_document_events(
            snapshot.get("project_documents_changed"),
            identities=identities,
            legacy=version == 1,
            context="stored human turn context project_documents_changed",
        ),
        "mentioned_statements": snapshot["mentioned_statements"],
        "emitted_reading_position": snapshot["emitted_reading_position"],
        "last_announced_reading_position": snapshot["last_announced_reading_position"],
    }


def _stage_chat_rewrites(
    bind: sa.Connection,
    *,
    identities: Mapping[str, _DocumentIdentity],
) -> tuple[list[tuple[object, dict[str, Any]]], list[tuple[object, dict[str, Any]]]]:
    json_type = _json_type(bind.dialect.name)
    threads = sa.table(
        "chat_threads",
        sa.column("id", sa.Uuid()),
        sa.column("metadata_json", json_type),
    )
    messages = sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("turn_context_json", json_type),
    )

    thread_updates: list[tuple[object, dict[str, Any]]] = []
    for row in bind.execute(sa.select(threads.c.id, threads.c.metadata_json)):
        metadata = row.metadata_json
        if not isinstance(metadata, dict):
            continue
        rewritten = dict(metadata)
        try:
            if "context_baseline" in metadata:
                rewritten["context_baseline"] = _rewrite_baseline(
                    metadata["context_baseline"], identities=identities
                )
            if "project_document_snapshot_ledger" in metadata:
                rewritten["project_document_snapshot_ledger"] = _rewrite_ledger(
                    metadata["project_document_snapshot_ledger"],
                    identities=identities,
                )
        except RuntimeError as exc:
            raise RuntimeError(f"chat thread {row.id}: {exc}") from exc
        if rewritten != metadata:
            thread_updates.append((row.id, rewritten))

    message_updates: list[tuple[object, dict[str, Any]]] = []
    rows = bind.execute(
        sa.select(messages.c.id, messages.c.turn_context_json).where(
            messages.c.turn_context_json.is_not(None)
        )
    )
    for row in rows:
        try:
            rewritten = _rewrite_turn_context(
                row.turn_context_json,
                identities=identities,
            )
        except RuntimeError as exc:
            raise RuntimeError(f"chat message {row.id}: {exc}") from exc
        if rewritten != row.turn_context_json:
            message_updates.append((row.id, rewritten))
    return thread_updates, message_updates


def _apply_chat_rewrites(
    bind: sa.Connection,
    *,
    thread_updates: list[tuple[object, dict[str, Any]]],
    message_updates: list[tuple[object, dict[str, Any]]],
) -> None:
    json_type = _json_type(bind.dialect.name)
    threads = sa.table(
        "chat_threads",
        sa.column("id", sa.Uuid()),
        sa.column("metadata_json", json_type),
    )
    messages = sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("turn_context_json", json_type),
    )
    for thread_id, metadata in thread_updates:
        bind.execute(
            threads.update()
            .where(threads.c.id == thread_id)
            .values(metadata_json=metadata)
        )
    for message_id, turn_context in message_updates:
        bind.execute(
            messages.update()
            .where(messages.c.id == message_id)
            .values(turn_context_json=turn_context)
        )


def _rewrite_embedding_progress(bind: sa.Connection) -> None:
    json_type = _json_type(bind.dialect.name)
    documents = sa.table(
        "documents",
        sa.column("id", sa.Uuid()),
        sa.column("processing_progress_json", json_type),
    )
    rows = bind.execute(
        sa.select(documents.c.id, documents.c.processing_progress_json).where(
            documents.c.processing_progress_json.is_not(None)
        )
    )
    for row in rows:
        progress = row.processing_progress_json
        if not isinstance(progress, dict) or progress.get("phase") != "indexing":
            continue
        rewritten = dict(progress)
        rewritten["phase"] = "embedding"
        bind.execute(
            documents.update()
            .where(documents.c.id == row.id)
            .values(processing_progress_json=rewritten)
        )


def _invalidate_legacy_incomplete_rag(bind: sa.Connection) -> None:
    documents = sa.table(
        "documents",
        sa.column("id", sa.Uuid()),
        sa.column("status", sa.String()),
        sa.column("processing_progress_json", _json_type(bind.dialect.name)),
        sa.column("rag_indexing_state", sa.String()),
        sa.column("rag_indexing_run_token", sa.Uuid()),
        sa.column("rag_embedding_plan_key", sa.String()),
    )
    chunks = sa.table(
        "document_chunks",
        sa.column("document_id", sa.Uuid()),
    )
    artifacts = sa.table(
        "document_artifacts",
        sa.column("document_id", sa.Uuid()),
        sa.column("rag_manifest_json", _json_type(bind.dialect.name)),
    )
    incomplete = sa.and_(
        documents.c.rag_embedding_plan_key.is_(None),
        documents.c.status != "indexed",
        sa.or_(
            documents.c.rag_indexing_state.is_(None),
            documents.c.rag_indexing_state != "completed",
        ),
        sa.or_(
            documents.c.rag_indexing_state.in_(("interrupted", "queued", "active")),
            documents.c.status.in_(
                ("chunks_pending", "indexing_pending", "indexing_failed")
            ),
        ),
    )
    document_ids = tuple(
        bind.execute(sa.select(documents.c.id).where(incomplete)).scalars()
    )
    if not document_ids:
        return
    bind.execute(chunks.delete().where(chunks.c.document_id.in_(document_ids)))
    bind.execute(
        artifacts.update()
        .where(artifacts.c.document_id.in_(document_ids))
        .values(rag_manifest_json=None)
    )
    bind.execute(
        documents.update()
        .where(documents.c.id.in_(document_ids))
        .values(
            status="indexing_failed",
            processing_progress_json=None,
            rag_indexing_state="interrupted",
        )
    )


def upgrade() -> None:
    bind = op.get_bind()
    identities = _document_identity_by_id(bind)
    thread_updates, message_updates = _stage_chat_rewrites(
        bind,
        identities=identities,
    )

    _apply_chat_rewrites(
        bind,
        thread_updates=thread_updates,
        message_updates=message_updates,
    )
    _rewrite_embedding_progress(bind)
    _invalidate_legacy_incomplete_rag(bind)

    op.drop_index("ix_documents_checksum_sha256", table_name="documents")
    for column_name in (
        "rag_indexing_source_ocr_markdown_sha256",
        "rag_indexing_source_ocr_blocks_sha256",
        "rag_indexing_source_pdf_sha256",
    ):
        op.drop_column("documents", column_name)
    for column_name in (
        "annotated_pdf_sha256",
        "ocr_markdown_sha256",
        "ocr_blocks_sha256",
        "source_pdf_sha256",
    ):
        op.drop_column("document_artifacts", column_name)
    op.drop_column("document_statement_extraction_parts", "source_text_sha256")
    op.drop_column("document_statements", "source_resolved_statements_sha256")


def downgrade() -> None:
    raise RuntimeError(
        "0064_remove_runtime_fingerprints is forward-only: removed fingerprints "
        "and pruned orphaned chat snapshots cannot be reconstructed"
    )
