#!/usr/bin/env python3
"""Recover one document's OCR and saved LLM extraction without provider calls.

The source database is expected to contain the pre-compact document schema with
``document_statement_extraction_parts`` rows. The target database must use the
current application schema. Recovery is deliberately document-scoped and has a
dry-run default; ``--apply`` publishes OCR, rebuilt alignment, and the current
deterministic statement projection in one target transaction.
"""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from typing import Any, cast
from uuid import UUID

from sqlalchemy import create_engine, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

import app.db.models  # noqa: F401  # Register every ORM relationship target.
from app.core.config import Settings
from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.alignment.rebuild import AlignmentIndexRebuilder
from app.documents.alignment.sources import AlignmentPageBuildSource
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.statement_index.models import DocumentStatement
from app.statement_index.sanitization import (
    AppResolvedStatements,
    validate_statement_location_payload,
)
from app.ingestion.tex_source import _extract_source_archive
from doc_processing.extraction.contracts import (
    ExtractionPart,
    ExtractionStageResult,
    NormalizedExtractionPayload,
    StatementPipelineConfig,
)
from doc_processing.extraction.normalization import (
    as_normalized_extraction_payload,
)
from doc_processing.extraction.statement_pipeline import (
    run_post_extraction_pipeline_async,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLineIndex,
    build_pdf_line_index,
)
from doc_processing.layout.document_layout import build_document_layout_context
from doc_processing.reconciliation import ReconciliationPolicy
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot


DEFAULT_SOURCE_DATABASE_URL = (
    "postgresql+psycopg://postgres:postgres@localhost:5433/math_reader_recovery_fc32"
)
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parents[2] / ".runtime" / "recovery"


@dataclass(frozen=True, slots=True)
class LegacyExtractionPart:
    chunk_id: str
    source_start: int
    source_end: int
    payload: NormalizedExtractionPayload


@dataclass(frozen=True, slots=True)
class LegacyDocument:
    document_id: UUID
    title: str
    original_filename: str
    source_pdf: bytes
    ocr_content: CanonicalOcrContent
    extraction_parts: tuple[LegacyExtractionPart, ...]
    tex_source_archive: bytes | None
    tex_source_sha256: str | None


@dataclass(frozen=True, slots=True)
class RecoveryProjection:
    pdf_line_index: PdfLineIndex
    statements: AppResolvedStatements
    raw_payload: dict[str, Any]
    pipeline_statement_count: int
    unlocated_statement_count: int
    omitted_proof_count: int


def _sha256_bytes(value: bytes) -> str:
    return sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _atomic_json(path: Path, payload: object) -> None:
    _atomic_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
    )


def _require_mapping(value: object, *, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Legacy {field} must be a JSON object.")
    return cast(Mapping[str, Any], value)


def load_legacy_document(database_url: str, document_id: UUID) -> LegacyDocument:
    engine = create_engine(database_url, pool_pre_ping=True)
    try:
        with engine.connect() as connection:
            document = (
                connection.execute(
                    text(
                        "SELECT d.title, d.original_filename, a.source_pdf, "
                        "a.ocr_markdown, a.ocr_blocks_json "
                        "FROM documents AS d JOIN document_artifacts AS a "
                        "ON a.document_id = d.id WHERE d.id = :document_id"
                    ),
                    {"document_id": document_id},
                )
                .mappings()
                .one_or_none()
            )
            if document is None:
                raise ValueError(
                    f"Legacy document {document_id} was not found with an artifact."
                )

            raw_pdf = document["source_pdf"]
            if not isinstance(raw_pdf, (bytes, bytearray, memoryview)):
                raise ValueError("Legacy source PDF is unavailable.")
            source_pdf = bytes(raw_pdf)
            if not source_pdf:
                raise ValueError("Legacy source PDF is empty.")
            ocr_content = CanonicalOcrContent.from_persisted(
                markdown=document["ocr_markdown"],
                blocks=document["ocr_blocks_json"],
            )

            rows = (
                connection.execute(
                    text(
                        "SELECT chunk_id, source_start, source_end, payload_json "
                        "FROM document_statement_extraction_parts "
                        "WHERE document_id = :document_id "
                        "ORDER BY source_start, source_end, chunk_id"
                    ),
                    {"document_id": document_id},
                )
                .mappings()
                .all()
            )
            tex_source = (
                connection.execute(
                    text(
                        "SELECT source_archive, source_sha256, source_fetch_status "
                        "FROM arxiv_document_sources WHERE document_id = :document_id"
                    ),
                    {"document_id": document_id},
                )
                .mappings()
                .one_or_none()
            )
    finally:
        engine.dispose()

    if not rows:
        raise ValueError("Legacy document has no saved LLM extraction parts.")

    parts: list[LegacyExtractionPart] = []
    previous_end = 0
    markdown = ocr_content.markdown
    for row in rows:
        chunk_id = row["chunk_id"]
        start = row["source_start"]
        end = row["source_end"]
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError("Legacy extraction chunk ID is invalid.")
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(end, int)
            or isinstance(end, bool)
            or start != previous_end
            or start < 0
            or start >= end
            or end > len(markdown)
        ):
            raise ValueError(
                f"Legacy extraction chunk {chunk_id!r} has invalid or non-contiguous "
                f"source bounds [{start!r}, {end!r})."
            )
        payload = as_normalized_extraction_payload(
            dict(_require_mapping(row["payload_json"], field="payload_json"))
        )
        parts.append(
            LegacyExtractionPart(
                chunk_id=chunk_id,
                source_start=start,
                source_end=end,
                payload=payload,
            )
        )
        previous_end = end
    if previous_end != len(markdown):
        raise ValueError(
            "Legacy extraction chunks do not cover the complete OCR Markdown; "
            f"covered={previous_end}, markdown_length={len(markdown)}."
        )

    tex_source_archive: bytes | None = None
    tex_source_sha256: str | None = None
    if tex_source is not None and tex_source["source_fetch_status"] == "downloaded":
        raw_archive = tex_source["source_archive"]
        if not isinstance(raw_archive, (bytes, bytearray, memoryview)):
            raise ValueError("Downloaded legacy TeX source archive is unavailable.")
        tex_source_archive = bytes(raw_archive)
        tex_source_sha256 = str(tex_source["source_sha256"])
        if _sha256_bytes(tex_source_archive) != tex_source_sha256:
            raise ValueError("Legacy TeX source archive SHA-256 does not match.")

    return LegacyDocument(
        document_id=document_id,
        title=str(document["title"]),
        original_filename=str(document["original_filename"]),
        source_pdf=source_pdf,
        ocr_content=ocr_content,
        extraction_parts=tuple(parts),
        tex_source_archive=tex_source_archive,
        tex_source_sha256=tex_source_sha256,
    )


def _extraction_stage(legacy: LegacyDocument) -> ExtractionStageResult:
    parts = tuple(
        ExtractionPart(
            part_name=f"{part.chunk_id}.json",
            source_chunk_id=part.chunk_id,
            source_text=legacy.ocr_content.markdown[
                part.source_start : part.source_end
            ],
            source_start=part.source_start,
            source_end=part.source_end,
            payload=part.payload,
            source_metadata={"recovered_from_legacy_checkpoint": True},
        )
        for part in legacy.extraction_parts
    )
    models = sorted({part.payload["model"] for part in legacy.extraction_parts})
    return ExtractionStageResult(
        summary={
            "provider": "legacy_checkpoint_replay",
            "model": ",".join(models),
            "prompt_file": "legacy_saved_payload",
            "processed": len(parts),
            "skipped": 0,
            "errors": 0,
        },
        parts=parts,
    )


async def build_recovery_projection(
    legacy: LegacyDocument,
    *,
    settings: Settings,
) -> RecoveryProjection:
    pdf_line_index = await asyncio.to_thread(build_pdf_line_index, legacy.source_pdf)
    layout_context = build_document_layout_context(
        document_id=str(legacy.document_id),
        markdown_text=legacy.ocr_content.markdown,
        ocr_blocks=legacy.ocr_content.borrow_blocks(),
        pdf_line_index=pdf_line_index,
    )
    tex_result = None
    if legacy.tex_source_archive is not None:
        tex_result = await asyncio.to_thread(
            _extract_source_archive,
            legacy.tex_source_archive,
            aux_compilation_enabled=settings.tex_aux_compilation_enabled,
            aux_timeout_seconds=settings.tex_aux_timeout_seconds,
        )
    result = await run_post_extraction_pipeline_async(
        document_id=str(legacy.document_id),
        markdown_text=legacy.ocr_content.markdown,
        layout_context=layout_context,
        config=StatementPipelineConfig(extraction_chunk_limit=30_000),
        extraction=_extraction_stage(legacy),
        tex_result=tex_result,
        reconciliation_policy=ReconciliationPolicy(),
        include_diagnostic_details=False,
        build_diagnostic_summary=True,
    )
    pipeline_statements = AppResolvedStatements.from_pipeline_payload(
        result.resolved_statements
    )
    statements, unlocated_count, omitted_proof_count = _publishable_statements(
        pipeline_statements
    )
    return RecoveryProjection(
        pdf_line_index=pdf_line_index,
        statements=statements,
        raw_payload=result.to_payload(),
        pipeline_statement_count=len(pipeline_statements.statement_rows()),
        unlocated_statement_count=unlocated_count,
        omitted_proof_count=omitted_proof_count,
    )


async def load_recovery_projection(
    legacy: LegacyDocument,
    replay_file: Path,
) -> RecoveryProjection:
    """Reload a previously completed deterministic replay for guarded apply."""

    raw_payload = await asyncio.to_thread(
        lambda: json.loads(replay_file.read_text(encoding="utf-8"))
    )
    if not isinstance(raw_payload, dict):
        raise ValueError("Recovery replay file must contain a JSON object.")
    resolved = raw_payload.get("resolved_statements")
    if not isinstance(resolved, dict):
        raise ValueError("Recovery replay file has no resolved_statements object.")
    selected_resolved = _select_replay_location_ranges(resolved)
    pipeline_statements = AppResolvedStatements.from_pipeline_payload(selected_resolved)
    statements, unlocated_count, omitted_proof_count = _publishable_statements(
        pipeline_statements
    )
    pdf_line_index = await asyncio.to_thread(build_pdf_line_index, legacy.source_pdf)
    return RecoveryProjection(
        pdf_line_index=pdf_line_index,
        statements=statements,
        raw_payload=raw_payload,
        pipeline_statement_count=len(pipeline_statements.statement_rows()),
        unlocated_statement_count=unlocated_count,
        omitted_proof_count=omitted_proof_count,
    )


def _publishable_statements(
    pipeline_statements: AppResolvedStatements,
) -> tuple[AppResolvedStatements, int, int]:
    """Project rows with one selected statement span into the compact app schema.

    The full replay remains in ``pipeline-replay.json``. The compact relational
    schema cannot represent unlocated rows, and a located statement must not be
    discarded merely because its optional proof remains unlocated.
    """

    payload = pipeline_statements.as_dict()
    raw_rows = payload["statements"]
    publishable_indices = {
        row["index"]
        for row in raw_rows
        if row.get("markdown_start_offset") is not None
        and row.get("markdown_end_offset") is not None
    }
    selected: list[dict[str, Any]] = []
    omitted_proof_count = 0
    for raw_row in raw_rows:
        if raw_row["index"] not in publishable_indices:
            continue
        row = dict(raw_row)
        if row.get("proof") is not None and (
            row.get("proof_markdown_start_offset") is None
            or row.get("proof_markdown_end_offset") is None
        ):
            row["proof"] = None
            for key in tuple(row):
                if key.startswith("proof_"):
                    row.pop(key)
            omitted_proof_count += 1
        references = row.get("references")
        if isinstance(references, list):
            row["references"] = [
                target for target in references if target in publishable_indices
            ]
        selected.append(row)
    return (
        AppResolvedStatements.from_pipeline_payload({"statements": selected}),
        len(raw_rows) - len(selected),
        omitted_proof_count,
    )


def _select_replay_location_ranges(resolved: dict[str, Any]) -> dict[str, Any]:
    """Promote old replay best-effort evidence through the production selector."""

    selected = deepcopy(resolved)
    rows = selected.get("statements")
    if not isinstance(rows, list):
        return selected
    for member_index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        statement_index = row.get("index")
        if not isinstance(statement_index, int) or isinstance(statement_index, bool):
            statement_index = member_index
        for prefix, field_name in (
            ("", "statement_location"),
            ("proof_", "proof_location"),
        ):
            start_field = f"{prefix}markdown_start_offset"
            end_field = f"{prefix}markdown_end_offset"
            if row.get(start_field) is not None or row.get(end_field) is not None:
                continue
            evidence = validate_statement_location_payload(
                row.get(field_name),
                statement_index=statement_index,
                field_name=field_name,
                canonical_offsets=None,
            )
            if evidence is None:
                continue
            candidates = tuple(
                location
                for location in evidence.text_locations
                if location.navigation and location.atomic_chunk_protection
            )
            if not candidates:
                continue
            chosen = min(
                candidates,
                key=lambda location: (
                    0 if location.role == "canonical" else 1,
                    location.source_order,
                    location.span.start,
                    location.span.end,
                ),
            )
            row[start_field] = chosen.span.start
            row[end_field] = chosen.span.end
    return selected


async def _target_snapshot(
    session: AsyncSession,
    *,
    document_id: UUID,
    lock: bool,
) -> tuple[Document, DocumentArtifact, int]:
    statement = select(Document).where(Document.id == document_id)
    if lock:
        statement = statement.with_for_update()
    document = await session.scalar(statement)
    if document is None:
        raise ValueError(f"Target document {document_id} was not found.")
    artifact = await session.get(DocumentArtifact, document_id)
    if artifact is None:
        raise ValueError(f"Target document {document_id} has no artifact row.")
    statement_count = await session.scalar(
        select(func.count())
        .select_from(DocumentStatement)
        .where(DocumentStatement.document_id == document_id)
    )
    return document, artifact, int(statement_count or 0)


def _validate_target(
    *,
    legacy: LegacyDocument,
    document: Document,
    artifact: DocumentArtifact,
    statement_count: int,
) -> None:
    source_pdf = artifact.source_pdf
    if not isinstance(source_pdf, bytes) or not source_pdf:
        raise ValueError("Target source PDF is unavailable.")
    if _sha256_bytes(source_pdf) != _sha256_bytes(legacy.source_pdf):
        raise ValueError("Target and legacy source PDFs do not have the same SHA-256.")
    if document.title != legacy.title:
        raise ValueError(
            f"Target title {document.title!r} differs from legacy title "
            f"{legacy.title!r}."
        )
    if document.status is not DocumentStatus.uploaded:
        raise ValueError(
            "Target document must still be in the uploaded state; "
            f"found {document.status}."
        )
    if (
        artifact.ocr_markdown is not None
        or artifact.ocr_blocks_json is not None
        or artifact.pdf_line_index_json is not None
        or artifact.pdf_line_index_version is not None
        or artifact.ocr_revision != 0
        or statement_count != 0
    ):
        raise ValueError(
            "Target document is no longer an empty post-squash record; refusing "
            "to overwrite newer derived data."
        )


async def validate_target(
    target_database_url: str,
    legacy: LegacyDocument,
) -> None:
    engine = create_async_engine(target_database_url, pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with factory() as session:
            document, artifact, statement_count = await _target_snapshot(
                session,
                document_id=legacy.document_id,
                lock=False,
            )
            _validate_target(
                legacy=legacy,
                document=document,
                artifact=artifact,
                statement_count=statement_count,
            )
    finally:
        await engine.dispose()


async def apply_recovery(
    *,
    target_database_url: str,
    legacy: LegacyDocument,
    projection: RecoveryProjection,
) -> tuple[int, int, int]:
    engine = create_async_engine(target_database_url, pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with factory() as session:
            async with session.begin():
                document, artifact, statement_count = await _target_snapshot(
                    session,
                    document_id=legacy.document_id,
                    lock=True,
                )
                _validate_target(
                    legacy=legacy,
                    document=document,
                    artifact=artifact,
                    statement_count=statement_count,
                )
                generation_id = document.pipeline_generation_id
                source = AlignmentSourceSnapshot(
                    pipeline_generation_id=generation_id,
                    content=legacy.ocr_content,
                )
                state = DocumentPipelineStateService(session)
                await state.store_ocr_success(
                    document_id=legacy.document_id,
                    expected_generation_id=generation_id,
                    source=source,
                    pdf_line_index=projection.pdf_line_index,
                )
                await session.refresh(artifact)
                ocr_revision = artifact.ocr_revision
                alignment = (
                    await AlignmentIndexRebuilder().rebuild_alignment_from_source(
                        source=AlignmentPageBuildSource(
                            document_id=legacy.document_id,
                            source=source,
                            pdf_line_index=projection.pdf_line_index,
                            ocr_revision=ocr_revision,
                        ),
                        session=session,
                        commit_on_success=False,
                    )
                )
                await state.update_status(
                    legacy.document_id,
                    DocumentStatus.statements_pending,
                    expected_generation_id=generation_id,
                )
                await state.store_statement_success(
                    document_id=legacy.document_id,
                    expected_generation_id=generation_id,
                    app_resolved_statements=projection.statements,
                    ocr_markdown=legacy.ocr_content.markdown,
                    expected_ocr_revision=ocr_revision,
                    status=DocumentStatus.statements_ready,
                )
                published_count = len(projection.statements.statement_rows())
                return published_count, alignment.page_count, ocr_revision
    finally:
        await engine.dispose()


def write_recovery_artifacts(
    output_directory: Path,
    *,
    legacy: LegacyDocument,
    projection: RecoveryProjection,
) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    raw_parts = [
        {
            "chunk_id": part.chunk_id,
            "source_start": part.source_start,
            "source_end": part.source_end,
            "payload": part.payload,
        }
        for part in legacy.extraction_parts
    ]
    replay_statements = projection.raw_payload["resolved_statements"]
    recovered_statements = projection.statements.as_dict()
    raw_statement_count = sum(
        len(part.payload["response"]) for part in legacy.extraction_parts
    )
    _atomic_text(output_directory / "ocr.md", legacy.ocr_content.markdown)
    _atomic_json(output_directory / "llm-extraction-parts.json", raw_parts)
    _atomic_json(
        output_directory / "resolved-statements-current-all.json",
        replay_statements,
    )
    _atomic_json(
        output_directory / "resolved-statements-current.json",
        replay_statements,
    )
    _atomic_json(
        output_directory / "resolved-statements-publishable.json",
        recovered_statements,
    )
    _atomic_json(output_directory / "pipeline-replay.json", projection.raw_payload)
    _atomic_json(
        output_directory / "manifest.json",
        {
            "document_id": str(legacy.document_id),
            "title": legacy.title,
            "original_filename": legacy.original_filename,
            "source_pdf_sha256": _sha256_bytes(legacy.source_pdf),
            "ocr_markdown_sha256": _sha256_text(legacy.ocr_content.markdown),
            "ocr_markdown_chars": len(legacy.ocr_content.markdown),
            "ocr_page_count": len(legacy.ocr_content.borrow_blocks()),
            "legacy_extraction_part_count": len(legacy.extraction_parts),
            "legacy_llm_statement_count": raw_statement_count,
            "legacy_tex_source_sha256": legacy.tex_source_sha256,
            "current_pipeline_statement_count": projection.pipeline_statement_count,
            "current_publishable_statement_count": len(
                projection.statements.statement_rows()
            ),
            "unlocated_statement_count": projection.unlocated_statement_count,
            "omitted_unlocated_proof_count": projection.omitted_proof_count,
            "pdf_page_count": len(projection.pdf_line_index.pages),
        },
    )


def _target_database_url(settings: Settings, override: str | None) -> str:
    value = override or settings.database_url
    if value.startswith("postgresql+psycopg://"):
        return value.replace("postgresql+psycopg://", "postgresql+asyncpg://", 1)
    return value


def _display_database(value: str) -> str:
    try:
        parsed = make_url(value)
    except Exception:
        return "configured database"
    return parsed.database or "configured database"


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document_id", type=UUID)
    parser.add_argument(
        "--source-database-url",
        default=DEFAULT_SOURCE_DATABASE_URL,
        help="Legacy staging database URL.",
    )
    parser.add_argument(
        "--target-database-url",
        default=None,
        help="Current async database URL; defaults to application settings.",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=None,
        help="Recovery artifact directory.",
    )
    parser.add_argument(
        "--replay-file",
        type=Path,
        default=None,
        help="Previously validated pipeline-replay.json to reuse during apply.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Atomically publish the recovery after validation.",
    )
    return parser.parse_args(argv)


async def _run(args: argparse.Namespace) -> int:
    settings = Settings()
    target_url = _target_database_url(settings, args.target_database_url)
    legacy = await asyncio.to_thread(
        load_legacy_document,
        args.source_database_url,
        args.document_id,
    )
    await validate_target(target_url, legacy)
    projection = (
        await load_recovery_projection(legacy, args.replay_file)
        if args.replay_file is not None
        else await build_recovery_projection(legacy, settings=settings)
    )
    output_directory = args.output_directory or (
        DEFAULT_OUTPUT_ROOT / str(legacy.document_id)
    )
    await asyncio.to_thread(
        write_recovery_artifacts,
        output_directory,
        legacy=legacy,
        projection=projection,
    )

    raw_count = sum(len(part.payload["response"]) for part in legacy.extraction_parts)
    published_count = len(projection.statements.statement_rows())
    print(
        json.dumps(
            {
                "mode": "apply" if args.apply else "dry_run",
                "document_id": str(legacy.document_id),
                "target_database": _display_database(target_url),
                "ocr_markdown_chars": len(legacy.ocr_content.markdown),
                "ocr_pages": len(legacy.ocr_content.borrow_blocks()),
                "legacy_extraction_parts": len(legacy.extraction_parts),
                "legacy_llm_statements": raw_count,
                "current_pipeline_statements": projection.pipeline_statement_count,
                "current_publishable_statements": published_count,
                "unlocated_statements": projection.unlocated_statement_count,
                "unlocated_proofs": projection.omitted_proof_count,
                "output_directory": str(output_directory.resolve()),
            },
            indent=2,
        )
    )
    if not args.apply:
        return 0

    final_count, alignment_pages, ocr_revision = await apply_recovery(
        target_database_url=target_url,
        legacy=legacy,
        projection=projection,
    )
    print(
        json.dumps(
            {
                "recovery": "committed",
                "document_id": str(legacy.document_id),
                "published_statements": final_count,
                "alignment_pages": alignment_pages,
                "ocr_revision": ocr_revision,
                "status": DocumentStatus.statements_ready,
            },
            indent=2,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_run(_parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
