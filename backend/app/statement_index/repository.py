from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from typing import Any, cast
from uuid import UUID

from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from app.statement_index.schemas import StatementIndexRecord
from app.db.sanitization import strip_nul_chars
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)


def _canonical_json_sha256(payload: Any) -> str | None:
    if payload is None:
        return None
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) else None


def _str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _list_or_none(value: Any) -> list[Any] | None:
    return value if isinstance(value, list) else None


def _dict_or_none(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _offset_value(payload: Any, field_name: str) -> int | None:
    if not isinstance(payload, dict):
        return None
    return _int_or_none(payload.get(field_name))


def _offset_dict(start: int | None, end: int | None) -> dict[str, int | None]:
    return {"start": start, "end": end}


def _optional_offset_dict(
    start: int | None,
    end: int | None,
) -> dict[str, int | None] | None:
    if start is None and end is None:
        return None
    return _offset_dict(start, end)


def _statement_text(statement: dict[str, Any]) -> str:
    raw_statement = statement.get("statement")
    if isinstance(raw_statement, str):
        return raw_statement
    content = statement.get("content")
    return content if isinstance(content, str) else ""


def _build_label_rows(
    *,
    document_id: UUID,
    statement: DocumentStatement,
) -> list[DocumentStatementLabel]:
    normalized_statement_type = normalize_type(statement.statement_type)
    if not normalized_statement_type:
        return []

    rows: list[DocumentStatementLabel] = []
    seen: set[tuple[str, str, str]] = set()
    for label_kind, raw_label in (
        ("author_label", statement.author_label),
        ("system_number", statement.system_number),
    ):
        normalized_label = normalize_label_canonical(raw_label)
        if not normalized_label:
            continue
        key = (label_kind, normalized_statement_type, normalized_label)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            DocumentStatementLabel(
                document_id=document_id,
                label_kind=label_kind,
                normalized_type=normalized_statement_type,
                normalized_label=normalized_label,
                statement=statement,
            )
        )
    return rows


class StatementIndexRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def delete_for_document(self, *, document_id: UUID) -> None:
        await self.session.execute(
            delete(DocumentStatementLabel).where(
                DocumentStatementLabel.document_id == document_id
            )
        )
        await self.session.execute(
            delete(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )
        await self.session.flush()

    async def replace_for_document(
        self,
        *,
        document_id: UUID,
        resolved_statements_json: dict[str, Any],
    ) -> list[DocumentStatement]:
        sanitized_resolved_statements_json = strip_nul_chars(resolved_statements_json)
        if not isinstance(sanitized_resolved_statements_json, dict):
            raise ValueError("Resolved statements JSON must be a dictionary.")
        resolved_statements_json = cast(
            dict[str, Any],
            sanitized_resolved_statements_json,
        )

        await self.session.execute(
            delete(DocumentStatementLabel).where(
                DocumentStatementLabel.document_id == document_id
            )
        )
        await self.session.execute(
            delete(DocumentStatement).where(
                DocumentStatement.document_id == document_id
            )
        )

        source_hash = _canonical_json_sha256(resolved_statements_json)
        rows: list[DocumentStatement] = []
        raw_statements = resolved_statements_json.get("statements")
        if not isinstance(raw_statements, list):
            await self.session.flush()
            return rows

        for fallback_index, raw_statement in enumerate(raw_statements):
            if not isinstance(raw_statement, dict):
                continue
            source_offsets = raw_statement.get("source_offsets")
            document_offsets = raw_statement.get("document_offsets")
            proof_source_offsets = raw_statement.get("proof_source_offsets")
            proof_document_offsets = raw_statement.get("proof_document_offsets")
            statement_index = _int_or_none(raw_statement.get("index"))
            row = DocumentStatement(
                document_id=document_id,
                statement_index=(
                    statement_index if statement_index is not None else fallback_index
                ),
                part_file=_str_or_none(raw_statement.get("part_file")),
                part_statement_index=_int_or_none(
                    raw_statement.get("part_statement_index")
                ),
                statement_type=_str_or_none(raw_statement.get("type")),
                author_label=_str_or_none(raw_statement.get("author_label")),
                system_number=_str_or_none(raw_statement.get("system_number")),
                statement_text=_statement_text(raw_statement),
                proof_text=_str_or_none(raw_statement.get("proof")),
                source_chunk=_str_or_none(raw_statement.get("source_chunk")),
                source_start_offset=_offset_value(source_offsets, "start"),
                source_end_offset=_offset_value(source_offsets, "end"),
                document_start_offset=_offset_value(document_offsets, "start"),
                document_end_offset=_offset_value(document_offsets, "end"),
                highlight_regions_json=_list_or_none(
                    raw_statement.get("highlight_regions")
                ),
                line_regions_json=_list_or_none(raw_statement.get("line_regions")),
                proof_source_start_offset=_offset_value(proof_source_offsets, "start"),
                proof_source_end_offset=_offset_value(proof_source_offsets, "end"),
                proof_document_start_offset=_offset_value(
                    proof_document_offsets, "start"
                ),
                proof_document_end_offset=_offset_value(proof_document_offsets, "end"),
                proof_highlight_regions_json=_list_or_none(
                    raw_statement.get("proof_highlight_regions")
                ),
                proof_line_regions_json=_list_or_none(
                    raw_statement.get("proof_line_regions")
                ),
                equations_json=_list_or_none(raw_statement.get("equations")),
                references_json=_list_or_none(raw_statement.get("references")),
                used_by_json=_list_or_none(raw_statement.get("used_by")),
                programmatic_references_json=_list_or_none(
                    raw_statement.get("programmatic_references")
                ),
                reference_audit_json=_dict_or_none(
                    raw_statement.get("reference_audit")
                ),
                source_resolved_statements_sha256=source_hash,
            )
            row.labels = _build_label_rows(document_id=document_id, statement=row)
            self.session.add(row)
            rows.append(row)

        await self.session.flush()
        return rows

    async def get_statement(
        self,
        *,
        document_id: UUID,
        statement_index: int,
    ) -> DocumentStatement | None:
        return await self.session.scalar(
            select(DocumentStatement)
            .options(selectinload(DocumentStatement.labels))
            .where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == statement_index,
            )
        )

    async def find_by_label(
        self,
        *,
        document_id: UUID,
        statement_type: str,
        label: str,
    ) -> list[DocumentStatement]:
        normalized_type = normalize_type(statement_type)
        normalized_label = normalize_label_canonical(label)
        if not normalized_type or not normalized_label:
            return []

        result = await self.session.scalars(
            select(DocumentStatement)
            .join(DocumentStatementLabel)
            .options(selectinload(DocumentStatement.labels))
            .where(
                DocumentStatement.document_id == document_id,
                DocumentStatementLabel.document_id == document_id,
                DocumentStatementLabel.normalized_type == normalized_type,
                DocumentStatementLabel.normalized_label == normalized_label,
            )
            .order_by(DocumentStatement.statement_index.asc())
        )
        return list(result.unique().all())

    async def find_overlapping_offsets(
        self,
        *,
        document_id: UUID,
        start: int,
        end: int,
    ) -> list[DocumentStatement]:
        if end < start:
            raise ValueError(
                "Selection end offset must be greater than or equal to start."
            )

        statement_overlap = and_(
            DocumentStatement.document_start_offset.is_not(None),
            DocumentStatement.document_end_offset.is_not(None),
            DocumentStatement.document_start_offset < end,
            DocumentStatement.document_end_offset > start,
        )
        proof_overlap = and_(
            DocumentStatement.proof_document_start_offset.is_not(None),
            DocumentStatement.proof_document_end_offset.is_not(None),
            DocumentStatement.proof_document_start_offset < end,
            DocumentStatement.proof_document_end_offset > start,
        )
        result = await self.session.scalars(
            select(DocumentStatement)
            .options(selectinload(DocumentStatement.labels))
            .where(
                DocumentStatement.document_id == document_id,
                or_(statement_overlap, proof_overlap),
            )
            .order_by(
                func.coalesce(
                    DocumentStatement.document_start_offset,
                    DocumentStatement.proof_document_start_offset,
                ).asc(),
                DocumentStatement.statement_index.asc(),
            )
        )
        return list(result.all())

    async def list_by_document(
        self,
        *,
        document_id: UUID,
        limit: int = 100,
        offset: int = 0,
    ) -> list[DocumentStatement]:
        result = await self.session.scalars(
            select(DocumentStatement)
            .options(selectinload(DocumentStatement.labels))
            .where(DocumentStatement.document_id == document_id)
            .order_by(DocumentStatement.statement_index.asc())
            .offset(max(offset, 0))
            .limit(max(limit, 0))
        )
        return list(result.all())

    async def list_payload_statements(
        self,
        *,
        document_id: UUID,
    ) -> list[dict[str, Any]]:
        result = await self.session.scalars(
            select(DocumentStatement)
            .where(DocumentStatement.document_id == document_id)
            .order_by(DocumentStatement.statement_index.asc())
        )
        return serialize_statement_payload_records(result.all())


def serialize_statement_index_record(
    statement: DocumentStatement,
) -> StatementIndexRecord:
    labels = [
        {
            "kind": label.label_kind,
            "type": label.normalized_type,
            "label": label.normalized_label,
        }
        for label in sorted(
            statement.labels,
            key=lambda item: (
                item.label_kind,
                item.normalized_type,
                item.normalized_label,
            ),
        )
    ]
    return StatementIndexRecord(
        id=statement.id,
        document_id=UUID(str(statement.document_id)),
        statement_index=statement.statement_index,
        statement_type=statement.statement_type,
        author_label=statement.author_label,
        system_number=statement.system_number,
        part_file=statement.part_file,
        part_statement_index=statement.part_statement_index,
        statement_text=statement.statement_text,
        proof_text=statement.proof_text,
        labels=labels,
        source_offsets=_offset_dict(
            statement.source_start_offset, statement.source_end_offset
        ),
        document_offsets=_offset_dict(
            statement.document_start_offset, statement.document_end_offset
        ),
        highlight_regions=statement.highlight_regions_json or [],
        line_regions=statement.line_regions_json or [],
        proof_source_offsets=_optional_offset_dict(
            statement.proof_source_start_offset, statement.proof_source_end_offset
        ),
        proof_document_offsets=_optional_offset_dict(
            statement.proof_document_start_offset, statement.proof_document_end_offset
        ),
        proof_highlight_regions=statement.proof_highlight_regions_json or [],
        proof_line_regions=statement.proof_line_regions_json or [],
        equations=statement.equations_json or [],
        references=statement.references_json or [],
        used_by=statement.used_by_json or [],
    )


def serialize_statement_index_records(
    statements: Sequence[DocumentStatement],
) -> list[StatementIndexRecord]:
    return [serialize_statement_index_record(statement) for statement in statements]


def serialize_statement_payload(statement: DocumentStatement) -> dict[str, Any]:
    return {
        "index": statement.statement_index,
        "type": statement.statement_type,
        "author_label": statement.author_label,
        "system_number": statement.system_number,
        "statement": statement.statement_text,
        "proof": statement.proof_text,
        "part_file": statement.part_file,
        "part_statement_index": statement.part_statement_index,
        "source_chunk": statement.source_chunk,
        "source_offsets": _offset_dict(
            statement.source_start_offset, statement.source_end_offset
        ),
        "document_offsets": _offset_dict(
            statement.document_start_offset, statement.document_end_offset
        ),
        "highlight_regions": statement.highlight_regions_json or [],
        "line_regions": statement.line_regions_json or [],
        "proof_source_offsets": _optional_offset_dict(
            statement.proof_source_start_offset, statement.proof_source_end_offset
        ),
        "proof_document_offsets": _optional_offset_dict(
            statement.proof_document_start_offset, statement.proof_document_end_offset
        ),
        "proof_highlight_regions": statement.proof_highlight_regions_json or [],
        "proof_line_regions": statement.proof_line_regions_json or [],
        "equations": statement.equations_json or [],
        "references": statement.references_json or [],
        "used_by": statement.used_by_json or [],
        "programmatic_references": statement.programmatic_references_json or [],
        "reference_audit": statement.reference_audit_json or {},
    }


def serialize_statement_payload_records(
    statements: Sequence[DocumentStatement],
) -> list[dict[str, Any]]:
    return [serialize_statement_payload(statement) for statement in statements]
