from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
import hashlib
import json
import re
from typing import Any
from uuid import UUID

from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.region_geometry import (
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    page_indices_from_app_regions,
)
from app.documents.models import Document
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from app.statement_index.names import (
    require_statement_display_name_from_parts,
    statement_display_name_from_parts,
)
from app.statement_index.sanitization import sanitize_resolved_statements_for_app
from app.statement_index.schemas import (
    DocumentStatementIndexRecord,
    StatementCatalogRecord,
    StatementIndexRecord,
)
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


def _strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _list_of_strings_or_none(value: Any) -> list[str] | None:
    if not isinstance(value, list):
        return None
    return [item for item in value if isinstance(item, str)]


def _list_of_ints(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    return [item for item in value if _strict_int_or_none(item) is not None]


def _list_of_dicts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _offset_value(payload: Any, field_name: str) -> int | None:
    if not isinstance(payload, dict):
        return None
    return _int_or_none(payload.get(field_name))


def _line_starts(markdown_text: str) -> list[int]:
    return [0] + [match.end() for match in re.finditer(r"\n", markdown_text)]


def _line_number_for_offset(line_starts: list[int], offset: int) -> int:
    return bisect_right(line_starts, max(0, offset)) or 1


def _span_line_numbers(
    *,
    line_starts: list[int] | None,
    start: int | None,
    end: int | None,
) -> tuple[int | None, int | None]:
    if line_starts is None or start is None or end is None:
        return None, None
    start_line = _line_number_for_offset(line_starts, start)
    end_line = _line_number_for_offset(line_starts, max(start, end - 1))
    return start_line, end_line


def _page_bounds(page_indices: list[int]) -> tuple[int | None, int | None]:
    return (
        page_indices[0] if page_indices else None,
        page_indices[-1] if page_indices else None,
    )


def _statement_text(statement: dict[str, Any]) -> str:
    raw_statement = statement.get("statement")
    if isinstance(raw_statement, str):
        return raw_statement
    content = statement.get("content")
    return content if isinstance(content, str) else ""


def _dedupe_names(values: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _dedupe_ints(values: list[int]) -> list[int]:
    output: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _labels_for_statement(statement: DocumentStatement) -> list[dict[str, str]]:
    return [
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


def _aliases_from_parts(
    *,
    display_name: str | None,
    author_label: str | None,
    system_number: str | None,
    labels: Sequence[str],
) -> list[str]:
    values: list[str] = []
    for value in (display_name, author_label, system_number, *labels):
        if isinstance(value, str) and value:
            values.append(value)
    return _dedupe_names(values)


def _statement_index_map(
    statements: Sequence[DocumentStatement],
) -> dict[int, DocumentStatement]:
    return {statement.statement_index: statement for statement in statements}


def _reference_pointer_indices(raw_references: Any) -> list[int]:
    if not isinstance(raw_references, list):
        return []
    indices: list[int] = []
    for reference in raw_references:
        direct_index = _strict_int_or_none(reference)
        if direct_index is not None:
            indices.append(direct_index)
            continue
        if not isinstance(reference, dict):
            continue
        resolved_index = _strict_int_or_none(reference.get("resolved_index"))
        if resolved_index is not None:
            indices.append(resolved_index)
    return _dedupe_ints(indices)


def _stored_pointer_indices(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    return _dedupe_ints(
        [item for item in value if _strict_int_or_none(item) is not None]
    )


def _known_pointer_indices(value: Any, known_indices: set[int]) -> list[int]:
    return [
        pointer_index
        for pointer_index in _stored_pointer_indices(value)
        if pointer_index in known_indices
    ]


def _non_empty_text_column(column: Any):
    return func.length(func.trim(func.coalesce(column, ""))) > 0


def _app_named_statement_filter():
    return and_(
        _non_empty_text_column(DocumentStatement.statement_type),
        or_(
            _non_empty_text_column(DocumentStatement.author_label),
            _non_empty_text_column(DocumentStatement.system_number),
        ),
    )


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
        ocr_markdown: str | None = None,
    ) -> list[DocumentStatement]:
        resolved_statements_json = sanitize_resolved_statements_for_app(
            resolved_statements_json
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

        if ocr_markdown is None:
            from app.documents.models import DocumentArtifact

            artifact = await self.session.get(DocumentArtifact, document_id)
            if artifact is not None and isinstance(artifact.ocr_markdown, str):
                ocr_markdown = artifact.ocr_markdown
        line_starts = (
            _line_starts(ocr_markdown) if isinstance(ocr_markdown, str) else None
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
            statement_type = _str_or_none(raw_statement.get("type"))
            author_label = _str_or_none(raw_statement.get("author_label"))
            system_number = _str_or_none(raw_statement.get("system_number"))
            if (
                statement_display_name_from_parts(
                    statement_type,
                    author_label,
                    system_number,
                )
                is None
            ):
                continue
            document_offsets = raw_statement.get("document_offsets")
            proof_document_offsets = raw_statement.get("proof_document_offsets")
            statement_index = _int_or_none(raw_statement.get("index"))
            markdown_start_offset = (
                _int_or_none(raw_statement.get("markdown_start_offset"))
                if "markdown_start_offset" in raw_statement
                else _offset_value(document_offsets, "start")
            )
            markdown_end_offset = (
                _int_or_none(raw_statement.get("markdown_end_offset"))
                if "markdown_end_offset" in raw_statement
                else _offset_value(document_offsets, "end")
            )
            markdown_start_line, markdown_end_line = _span_line_numbers(
                line_starts=line_starts,
                start=markdown_start_offset,
                end=markdown_end_offset,
            )
            if markdown_start_line is None:
                markdown_start_line = _int_or_none(
                    raw_statement.get("markdown_start_line")
                )
            if markdown_end_line is None:
                markdown_end_line = _int_or_none(raw_statement.get("markdown_end_line"))

            pdf_regions = normalize_pdf_regions_for_app(
                _list_of_dicts(
                    raw_statement.get("pdf_regions")
                    if "pdf_regions" in raw_statement
                    else raw_statement.get("highlight_regions")
                )
            )
            line_regions = normalize_line_regions_for_app(
                _list_of_dicts(raw_statement.get("line_regions"))
            )
            page_indices = page_indices_from_app_regions(pdf_regions, line_regions)
            page_start_index, page_end_index = _page_bounds(page_indices)

            proof_markdown_start_offset = (
                _int_or_none(raw_statement.get("proof_markdown_start_offset"))
                if "proof_markdown_start_offset" in raw_statement
                else _offset_value(proof_document_offsets, "start")
            )
            proof_markdown_end_offset = (
                _int_or_none(raw_statement.get("proof_markdown_end_offset"))
                if "proof_markdown_end_offset" in raw_statement
                else _offset_value(proof_document_offsets, "end")
            )
            proof_markdown_start_line, proof_markdown_end_line = _span_line_numbers(
                line_starts=line_starts,
                start=proof_markdown_start_offset,
                end=proof_markdown_end_offset,
            )
            if proof_markdown_start_line is None:
                proof_markdown_start_line = _int_or_none(
                    raw_statement.get("proof_markdown_start_line")
                )
            if proof_markdown_end_line is None:
                proof_markdown_end_line = _int_or_none(
                    raw_statement.get("proof_markdown_end_line")
                )
            proof_pdf_regions = normalize_pdf_regions_for_app(
                _list_of_dicts(
                    raw_statement.get("proof_pdf_regions")
                    if "proof_pdf_regions" in raw_statement
                    else raw_statement.get("proof_highlight_regions")
                )
            )
            proof_line_regions = normalize_line_regions_for_app(
                _list_of_dicts(raw_statement.get("proof_line_regions"))
            )
            proof_page_indices = page_indices_from_app_regions(
                proof_pdf_regions, proof_line_regions
            )
            proof_page_start_index, proof_page_end_index = _page_bounds(
                proof_page_indices
            )
            row = DocumentStatement(
                document_id=document_id,
                statement_index=(
                    statement_index if statement_index is not None else fallback_index
                ),
                statement_type=statement_type,
                author_label=author_label,
                system_number=system_number,
                statement_text=_statement_text(raw_statement),
                proof_text=_str_or_none(raw_statement.get("proof")),
                markdown_start_offset=markdown_start_offset,
                markdown_end_offset=markdown_end_offset,
                markdown_start_line=markdown_start_line,
                markdown_end_line=markdown_end_line,
                page_start_index=page_start_index,
                page_end_index=page_end_index,
                page_indices_json=page_indices,
                pdf_regions_json=pdf_regions,
                line_regions_json=line_regions,
                proof_markdown_start_offset=proof_markdown_start_offset,
                proof_markdown_end_offset=proof_markdown_end_offset,
                proof_markdown_start_line=proof_markdown_start_line,
                proof_markdown_end_line=proof_markdown_end_line,
                proof_page_start_index=proof_page_start_index,
                proof_page_end_index=proof_page_end_index,
                proof_page_indices_json=proof_page_indices,
                proof_pdf_regions_json=proof_pdf_regions,
                proof_line_regions_json=proof_line_regions,
                equations=_list_of_strings_or_none(raw_statement.get("equations")),
                references=_reference_pointer_indices(raw_statement.get("references")),
                used_by=[],
                source_resolved_statements_sha256=source_hash,
            )
            row.labels = _build_label_rows(document_id=document_id, statement=row)
            self.session.add(row)
            rows.append(row)

        row_by_index = _statement_index_map(rows)
        known_indices = set(row_by_index)
        for row in rows:
            row.references = _known_pointer_indices(
                row.references,
                known_indices,
            )
            row.used_by = []

        for source in rows:
            for target_index in _stored_pointer_indices(source.references):
                target = row_by_index.get(target_index)
                if target is None:
                    continue
                target.used_by = _dedupe_ints(
                    [
                        *_stored_pointer_indices(target.used_by),
                        source.statement_index,
                    ]
                )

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
                _app_named_statement_filter(),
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
                _app_named_statement_filter(),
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
            DocumentStatement.markdown_start_offset.is_not(None),
            DocumentStatement.markdown_end_offset.is_not(None),
            DocumentStatement.markdown_start_offset < end,
            DocumentStatement.markdown_end_offset > start,
        )
        proof_overlap = and_(
            DocumentStatement.proof_markdown_start_offset.is_not(None),
            DocumentStatement.proof_markdown_end_offset.is_not(None),
            DocumentStatement.proof_markdown_start_offset < end,
            DocumentStatement.proof_markdown_end_offset > start,
        )
        result = await self.session.scalars(
            select(DocumentStatement)
            .options(selectinload(DocumentStatement.labels))
            .where(
                DocumentStatement.document_id == document_id,
                _app_named_statement_filter(),
                or_(statement_overlap, proof_overlap),
            )
            .order_by(
                func.coalesce(
                    DocumentStatement.markdown_start_offset,
                    DocumentStatement.proof_markdown_start_offset,
                ).asc(),
                DocumentStatement.statement_index.asc(),
            )
        )
        return list(result.all())

    async def list_all_by_document(
        self,
        *,
        document_id: UUID,
    ) -> list[DocumentStatement]:
        result = await self.session.scalars(
            select(DocumentStatement)
            .options(selectinload(DocumentStatement.labels))
            .where(DocumentStatement.document_id == document_id)
            .where(_app_named_statement_filter())
            .order_by(DocumentStatement.statement_index.asc())
        )
        return list(result.all())

    async def list_catalog_by_document(
        self,
        *,
        document_id: UUID,
    ) -> list[StatementCatalogRecord]:
        result = await self.session.execute(
            select(
                DocumentStatement.id,
                DocumentStatement.document_id,
                DocumentStatement.statement_index,
                DocumentStatement.statement_type,
                DocumentStatement.author_label,
                DocumentStatement.system_number,
            )
            .where(DocumentStatement.document_id == document_id)
            .where(_app_named_statement_filter())
            .order_by(DocumentStatement.statement_index.asc())
        )
        rows = list(result.all())
        if not rows:
            return []

        statement_id_to_index = {row.id: row.statement_index for row in rows}
        statement_ids = list(statement_id_to_index)
        label_result = await self.session.execute(
            select(
                DocumentStatementLabel.document_statement_id,
                DocumentStatementLabel.normalized_label,
            )
            .where(DocumentStatementLabel.document_statement_id.in_(statement_ids))
            .order_by(
                DocumentStatementLabel.label_kind.asc(),
                DocumentStatementLabel.normalized_type.asc(),
                DocumentStatementLabel.normalized_label.asc(),
            )
        )
        labels_by_statement_index: dict[int, list[str]] = {}
        for statement_id, normalized_label in label_result.all():
            if not isinstance(normalized_label, str):
                continue
            statement_index = statement_id_to_index.get(statement_id)
            if statement_index is None:
                continue
            labels_by_statement_index.setdefault(statement_index, []).append(
                normalized_label
            )

        output: list[StatementCatalogRecord] = []
        for row in rows:
            name = require_statement_display_name_from_parts(
                row.statement_type,
                row.author_label,
                row.system_number,
            )
            output.append(
                StatementCatalogRecord(
                    document_id=UUID(str(row.document_id)),
                    statement_index=row.statement_index,
                    name=name,
                    statement_type=row.statement_type,
                    author_label=row.author_label,
                    system_number=row.system_number,
                    aliases=_aliases_from_parts(
                        display_name=name,
                        author_label=row.author_label,
                        system_number=row.system_number,
                        labels=labels_by_statement_index.get(row.statement_index, []),
                    ),
                )
            )
        return output

    async def list_by_indices(
        self,
        *,
        document_id: UUID,
        statement_indices: Sequence[int],
    ) -> list[DocumentStatement]:
        indices = list(dict.fromkeys(statement_indices))
        if not indices:
            return []
        result = await self.session.scalars(
            select(DocumentStatement)
            .options(selectinload(DocumentStatement.labels))
            .where(
                DocumentStatement.document_id == document_id,
                _app_named_statement_filter(),
                DocumentStatement.statement_index.in_(indices),
            )
            .order_by(DocumentStatement.statement_index.asc())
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
            .where(_app_named_statement_filter())
            .order_by(DocumentStatement.statement_index.asc())
        )
        return serialize_statement_payload_records(result.all())

    async def list_document_statement_records(
        self,
        *,
        document_id: UUID,
    ) -> list[DocumentStatementIndexRecord]:
        stmt = (
            select(Document.title, DocumentStatement)
            .join(Document, Document.id == DocumentStatement.document_id)
            .options(selectinload(DocumentStatement.labels))
            .where(DocumentStatement.document_id == document_id)
            .where(_app_named_statement_filter())
            .order_by(DocumentStatement.statement_index.asc())
        )

        rows = await self.session.execute(stmt)
        return [
            DocumentStatementIndexRecord(
                document_title=title,
                statement=serialize_statement_index_record(statement),
            )
            for title, statement in rows.unique().all()
        ]


def serialize_statement_index_record(
    statement: DocumentStatement,
) -> StatementIndexRecord:
    labels = _labels_for_statement(statement)
    return StatementIndexRecord(
        id=statement.id,
        document_id=UUID(str(statement.document_id)),
        statement_index=statement.statement_index,
        statement_type=statement.statement_type,
        author_label=statement.author_label,
        system_number=statement.system_number,
        statement_text=statement.statement_text,
        proof_text=statement.proof_text,
        labels=labels,
        markdown_start_offset=statement.markdown_start_offset,
        markdown_end_offset=statement.markdown_end_offset,
        markdown_start_line=statement.markdown_start_line,
        markdown_end_line=statement.markdown_end_line,
        page_start_index=statement.page_start_index,
        page_end_index=statement.page_end_index,
        page_indices=_list_of_ints(statement.page_indices_json),
        pdf_regions=normalize_pdf_regions_for_app(statement.pdf_regions_json),
        line_regions=normalize_line_regions_for_app(statement.line_regions_json),
        proof_markdown_start_offset=statement.proof_markdown_start_offset,
        proof_markdown_end_offset=statement.proof_markdown_end_offset,
        proof_markdown_start_line=statement.proof_markdown_start_line,
        proof_markdown_end_line=statement.proof_markdown_end_line,
        proof_page_start_index=statement.proof_page_start_index,
        proof_page_end_index=statement.proof_page_end_index,
        proof_page_indices=_list_of_ints(statement.proof_page_indices_json),
        proof_pdf_regions=normalize_pdf_regions_for_app(
            statement.proof_pdf_regions_json
        ),
        proof_line_regions=normalize_line_regions_for_app(
            statement.proof_line_regions_json
        ),
        equations=statement.equations or [],
        references=_stored_pointer_indices(statement.references),
        used_by=_stored_pointer_indices(statement.used_by),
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
        "markdown_start_offset": statement.markdown_start_offset,
        "markdown_end_offset": statement.markdown_end_offset,
        "markdown_start_line": statement.markdown_start_line,
        "markdown_end_line": statement.markdown_end_line,
        "page_start_index": statement.page_start_index,
        "page_end_index": statement.page_end_index,
        "page_indices": _list_of_ints(statement.page_indices_json),
        "pdf_regions": normalize_pdf_regions_for_app(statement.pdf_regions_json),
        "line_regions": normalize_line_regions_for_app(statement.line_regions_json),
        "proof_markdown_start_offset": statement.proof_markdown_start_offset,
        "proof_markdown_end_offset": statement.proof_markdown_end_offset,
        "proof_markdown_start_line": statement.proof_markdown_start_line,
        "proof_markdown_end_line": statement.proof_markdown_end_line,
        "proof_page_start_index": statement.proof_page_start_index,
        "proof_page_end_index": statement.proof_page_end_index,
        "proof_page_indices": _list_of_ints(statement.proof_page_indices_json),
        "proof_pdf_regions": normalize_pdf_regions_for_app(
            statement.proof_pdf_regions_json
        ),
        "proof_line_regions": normalize_line_regions_for_app(
            statement.proof_line_regions_json
        ),
        "equations": statement.equations or [],
        "references": _stored_pointer_indices(statement.references),
        "used_by": _stored_pointer_indices(statement.used_by),
    }


def serialize_statement_payload_records(
    statements: Sequence[DocumentStatement],
) -> list[dict[str, Any]]:
    return [serialize_statement_payload(statement) for statement in statements]
