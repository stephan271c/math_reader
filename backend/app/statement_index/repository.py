from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
from typing import Any
from uuid import UUID

from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.region_geometry import (
    AppLineRegion,
    AppPdfRegion,
    RegionGeometryContractError,
    line_regions_to_payload,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    pdf_regions_to_payload,
)
from app.documents.models import Document
from app.statement_index.builder import (
    StatementIndexInput,
    StatementRowDraft,
    build_statement_label_drafts,
    build_statement_row_drafts,
    link_statement_graph,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from app.statement_index.names import require_statement_display_name_from_parts
from app.statement_index.sanitization import (
    AppResolvedStatements,
    ordered_unique_ints,
)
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


def _nullable_list(
    value: object,
    *,
    field_name: str,
    statement: DocumentStatement,
) -> list[object]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise StatementIndexContractError(
            f"DocumentStatement {field_name} must be a list or None for "
            f"document_id={statement.document_id!s}, "
            f"statement_index={statement.statement_index}; "
            f"got {type(value).__name__}."
        )
    return value


def _list_of_ints(
    value: object,
    *,
    field_name: str,
    statement: DocumentStatement,
) -> list[int]:
    items = _nullable_list(value, field_name=field_name, statement=statement)
    output: list[int] = []
    for member_index, item in enumerate(items):
        if not isinstance(item, int) or isinstance(item, bool):
            raise StatementIndexContractError(
                f"DocumentStatement {field_name}[{member_index}] must be a "
                f"strict integer for document_id={statement.document_id!s}, "
                f"statement_index={statement.statement_index}; "
                f"got {type(item).__name__}."
            )
        output.append(item)
    return output


def _dedupe_names(values: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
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
    display_name: str,
    author_label: str | None,
    system_number: str | None,
    labels: Sequence[str],
) -> list[str]:
    values: list[str] = []
    for value in (display_name, author_label, system_number, *labels):
        if isinstance(value, str) and value:
            values.append(value)
    return _dedupe_names(values)


def _stored_pointer_indices(
    value: object,
    *,
    field_name: str,
    statement: DocumentStatement,
) -> list[int]:
    return ordered_unique_ints(
        _list_of_ints(value, field_name=field_name, statement=statement)
    )


def _pdf_regions_for_statement(
    statement: DocumentStatement,
    field_name: str,
) -> list[AppPdfRegion]:
    try:
        value = getattr(statement, field_name)
        return normalize_pdf_regions_for_app(
            value,  # type: ignore[arg-type]
            field_name=field_name,
        )
    except RegionGeometryContractError as exc:
        raise RegionGeometryContractError(
            f"DocumentStatement {field_name} violates the region geometry contract "
            f"for document_id={statement.document_id!s}, "
            f"statement_index={statement.statement_index}: {exc}"
        ) from exc


def _line_regions_for_statement(
    statement: DocumentStatement,
    field_name: str,
) -> list[AppLineRegion]:
    try:
        value = getattr(statement, field_name)
        return normalize_line_regions_for_app(
            value,  # type: ignore[arg-type]
            field_name=field_name,
        )
    except RegionGeometryContractError as exc:
        raise RegionGeometryContractError(
            f"DocumentStatement {field_name} violates the region geometry contract "
            f"for document_id={statement.document_id!s}, "
            f"statement_index={statement.statement_index}: {exc}"
        ) from exc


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


def _document_statement_from_draft(
    *,
    document_id: UUID,
    draft: StatementRowDraft,
) -> DocumentStatement:
    statement = DocumentStatement(
        document_id=document_id,
        statement_index=draft.statement_index,
        statement_type=draft.statement_type,
        author_label=draft.author_label,
        system_number=draft.system_number,
        statement_text=draft.statement_text,
        proof_text=draft.proof_text,
        markdown_start_offset=draft.markdown_start_offset,
        markdown_end_offset=draft.markdown_end_offset,
        markdown_start_line=draft.markdown_start_line,
        markdown_end_line=draft.markdown_end_line,
        page_start_index=draft.page_start_index,
        page_end_index=draft.page_end_index,
        page_indices_json=draft.page_indices,
        pdf_regions_json=pdf_regions_to_payload(draft.pdf_regions),
        line_regions_json=line_regions_to_payload(draft.line_regions),
        proof_markdown_start_offset=draft.proof_markdown_start_offset,
        proof_markdown_end_offset=draft.proof_markdown_end_offset,
        proof_markdown_start_line=draft.proof_markdown_start_line,
        proof_markdown_end_line=draft.proof_markdown_end_line,
        proof_page_start_index=draft.proof_page_start_index,
        proof_page_end_index=draft.proof_page_end_index,
        proof_page_indices_json=draft.proof_page_indices,
        proof_pdf_regions_json=pdf_regions_to_payload(draft.proof_pdf_regions),
        proof_line_regions_json=line_regions_to_payload(draft.proof_line_regions),
        equations=draft.equations,
        references=draft.references,
        used_by=draft.used_by,
        source_resolved_statements_sha256=draft.source_resolved_statements_sha256,
    )
    statement.labels = [
        DocumentStatementLabel(
            document_id=document_id,
            label_kind=label.label_kind,
            normalized_type=label.normalized_type,
            normalized_label=label.normalized_label,
            statement=statement,
        )
        for label in build_statement_label_drafts(draft)
    ]
    return statement


def _document_statement_rows_from_drafts(
    *,
    document_id: UUID,
    drafts: Sequence[StatementRowDraft],
) -> list[DocumentStatement]:
    return [
        _document_statement_from_draft(document_id=document_id, draft=draft)
        for draft in drafts
    ]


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
        app_resolved_statements: AppResolvedStatements,
        ocr_markdown: str,
    ) -> list[DocumentStatement]:
        if not isinstance(app_resolved_statements, AppResolvedStatements):
            raise TypeError(
                "replace_for_document requires AppResolvedStatements; "
                "sanitize raw pipeline output at the ingestion boundary."
            )
        if not isinstance(ocr_markdown, str):
            raise TypeError("replace_for_document requires OCR markdown.")
        app_resolved_statements_json = app_resolved_statements.as_dict()

        source_hash = _canonical_json_sha256(app_resolved_statements_json)
        drafts = build_statement_row_drafts(
            StatementIndexInput(
                app_resolved_statements_json=app_resolved_statements_json,
                ocr_markdown=ocr_markdown,
                source_payload_hash=source_hash,
            )
        )
        linked_drafts = link_statement_graph(drafts)
        rows = _document_statement_rows_from_drafts(
            document_id=document_id,
            drafts=linked_drafts,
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
        self.session.add_all(rows)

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
        page_indices=_list_of_ints(
            statement.page_indices_json,
            field_name="page_indices_json",
            statement=statement,
        ),
        pdf_regions=_pdf_regions_for_statement(statement, "pdf_regions_json"),
        line_regions=_line_regions_for_statement(statement, "line_regions_json"),
        proof_markdown_start_offset=statement.proof_markdown_start_offset,
        proof_markdown_end_offset=statement.proof_markdown_end_offset,
        proof_markdown_start_line=statement.proof_markdown_start_line,
        proof_markdown_end_line=statement.proof_markdown_end_line,
        proof_page_start_index=statement.proof_page_start_index,
        proof_page_end_index=statement.proof_page_end_index,
        proof_page_indices=_list_of_ints(
            statement.proof_page_indices_json,
            field_name="proof_page_indices_json",
            statement=statement,
        ),
        proof_pdf_regions=_pdf_regions_for_statement(
            statement,
            "proof_pdf_regions_json",
        ),
        proof_line_regions=_line_regions_for_statement(
            statement,
            "proof_line_regions_json",
        ),
        equations=statement.equations or [],
        references=_stored_pointer_indices(
            statement.references,
            field_name="references",
            statement=statement,
        ),
        used_by=_stored_pointer_indices(
            statement.used_by,
            field_name="used_by",
            statement=statement,
        ),
    )


def serialize_statement_index_records(
    statements: Sequence[DocumentStatement],
) -> list[StatementIndexRecord]:
    return [serialize_statement_index_record(statement) for statement in statements]


def _offset_span_payload(
    *,
    start_field: str,
    start_offset: int | None,
    end_field: str,
    end_offset: int | None,
    statement: DocumentStatement,
) -> dict[str, int]:
    if start_offset is None and end_offset is None:
        return {}
    if start_offset is None or end_offset is None:
        raise StatementIndexContractError(
            f"DocumentStatement offset span requires both {start_field} and "
            f"{end_field} for document_id={statement.document_id!s}, "
            f"statement_index={statement.statement_index}."
        )
    return {start_field: start_offset, end_field: end_offset}


def serialize_statement_payload(statement: DocumentStatement) -> dict[str, Any]:
    return {
        "index": statement.statement_index,
        "type": statement.statement_type,
        "author_label": statement.author_label,
        "system_number": statement.system_number,
        "statement": statement.statement_text,
        "proof": statement.proof_text,
        **_offset_span_payload(
            start_field="markdown_start_offset",
            start_offset=statement.markdown_start_offset,
            end_field="markdown_end_offset",
            end_offset=statement.markdown_end_offset,
            statement=statement,
        ),
        "markdown_start_line": statement.markdown_start_line,
        "markdown_end_line": statement.markdown_end_line,
        "page_start_index": statement.page_start_index,
        "page_end_index": statement.page_end_index,
        "page_indices": _list_of_ints(
            statement.page_indices_json,
            field_name="page_indices_json",
            statement=statement,
        ),
        "pdf_regions": pdf_regions_to_payload(
            _pdf_regions_for_statement(statement, "pdf_regions_json")
        ),
        "line_regions": line_regions_to_payload(
            _line_regions_for_statement(statement, "line_regions_json")
        ),
        **_offset_span_payload(
            start_field="proof_markdown_start_offset",
            start_offset=statement.proof_markdown_start_offset,
            end_field="proof_markdown_end_offset",
            end_offset=statement.proof_markdown_end_offset,
            statement=statement,
        ),
        "proof_markdown_start_line": statement.proof_markdown_start_line,
        "proof_markdown_end_line": statement.proof_markdown_end_line,
        "proof_page_start_index": statement.proof_page_start_index,
        "proof_page_end_index": statement.proof_page_end_index,
        "proof_page_indices": _list_of_ints(
            statement.proof_page_indices_json,
            field_name="proof_page_indices_json",
            statement=statement,
        ),
        "proof_pdf_regions": pdf_regions_to_payload(
            _pdf_regions_for_statement(statement, "proof_pdf_regions_json")
        ),
        "proof_line_regions": line_regions_to_payload(
            _line_regions_for_statement(statement, "proof_line_regions_json")
        ),
        "equations": statement.equations or [],
        "references": _stored_pointer_indices(
            statement.references,
            field_name="references",
            statement=statement,
        ),
        "used_by": _stored_pointer_indices(
            statement.used_by,
            field_name="used_by",
            statement=statement,
        ),
    }


def serialize_statement_payload_records(
    statements: Sequence[DocumentStatement],
) -> list[dict[str, Any]]:
    return [serialize_statement_payload(statement) for statement in statements]
