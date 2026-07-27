"""Persistence boundary for the app-owned statement index.

The repository stores one full replacement set per document. JSON region and
pointer columns are canonical application-written contracts that are projected
or mechanically hydrated into app read models.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast
from uuid import UUID

from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.documents.regions import (
    hydrate_line_regions_from_canonical_payload,
    hydrate_pdf_regions_from_canonical_payload,
    line_regions_to_payload,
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
from app.statement_index.contracts import (
    StatementIndexContractError,
    StatementIndexStorageInvariantError,
)
from app.statement_index.identifier_presentations import (
    statement_name_identifier_presentations,
)
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from app.statement_index.names import require_statement_display_name_from_parts
from app.statement_index.sanitization import (
    AppResolvedStatements,
    StatementTextOrigin,
    hydrate_statement_body_repair_from_canonical_payload,
    validate_statement_location_payload,
)
from app.statement_index.schemas import (
    DocumentStatementIndexRecord,
    RAGStatementSourceRecord,
    StatementCatalogRecord,
    StatementDisplayNameRecord,
    StatementIndexRecord,
    StatementRetrievalGraphRecord,
    statement_page_coverage,
    statement_source_span,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)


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


def _hydrate_canonical_list[T](value: list[T] | None) -> list[T]:
    """Reconstruct one nullable canonical SQL collection as a detached list."""

    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError("Canonical stored collection must decode to a list.")
    return value.copy()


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
        statement_text_origin=draft.statement_text_origin,
        body_repair_json=(
            draft.body_repair.to_payload() if draft.body_repair is not None else None
        ),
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
        statement_location_json=(
            draft.statement_location.to_payload()
            if draft.statement_location is not None
            else None
        ),
        proof_markdown_start_offset=draft.proof_markdown_start_offset,
        proof_markdown_end_offset=draft.proof_markdown_end_offset,
        proof_markdown_start_line=draft.proof_markdown_start_line,
        proof_markdown_end_line=draft.proof_markdown_end_line,
        proof_page_start_index=draft.proof_page_start_index,
        proof_page_end_index=draft.proof_page_end_index,
        proof_page_indices_json=draft.proof_page_indices,
        proof_pdf_regions_json=pdf_regions_to_payload(draft.proof_pdf_regions),
        proof_line_regions_json=line_regions_to_payload(draft.proof_line_regions),
        proof_location_json=(
            draft.proof_location.to_payload()
            if draft.proof_location is not None
            else None
        ),
        equations=draft.equations,
        references=draft.references,
        used_by=draft.used_by,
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


class StatementIndexRepository:
    """Read and write persisted statement-index rows for one DB session."""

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
        """Replace a document's statement index from sanitized resolver output."""

        drafts = build_statement_row_drafts(
            StatementIndexInput(
                app_resolved_statements=app_resolved_statements,
                ocr_markdown=ocr_markdown,
            )
        )
        linked_drafts = link_statement_graph(drafts)
        rows = [
            _document_statement_from_draft(document_id=document_id, draft=draft)
            for draft in linked_drafts
        ]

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
        """Fetch one app-visible statement by stable in-document index."""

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

    async def find_by_labels(
        self,
        *,
        document_id: UUID,
        labels: Sequence[str],
    ) -> list[DocumentStatement]:
        """Fetch every document-local target for exact normalized labels."""

        normalized_labels = list(
            dict.fromkeys(
                normalized
                for label in labels
                if (normalized := normalize_label_canonical(label)) is not None
            )
        )
        if not normalized_labels:
            return []
        result = await self.session.scalars(
            select(DocumentStatement)
            .join(DocumentStatementLabel)
            .options(selectinload(DocumentStatement.labels))
            .where(
                DocumentStatement.document_id == document_id,
                DocumentStatementLabel.document_id == document_id,
                _app_named_statement_filter(),
                DocumentStatementLabel.normalized_label.in_(normalized_labels),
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
        """Find statements whose statement or proof spans overlap a half-open span."""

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

    async def list_rag_sources_by_document(
        self,
        *,
        document_id: UUID,
    ) -> list[RAGStatementSourceRecord]:
        """Load only statement fields consumed by RAG chunk planning."""

        result = await self.session.execute(
            select(
                DocumentStatement.statement_index,
                DocumentStatement.statement_type,
                DocumentStatement.author_label,
                DocumentStatement.system_number,
                DocumentStatement.statement_text,
                DocumentStatement.statement_text_origin,
                DocumentStatement.markdown_start_offset,
                DocumentStatement.markdown_end_offset,
                DocumentStatement.pdf_regions_json,
                DocumentStatement.proof_markdown_start_offset,
                DocumentStatement.proof_markdown_end_offset,
                DocumentStatement.proof_pdf_regions_json,
            )
            .where(DocumentStatement.document_id == document_id)
            .where(_app_named_statement_filter())
            .order_by(
                DocumentStatement.markdown_start_offset.asc().nulls_last(),
                DocumentStatement.statement_index.asc(),
            )
        )
        output: list[RAGStatementSourceRecord] = []
        for row in result.all():
            try:
                pdf_regions = hydrate_pdf_regions_from_canonical_payload(
                    _hydrate_canonical_list(row.pdf_regions_json)
                )
                proof_pdf_regions = hydrate_pdf_regions_from_canonical_payload(
                    _hydrate_canonical_list(row.proof_pdf_regions_json)
                )
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise StatementIndexStorageInvariantError(
                    "DocumentStatement durable invariant failed while hydrating "
                    "RAG geometry for "
                    f"document_id={document_id!s}, "
                    f"statement_index={row.statement_index}."
                ) from exc
            output.append(
                RAGStatementSourceRecord(
                    statement_index=row.statement_index,
                    statement_type=row.statement_type,
                    author_label=row.author_label,
                    system_number=row.system_number,
                    statement_text=row.statement_text,
                    statement_text_origin=row.statement_text_origin,
                    markdown_start_offset=row.markdown_start_offset,
                    markdown_end_offset=row.markdown_end_offset,
                    pdf_regions=pdf_regions,
                    proof_markdown_start_offset=row.proof_markdown_start_offset,
                    proof_markdown_end_offset=row.proof_markdown_end_offset,
                    proof_pdf_regions=proof_pdf_regions,
                )
            )
        return output

    async def list_catalog_by_document(
        self,
        *,
        document_id: UUID,
    ) -> list[StatementCatalogRecord]:
        """Return canonical names and aliases for app-visible statements."""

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
                DocumentStatementLabel.label_kind,
                DocumentStatementLabel.normalized_type,
                DocumentStatementLabel.normalized_label,
            )
            .where(DocumentStatementLabel.document_statement_id.in_(statement_ids))
            .order_by(
                DocumentStatementLabel.label_kind.asc(),
                DocumentStatementLabel.normalized_type.asc(),
                DocumentStatementLabel.normalized_label.asc(),
            )
        )
        labels_by_statement_index: dict[int, list[dict[str, str | None]]] = {}
        for (
            statement_id,
            label_kind,
            normalized_type,
            normalized_label,
        ) in label_result.all():
            if not isinstance(normalized_label, str):
                continue
            statement_index = statement_id_to_index.get(statement_id)
            if statement_index is None:
                continue
            labels_by_statement_index.setdefault(statement_index, []).append(
                {
                    "kind": label_kind,
                    "type": normalized_type,
                    "label": normalized_label,
                }
            )

        output: list[StatementCatalogRecord] = []
        for row in rows:
            name = require_statement_display_name_from_parts(
                row.statement_type,
                row.author_label,
                row.system_number,
            )
            identifiers = statement_name_identifier_presentations(
                labels=labels_by_statement_index.get(row.statement_index, []),
                statement_type=row.statement_type,
                author_label=row.author_label,
                system_number=row.system_number,
            )
            output.append(
                StatementCatalogRecord(
                    document_id=row.document_id,
                    statement_index=row.statement_index,
                    name=name,
                    statement_type=row.statement_type,
                    author_label=row.author_label,
                    system_number=row.system_number,
                    identifiers=identifiers,
                    aliases=_aliases_from_parts(
                        display_name=name,
                        author_label=row.author_label,
                        system_number=row.system_number,
                        labels=[identifier.display_value for identifier in identifiers],
                    ),
                )
            )
        return output

    async def list_retrieval_graph_by_indices(
        self,
        *,
        document_id: UUID,
        statement_indices: Sequence[int],
    ) -> list[StatementRetrievalGraphRecord]:
        """Load only graph pointers and display-name parts for selected statements."""

        indices = list(dict.fromkeys(statement_indices))
        if not indices:
            return []
        rows = await self.session.execute(
            select(
                DocumentStatement.document_id,
                DocumentStatement.statement_index,
                DocumentStatement.statement_type,
                DocumentStatement.author_label,
                DocumentStatement.system_number,
                DocumentStatement.references,
                DocumentStatement.used_by,
            )
            .where(
                DocumentStatement.document_id == document_id,
                _app_named_statement_filter(),
                DocumentStatement.statement_index.in_(indices),
            )
            .order_by(DocumentStatement.statement_index.asc())
        )
        return [
            StatementRetrievalGraphRecord(
                document_id=row.document_id,
                statement_index=row.statement_index,
                name=require_statement_display_name_from_parts(
                    row.statement_type,
                    row.author_label,
                    row.system_number,
                ),
                references=tuple(_hydrate_canonical_list(row.references)),
                used_by=tuple(_hydrate_canonical_list(row.used_by)),
            )
            for row in rows.all()
        ]

    async def list_display_names_by_indices(
        self,
        *,
        document_id: UUID,
        statement_indices: Sequence[int],
    ) -> list[StatementDisplayNameRecord]:
        """Load only canonical names for targeted graph endpoints."""

        indices = list(dict.fromkeys(statement_indices))
        if not indices:
            return []
        rows = await self.session.execute(
            select(
                DocumentStatement.document_id,
                DocumentStatement.statement_index,
                DocumentStatement.statement_type,
                DocumentStatement.author_label,
                DocumentStatement.system_number,
            )
            .where(
                DocumentStatement.document_id == document_id,
                _app_named_statement_filter(),
                DocumentStatement.statement_index.in_(indices),
            )
            .order_by(DocumentStatement.statement_index.asc())
        )
        return [
            StatementDisplayNameRecord(
                document_id=row.document_id,
                statement_index=row.statement_index,
                name=require_statement_display_name_from_parts(
                    row.statement_type,
                    row.author_label,
                    row.system_number,
                ),
            )
            for row in rows.all()
        ]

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

    async def get_document_title(self, *, document_id: UUID) -> str | None:
        return await self.session.scalar(
            select(Document.title).where(Document.id == document_id)
        )

    async def list_document_statement_records(
        self,
        *,
        document_id: UUID,
    ) -> list[DocumentStatementIndexRecord]:
        """Return serialized statements with document titles for response builders."""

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
    """Mechanically hydrate canonical stored JSON into a detached read model."""

    labels = _labels_for_statement(statement)
    try:
        page_indices = _hydrate_canonical_list(statement.page_indices_json)
        pdf_regions = hydrate_pdf_regions_from_canonical_payload(
            _hydrate_canonical_list(statement.pdf_regions_json)
        )
        line_regions = hydrate_line_regions_from_canonical_payload(
            _hydrate_canonical_list(statement.line_regions_json)
        )
        proof_page_indices = _hydrate_canonical_list(statement.proof_page_indices_json)
        proof_pdf_regions = hydrate_pdf_regions_from_canonical_payload(
            _hydrate_canonical_list(statement.proof_pdf_regions_json)
        )
        proof_line_regions = hydrate_line_regions_from_canonical_payload(
            _hydrate_canonical_list(statement.proof_line_regions_json)
        )
        equations = _hydrate_canonical_list(statement.equations)
        references = _hydrate_canonical_list(statement.references)
        used_by = _hydrate_canonical_list(statement.used_by)
        if statement.statement_text_origin not in {"llm", "ocr", "tex"}:
            raise ValueError("statement_text_origin is not canonical")
        statement_text_origin = cast(
            StatementTextOrigin,
            statement.statement_text_origin,
        )
        body_repair = hydrate_statement_body_repair_from_canonical_payload(
            statement.body_repair_json
        )
        statement_location = validate_statement_location_payload(
            statement.statement_location_json,
            statement_index=statement.statement_index,
            field_name="statement_location",
            canonical_offsets_present=(statement.markdown_start_offset is not None),
        )
        proof_location = validate_statement_location_payload(
            statement.proof_location_json,
            statement_index=statement.statement_index,
            field_name="proof_location",
            canonical_offsets_present=(
                statement.proof_markdown_start_offset is not None
            ),
        )
    except (
        AttributeError,
        KeyError,
        StatementIndexContractError,
        TypeError,
        ValueError,
    ) as exc:
        raise StatementIndexStorageInvariantError(
            "DocumentStatement durable invariant failed while hydrating canonical "
            f"collections for document_id={statement.document_id!s}, "
            f"statement_index={statement.statement_index}."
        ) from exc

    try:
        source_span = statement_source_span(
            start_offset=statement.markdown_start_offset,
            end_offset=statement.markdown_end_offset,
            start_line=statement.markdown_start_line,
            end_line=statement.markdown_end_line,
        )
        page_coverage = statement_page_coverage(
            start_index=statement.page_start_index,
            end_index=statement.page_end_index,
            page_indices=page_indices,
        )
        proof_source_span = statement_source_span(
            start_offset=statement.proof_markdown_start_offset,
            end_offset=statement.proof_markdown_end_offset,
            start_line=statement.proof_markdown_start_line,
            end_line=statement.proof_markdown_end_line,
        )
        proof_page_coverage = statement_page_coverage(
            start_index=statement.proof_page_start_index,
            end_index=statement.proof_page_end_index,
            page_indices=proof_page_indices,
        )
        return StatementIndexRecord(
            id=statement.id,
            document_id=statement.document_id,
            statement_index=statement.statement_index,
            statement_type=statement.statement_type,
            author_label=statement.author_label,
            system_number=statement.system_number,
            statement_text=statement.statement_text,
            statement_text_origin=statement_text_origin,
            body_repair=(body_repair.to_payload() if body_repair is not None else None),
            proof_text=statement.proof_text,
            labels=labels,
            source_span=source_span,
            page_coverage=page_coverage,
            pdf_regions=pdf_regions,
            line_regions=line_regions,
            proof_source_span=proof_source_span,
            proof_page_coverage=proof_page_coverage,
            proof_pdf_regions=proof_pdf_regions,
            proof_line_regions=proof_line_regions,
            equations=equations,
            references=references,
            used_by=used_by,
            statement_location=statement_location,
            proof_location=proof_location,
        )
    except (TypeError, ValueError) as exc:
        raise StatementIndexStorageInvariantError(
            "DocumentStatement durable scalar invariant failed while hydrating "
            f"document_id={statement.document_id!s}, "
            f"statement_index={statement.statement_index}."
        ) from exc


def serialize_statement_index_records(
    statements: Sequence[DocumentStatement],
) -> list[StatementIndexRecord]:
    return [serialize_statement_index_record(statement) for statement in statements]
