"""SQL query boundary and detached read-model hydration for statement indices."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast
from uuid import UUID

from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.documents.regions import (
    hydrate_line_regions_from_canonical_payload,
    hydrate_pdf_regions_from_canonical_payload,
)
from app.documents.models import Document
from app.statement_index.contracts import (
    StatementIndexContractError,
    StatementIndexStorageInvariantError,
)
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from app.statement_index.location_evidence import (
    STATEMENT_LOCATION_SCHEMA_VERSION,
    StatementLocationEvidence,
    StatementLocationEvidencePayload,
)
from app.statement_index.names import require_statement_display_name_from_parts
from app.statement_index.sanitization import StatementTextOrigin
from app.statement_index.schemas import (
    DocumentStatementIndexRecord,
    RAGStatementSourceRecord,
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


def _hydrate_statement_location(
    value: object,
    *,
    statement_index: int,
    field_name: str,
) -> StatementLocationEvidence | None:
    """Mechanically reconstruct admitted application-written v5 location JSON."""

    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("Canonical statement location must decode to an object.")
    schema_version = value.get("schema_version")
    if schema_version == STATEMENT_LOCATION_SCHEMA_VERSION:
        return StatementLocationEvidence.from_canonical_payload(
            cast(StatementLocationEvidencePayload, value)
        )
    raise ValueError(
        f"Unsupported canonical {field_name} schema for statement_index="
        f"{statement_index}."
    )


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


class StatementIndexQueries:
    """Own statement read SQL and return validated detached application records."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_statement(
        self,
        *,
        document_id: UUID,
        statement_index: int,
    ) -> StatementIndexRecord | None:
        """Fetch one app-visible statement by stable in-document index."""

        statement = await self.session.scalar(
            select(DocumentStatement)
            .options(selectinload(DocumentStatement.labels))
            .where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == statement_index,
                _app_named_statement_filter(),
            )
        )
        if statement is None:
            return None
        return _hydrate_statement_index_record(statement)

    async def find_by_label(
        self,
        *,
        document_id: UUID,
        statement_type: str,
        label: str,
    ) -> list[StatementIndexRecord]:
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
        return _hydrate_statement_index_records(result.unique().all())

    async def find_by_labels(
        self,
        *,
        document_id: UUID,
        labels: Sequence[str],
    ) -> list[StatementIndexRecord]:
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
        return _hydrate_statement_index_records(result.unique().all())

    async def find_overlapping_offsets(
        self,
        *,
        document_id: UUID,
        start: int,
        end: int,
    ) -> list[StatementIndexRecord]:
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
        return _hydrate_statement_index_records(result.all())

    async def list_by_document(
        self,
        *,
        document_id: UUID,
    ) -> list[StatementIndexRecord]:
        result = await self.session.scalars(
            select(DocumentStatement)
            .options(selectinload(DocumentStatement.labels))
            .where(DocumentStatement.document_id == document_id)
            .where(_app_named_statement_filter())
            .order_by(DocumentStatement.statement_index.asc())
        )
        return _hydrate_statement_index_records(result.all())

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
                DocumentStatement.line_regions_json,
                DocumentStatement.statement_location_json,
                DocumentStatement.proof_markdown_start_offset,
                DocumentStatement.proof_markdown_end_offset,
                DocumentStatement.proof_pdf_regions_json,
                DocumentStatement.proof_line_regions_json,
                DocumentStatement.proof_location_json,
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
                line_regions = hydrate_line_regions_from_canonical_payload(
                    _hydrate_canonical_list(row.line_regions_json)
                )
                proof_line_regions = hydrate_line_regions_from_canonical_payload(
                    _hydrate_canonical_list(row.proof_line_regions_json)
                )
                statement_location = _hydrate_statement_location(
                    row.statement_location_json,
                    statement_index=row.statement_index,
                    field_name="statement_location",
                )
                proof_location = _hydrate_statement_location(
                    row.proof_location_json,
                    statement_index=row.statement_index,
                    field_name="proof_location",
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
                    line_regions=line_regions,
                    proof_line_regions=proof_line_regions,
                    statement_location=statement_location,
                    proof_location=proof_location,
                )
            )
        return output

    async def get_retrieval_graph_by_indices(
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
        output: list[StatementRetrievalGraphRecord] = []
        for row in rows.all():
            try:
                output.append(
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
                )
            except (StatementIndexContractError, TypeError, ValueError) as exc:
                raise StatementIndexStorageInvariantError(
                    "DocumentStatement durable invariant failed while hydrating "
                    "the retrieval graph for "
                    f"document_id={document_id!s}, "
                    f"statement_index={row.statement_index}."
                ) from exc
        return output

    async def get_display_names_by_indices(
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

    async def get_statements_by_indices(
        self,
        *,
        document_id: UUID,
        statement_indices: Sequence[int],
    ) -> list[StatementIndexRecord]:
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
        records = _hydrate_statement_index_records(result.all())
        by_index = {record.statement_index: record for record in records}
        return [by_index[index] for index in indices if index in by_index]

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
                statement=_hydrate_statement_index_record(statement),
            )
            for title, statement in rows.unique().all()
        ]


def _hydrate_statement_index_record(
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
        statement_location = _hydrate_statement_location(
            statement.statement_location_json,
            statement_index=statement.statement_index,
            field_name="statement_location",
        )
        proof_location = _hydrate_statement_location(
            statement.proof_location_json,
            statement_index=statement.statement_index,
            field_name="proof_location",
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


def _hydrate_statement_index_records(
    statements: Sequence[DocumentStatement],
) -> list[StatementIndexRecord]:
    return [_hydrate_statement_index_record(statement) for statement in statements]
