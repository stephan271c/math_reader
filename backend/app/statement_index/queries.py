"""SQL query boundary and detached read-model hydration for statement indices."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from sqlalchemy import and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.documents.models import Document, DocumentArtifact
from app.statement_index.contracts import (
    StatementIndexContractError,
    StatementIndexStorageInvariantError,
)
from app.statement_index.models import (
    DocumentStatement,
    DocumentStatementEdge,
    DocumentStatementLabel,
)
from app.statement_index.names import statement_display_name_from_parts
from app.statement_index.schemas import (
    SelectedStatementSpan,
    DocumentStatementIndexRecord,
    RAGStatementSourceRecord,
    StatementDisplayNameRecord,
    StatementIndexRecord,
    StatementSelectionRecord,
    StatementRetrievalGraphRecord,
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


def _reference_indices(statement: DocumentStatement) -> list[int]:
    return [
        edge.target_statement.statement_index
        for edge in sorted(statement.outgoing_edges, key=lambda item: item.ordinal)
    ]


def _used_by_indices(statement: DocumentStatement) -> list[int]:
    return sorted(
        edge.source_statement.statement_index for edge in statement.incoming_edges
    )


def _accepted_markdown_span(
    start: int | None, end: int | None
) -> SelectedStatementSpan | None:
    if start is None and end is None:
        return None
    if start is None or end is None:
        raise ValueError("accepted Markdown range columns must be paired")
    return SelectedStatementSpan(start_offset=start, end_offset=end)


def _statement_load_options():
    return (
        selectinload(DocumentStatement.labels),
        selectinload(DocumentStatement.outgoing_edges).selectinload(
            DocumentStatementEdge.target_statement
        ),
        selectinload(DocumentStatement.incoming_edges).selectinload(
            DocumentStatementEdge.source_statement
        ),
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
            .options(*_statement_load_options())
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
            .options(*_statement_load_options())
            .where(
                DocumentStatement.document_id == document_id,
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
            .options(*_statement_load_options())
            .where(
                DocumentStatement.document_id == document_id,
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
            .options(*_statement_load_options())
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

    async def find_selection_candidates(
        self,
        *,
        document_id: UUID,
        spans: Sequence[tuple[int, int]],
    ) -> list[StatementSelectionRecord]:
        """Read current published spans without loading text, labels or graphs.

        Keep disjoint query intervals separate: their outer hull can contain
        unrelated statements. This reads the same published table and naming
        contract as other statement queries, without a statement freshness cache.
        """
        if not spans:
            return []
        overlap = []
        for start, end in spans:
            if not 0 <= start < end:
                raise ValueError(
                    "Selection candidate spans must be positive half-open ranges."
                )
            overlap.extend(
                (
                    and_(
                        DocumentStatement.markdown_start_offset < end,
                        DocumentStatement.markdown_end_offset > start,
                    ),
                    and_(
                        DocumentStatement.proof_markdown_start_offset < end,
                        DocumentStatement.proof_markdown_end_offset > start,
                    ),
                )
            )
        rows = await self.session.execute(
            select(
                DocumentStatement.statement_index,
                DocumentStatement.markdown_start_offset,
                DocumentStatement.markdown_end_offset,
                DocumentStatement.proof_markdown_start_offset,
                DocumentStatement.proof_markdown_end_offset,
            )
            .where(
                DocumentStatement.document_id == document_id,
                _app_named_statement_filter(),
                or_(*overlap),
            )
            .order_by(DocumentStatement.statement_index.asc())
        )
        output = []
        for row in rows.all():
            try:
                output.append(
                    StatementSelectionRecord(
                        statement_index=row.statement_index,
                        source_span=SelectedStatementSpan(
                            start_offset=row.markdown_start_offset,
                            end_offset=row.markdown_end_offset,
                        ),
                        proof_source_span=_accepted_markdown_span(
                            row.proof_markdown_start_offset,
                            row.proof_markdown_end_offset,
                        ),
                    )
                )
            except (TypeError, ValueError) as exc:
                raise StatementIndexStorageInvariantError(
                    "DocumentStatement durable span invariant failed while hydrating "
                    f"selection document_id={document_id!s}, "
                    f"statement_index={row.statement_index}."
                ) from exc
        return output

    async def list_by_document(
        self,
        *,
        document_id: UUID,
    ) -> list[StatementIndexRecord]:
        result = await self.session.scalars(
            select(DocumentStatement)
            .options(*_statement_load_options())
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
                DocumentStatement.markdown_start_offset,
                DocumentStatement.markdown_end_offset,
                DocumentStatement.proof_markdown_start_offset,
                DocumentStatement.proof_markdown_end_offset,
            )
            .where(DocumentStatement.document_id == document_id)
            .where(_app_named_statement_filter())
            .order_by(
                DocumentStatement.markdown_start_offset.asc().nulls_last(),
                DocumentStatement.statement_index.asc(),
            )
        )
        return [
            RAGStatementSourceRecord(
                statement_index=row.statement_index,
                statement_type=row.statement_type,
                author_label=row.author_label,
                system_number=row.system_number,
                statement_text=row.statement_text,
                markdown_start_offset=row.markdown_start_offset,
                markdown_end_offset=row.markdown_end_offset,
                proof_markdown_start_offset=row.proof_markdown_start_offset,
                proof_markdown_end_offset=row.proof_markdown_end_offset,
            )
            for row in result.all()
        ]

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
        rows = await self.session.scalars(
            select(DocumentStatement)
            .options(*_statement_load_options())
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
                        name=statement_display_name_from_parts(
                            row.statement_type,
                            row.author_label,
                            row.system_number,
                        ),
                        statement_text=row.statement_text,
                        references=tuple(_reference_indices(row)),
                        used_by=tuple(_used_by_indices(row)),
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
                name=statement_display_name_from_parts(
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
            .options(*_statement_load_options())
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

    async def get_document_read_source(
        self, *, document_id: UUID
    ) -> tuple[str, str, str | None] | None:
        """Return the display title, exact filename, and current canonical text."""

        result = await self.session.execute(
            select(
                Document.title,
                Document.original_filename,
                DocumentArtifact.ocr_markdown,
            )
            .outerjoin(DocumentArtifact, DocumentArtifact.document_id == Document.id)
            .where(Document.id == document_id)
        )
        row = result.one_or_none()
        return None if row is None else (row[0], row[1], row[2])

    async def list_document_statement_records(
        self,
        *,
        document_id: UUID,
    ) -> list[DocumentStatementIndexRecord]:
        """Return serialized statements with document titles for response builders."""

        stmt = (
            select(Document.title, DocumentStatement)
            .join(Document, Document.id == DocumentStatement.document_id)
            .options(*_statement_load_options())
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
    """Hydrate a compact row; geometry is joined from alignment by consumers."""

    labels = _labels_for_statement(statement)
    try:
        source_span = SelectedStatementSpan(
            start_offset=statement.markdown_start_offset,
            end_offset=statement.markdown_end_offset,
        )
        proof_source_span = _accepted_markdown_span(
            statement.proof_markdown_start_offset,
            statement.proof_markdown_end_offset,
        )
        return StatementIndexRecord(
            id=statement.id,
            document_id=statement.document_id,
            statement_index=statement.statement_index,
            statement_type=statement.statement_type,
            author_label=statement.author_label,
            system_number=statement.system_number,
            statement_text=statement.statement_text,
            proof_text=statement.proof_text,
            labels=labels,
            source_span=source_span,
            proof_source_span=proof_source_span,
            references=_reference_indices(statement),
            used_by=_used_by_indices(statement),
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
