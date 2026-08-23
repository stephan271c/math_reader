from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import delete, inspect, select

from app.documents.models import DocumentAlignmentPage
from app.statement_index.contracts import StatementIndexAlignmentAdmissionError
from app.statement_index.contracts import StatementIndexStorageInvariantError
from app.statement_index.models import (
    DocumentStatement,
    DocumentStatementEdge,
    DocumentStatementLabel,
)
from app.statement_index.queries import StatementIndexQueries
from app.statement_index.repository import StatementIndexRepository
from tests.app.statement_index.statement_index_test_support import (
    OCR_MARKDOWN,
    app_resolved,
    resolved_payload,
    seed_document,
)


async def test_compact_statement_rows_labels_and_edges_are_one_authority(
    session_factory,
) -> None:
    document_id = uuid4()
    await seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=app_resolved(resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    compact_columns = set(inspect(DocumentStatement).columns.keys())
    assert compact_columns == {
        "id",
        "document_id",
        "statement_index",
        "statement_type",
        "author_label",
        "system_number",
        "statement_text",
        "proof_text",
        "markdown_start_offset",
        "markdown_end_offset",
        "proof_markdown_start_offset",
        "proof_markdown_end_offset",
    }
    assert "document_id" not in inspect(DocumentStatementLabel).columns.keys()

    async with session_factory() as session:
        edges = (await session.scalars(select(DocumentStatementEdge))).all()
        assert len(edges) == 1
        records = await StatementIndexQueries(session).list_by_document(
            document_id=document_id
        )

    assert records[0].references == []
    assert records[0].used_by == [1]
    assert records[1].references == [0]
    assert records[1].used_by == []
    assert records[0].source_span is not None
    assert records[0].source_span.start_offset == 0
    assert records[0].source_span.end_offset == 11
    assert not hasattr(records[0].source_span, "start_line")
    assert not hasattr(records[0], "statement_location")
    assert not hasattr(records[0], "pdf_regions")

    proof_check = next(
        constraint
        for constraint in DocumentStatement.__table__.constraints
        if constraint.name == "ck_doc_statements_proof_markdown_offsets"
    )
    assert "proof_text IS NULL" in str(proof_check.sqltext)
    assert "proof_text IS NOT NULL" in str(proof_check.sqltext)


async def test_compact_statement_queries_reject_cross_document_edge(
    session_factory,
) -> None:
    first_document_id = uuid4()
    second_document_id = uuid4()
    await seed_document(session_factory, document_id=first_document_id)
    await seed_document(session_factory, document_id=second_document_id)

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        for document_id in (first_document_id, second_document_id):
            await repository.replace_for_document(
                document_id=document_id,
                app_resolved_statements=app_resolved(resolved_payload()),
                ocr_markdown=OCR_MARKDOWN,
            )
        statements = (
            await session.scalars(
                select(DocumentStatement)
                .where(
                    DocumentStatement.document_id.in_(
                        (first_document_id, second_document_id)
                    ),
                    DocumentStatement.statement_index == 0,
                )
                .order_by(DocumentStatement.document_id)
            )
        ).all()
        by_document = {statement.document_id: statement for statement in statements}
        session.add(
            DocumentStatementEdge(
                source_statement_id=by_document[first_document_id].id,
                target_statement_id=by_document[second_document_id].id,
                ordinal=1,
            )
        )
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(
            StatementIndexStorageInvariantError,
            match="crosses document ownership",
        ):
            await StatementIndexQueries(session).get_statement(
                document_id=first_document_id,
                statement_index=0,
            )


async def test_statement_publication_preserves_old_rows_without_current_alignment(
    session_factory,
) -> None:
    document_id = uuid4()
    await seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.publish_for_document(
            document_id=document_id,
            app_resolved_statements=app_resolved(resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        await session.execute(
            delete(DocumentAlignmentPage).where(
                DocumentAlignmentPage.document_id == document_id
            )
        )
        repository = StatementIndexRepository(session)
        with pytest.raises(
            StatementIndexAlignmentAdmissionError,
            match="complete current persisted alignment",
        ):
            await repository.publish_for_document(
                document_id=document_id,
                app_resolved_statements=app_resolved(
                    {
                        "statements": [
                            {
                                "index": 0,
                                "type": "Lemma",
                                "system_number": "1",
                                "statement": "Replacement.",
                                "markdown_start_offset": 0,
                                "markdown_end_offset": 1,
                            }
                        ]
                    }
                ),
                ocr_markdown=OCR_MARKDOWN,
            )
        rows = (
            await session.scalars(
                select(DocumentStatement)
                .where(DocumentStatement.document_id == document_id)
                .order_by(DocumentStatement.statement_index)
            )
        ).all()

    assert [row.statement_text for row in rows] == [
        "Lemma 1. A.",
        "Theorem 2. By Lemma 1, B.",
    ]
