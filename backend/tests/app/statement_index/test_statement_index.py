from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest
from sqlalchemy import func, select

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag.retrieval_results import RetrievalResult
from app.documents.regions import (
    AppLineRegion,
    AppPdfRegion,
)
from app.statement_index.context import statement_metadata_for_retrieval_results
from app.statement_index.contracts import (
    StatementIndexContractError,
    StatementIndexStorageInvariantError,
)
from app.statement_index.mentions import resolve_mentioned_statement_context
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.schemas import (
    CanonicalStatementSpan,
    StatementPageCoverage,
    StatementIndexRecord,
)
from app.statement_index.name_search import StatementNameSearch
from app.statement_index.queries import (
    StatementIndexQueries,
    _hydrate_statement_index_record,
)
from tests.app.statement_index.statement_index_test_support import (
    OCR_MARKDOWN,
    app_resolved as _app_resolved,
    resolved_payload as _resolved_payload,
    seed_document as _seed_document,
    seed_statement_index as _seed_statement_index,
)


async def _seed_mention_boundary_index(session_factory):
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=[
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "4.5",
                "statement": "Lemma 4.5.",
            },
            {
                "index": 1,
                "type": "Proposition",
                "author_label": "3-A:2",
                "statement": "Proposition 3-A:2.",
            },
            {
                "index": 2,
                "type": "Theorem",
                "author_label": "2.1",
                "statement": "Theorem 2.1.",
            },
            {
                "index": 3,
                "type": "Lemma",
                "author_label": "4.5(i)(a)",
                "statement": "Lemma 4.5(i)(a).",
            },
        ],
    )
    return document_id


async def _mention_statement_indices(
    session,
    *,
    document_id,
    text: str,
    limit: int = 5,
) -> list[int]:
    mentions = await resolve_mentioned_statement_context(
        session=session,
        document_id=document_id,
        text=text,
        limit=limit,
    )
    return [mention.statement_index for mention in mentions]


async def test_statement_index_replacement_preserves_rows_when_validation_fails(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.flush()

        with pytest.raises(
            StatementIndexContractError, match="unknown statement index"
        ):
            await repository.replace_for_document(
                document_id=document_id,
                app_resolved_statements=_app_resolved(
                    {
                        "statements": [
                            {
                                "index": 0,
                                "type": "Lemma",
                                "author_label": "1",
                                "statement": "Replacement with bad pointer.",
                                "references": [999],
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
                .order_by(DocumentStatement.statement_index.asc())
            )
        ).all()

    assert [row.statement_text for row in rows] == [
        "Lemma 1. A.",
        "Theorem 2. By Lemma 1, B.",
    ]


async def test_statement_metadata_for_retrieval_results_is_targeted_and_ordered(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        session.add_all(
            [
                DocumentStatement(
                    document_id=document_id,
                    statement_index=0,
                    statement_type="Theorem",
                    author_label="4.1",
                    system_number="1",
                    statement_text="Theorem 4.1.",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=1,
                    statement_type="  Theorem  ",
                    author_label="  4.1  ",
                    system_number="  2  ",
                    statement_text="Historical duplicate display name.",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=2,
                    statement_type="Lemma",
                    author_label="4.5",
                    system_number="3",
                    statement_text="Lemma 4.5.",
                    references=[0, 1, 1],
                    used_by=[3, 3],
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=3,
                    statement_type="Corollary",
                    author_label="4.6",
                    system_number="4",
                    statement_text="Corollary 4.6.",
                    pdf_regions_json=[],
                    line_regions_json=[],
                    proof_pdf_regions_json=[],
                    proof_line_regions_json=[],
                ),
                *[
                    DocumentStatement(
                        document_id=document_id,
                        statement_index=100 + index,
                        statement_type="Lemma",
                        author_label=f"unrelated-{index}",
                        system_number=str(100 + index),
                        statement_text=f"Unrelated statement {index}.",
                        # A broad full-record hydration would fail on this impossible
                        # region shape; the retrieval projection never selects it.
                        pdf_regions_json=cast(Any, {"not": "a canonical list"}),
                    )
                    for index in range(25)
                ],
            ]
        )
        await session.commit()

    class RecordingStatementIndexQueries:
        def __init__(self, service: StatementIndexQueries) -> None:
            self.service = service
            self.graph_requests: list[list[int]] = []
            self.name_requests: list[list[int]] = []

        async def get_retrieval_graph_by_indices(self, **kwargs):
            self.graph_requests.append(list(kwargs["statement_indices"]))
            return await self.service.get_retrieval_graph_by_indices(**kwargs)

        async def get_display_names_by_indices(self, **kwargs):
            self.name_requests.append(list(kwargs["statement_indices"]))
            return await self.service.get_display_names_by_indices(**kwargs)

    retrieval_results = [
        RetrievalResult(
            document_id=document_id,
            chunk_id="chunk-a",
            score=0.9,
            text="Lemma 4.5 uses earlier statements.",
            markdown_start_offset=None,
            markdown_end_offset=None,
            markdown_start_line=None,
            markdown_end_line=None,
            page_indices=[],
            pdf_regions=[],
            line_regions=[],
            statement_indices=[2, 1],
            math_spans=[],
        ),
        RetrievalResult(
            document_id=document_id,
            chunk_id="chunk-b",
            score=0.8,
            text="The same lemma appears again.",
            markdown_start_offset=None,
            markdown_end_offset=None,
            markdown_start_line=None,
            markdown_end_line=None,
            page_indices=[],
            pdf_regions=[],
            line_regions=[],
            statement_indices=[1, 2],
            math_spans=[],
        ),
    ]

    async with session_factory() as session:
        service = RecordingStatementIndexQueries(StatementIndexQueries(session))
        contexts = await statement_metadata_for_retrieval_results(
            queries=service,
            results=retrieval_results,
        )

    assert service.graph_requests == [[2, 1]]
    assert service.name_requests == [[0, 3]]
    assert [item["name"] for item in contexts[(document_id, "chunk-a")]] == [
        "Lemma 4.5",
        "Theorem 4.1",
    ]
    assert [item["name"] for item in contexts[(document_id, "chunk-b")]] == [
        "Theorem 4.1",
        "Lemma 4.5",
    ]
    lemma_context = contexts[(document_id, "chunk-a")][0]
    assert lemma_context == {
        "name": "Lemma 4.5",
        "references": ["Theorem 4.1"],
        "used_by": ["Corollary 4.6"],
    }


async def test_statement_metadata_for_retrieval_results_rejects_unresolved_indices(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        service = StatementIndexQueries(session)
        with pytest.raises(StatementIndexContractError) as exc_info:
            await statement_metadata_for_retrieval_results(
                queries=service,
                results=[
                    RetrievalResult(
                        document_id=document_id,
                        chunk_id="chunk-missing",
                        score=0.9,
                        text="Missing statement.",
                        markdown_start_offset=None,
                        markdown_end_offset=None,
                        markdown_start_line=None,
                        markdown_end_line=None,
                        page_indices=[],
                        pdf_regions=[],
                        line_regions=[],
                        statement_indices=[999],
                        math_spans=[],
                    )
                ],
            )

    message = str(exc_info.value)
    assert str(document_id) in message
    assert "chunk-missing" in message
    assert "statement_index=999" in message


async def test_statement_metadata_rejects_missing_relationship_target(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        session.add(
            DocumentStatement(
                document_id=document_id,
                statement_index=4,
                statement_type="Theorem",
                author_label="4.5",
                system_number="5",
                statement_text="Theorem 4.5.",
                references=[999],
            )
        )
        await session.commit()

    result = RetrievalResult(
        document_id=document_id,
        chunk_id="chunk-dangling",
        score=0.9,
        text="Theorem 4.5.",
        markdown_start_offset=None,
        markdown_end_offset=None,
        markdown_start_line=None,
        markdown_end_line=None,
        page_indices=[],
        pdf_regions=[],
        line_regions=[],
        statement_indices=[4],
        math_spans=[],
    )

    async with session_factory() as session:
        with pytest.raises(StatementIndexContractError) as exc_info:
            await statement_metadata_for_retrieval_results(
                queries=StatementIndexQueries(session),
                results=[result],
            )

    message = str(exc_info.value)
    assert str(document_id) in message
    assert "statement_index=4" in message
    assert "target_statement_index=999" in message


async def test_statement_metadata_for_retrieval_results_skips_empty_indices_reads(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    result = RetrievalResult(
        document_id=document_id,
        chunk_id="chunk-empty",
        score=0.9,
        text="No statements.",
        markdown_start_offset=None,
        markdown_end_offset=None,
        markdown_start_line=None,
        markdown_end_line=None,
        page_indices=[],
        pdf_regions=[],
        line_regions=[],
        statement_indices=[],
        math_spans=[],
    )

    class RejectingStatementIndexQueries:
        async def get_retrieval_graph_by_indices(self, **kwargs):
            del kwargs
            raise AssertionError("empty chunks must not read statement graph rows")

        async def get_display_names_by_indices(self, **kwargs):
            del kwargs
            raise AssertionError("empty chunks must not read statement name rows")

    contexts = await statement_metadata_for_retrieval_results(
        queries=RejectingStatementIndexQueries(),
        results=[result],
    )

    assert contexts[(document_id, "chunk-empty")] == []


async def test_statement_index_replace_persists_locations_and_relationships(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        queries = StatementIndexQueries(session)
        lemma = await queries.get_statement(
            document_id=document_id,
            statement_index=0,
        )
        listed_statements = await queries.list_by_document(document_id=document_id)
        stored_lemma = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )

    payload_statement = listed_statements[0]
    assert isinstance(lemma, StatementIndexRecord)
    assert isinstance(payload_statement, StatementIndexRecord)
    assert not isinstance(payload_statement, DocumentStatement)
    # Read models, including their copied collections, remain usable after the
    # session and ORM identity map have been closed.
    assert payload_statement.labels[0]["label"] == "1"
    assert [item.statement_index for item in listed_statements] == [0, 1]
    assert listed_statements[1].proof_text is None
    assert listed_statements[1].proof_source_span is None
    assert listed_statements[1].references == [0]

    assert payload_statement.source_span == CanonicalStatementSpan(
        start_offset=0,
        end_offset=11,
        start_line=1,
        end_line=1,
    )
    assert payload_statement.page_coverage == StatementPageCoverage(indices=(0,))
    assert [region.to_payload() for region in payload_statement.pdf_regions] == [
        {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
    ]
    assert payload_statement.proof_source_span == CanonicalStatementSpan(
        start_offset=12,
        end_offset=29,
        start_line=2,
        end_line=2,
    )
    assert payload_statement.proof_page_coverage == StatementPageCoverage(indices=(0,))
    assert payload_statement.proof_pdf_regions == [
        AppPdfRegion(page_index=0, bbox_2d=(1.0, 5.0, 3.0, 6.0))
    ]
    assert payload_statement.proof_line_regions == [
        AppLineRegion(page_index=0, bbox_2d=None, block_index=0, line_index=2)
    ]
    assert payload_statement.equations == ["1.1"]
    assert payload_statement.references == []
    assert payload_statement.used_by == [1]

    assert lemma is not None
    assert lemma.statement_text == "Lemma 1. A."
    assert lemma.proof_text == "Proof of Lemma 1."
    assert lemma.source_span == CanonicalStatementSpan(
        start_offset=0,
        end_offset=11,
        start_line=1,
        end_line=1,
    )
    assert lemma.page_coverage == StatementPageCoverage(indices=(0,))
    assert lemma.pdf_regions == [
        AppPdfRegion(page_index=0, bbox_2d=(1.0, 2.0, 3.0, 4.0))
    ]
    assert lemma.line_regions == [
        AppLineRegion(page_index=0, bbox_2d=None, block_index=0, line_index=1)
    ]
    assert lemma.proof_source_span == CanonicalStatementSpan(
        start_offset=12,
        end_offset=29,
        start_line=2,
        end_line=2,
    )
    assert lemma.proof_page_coverage == StatementPageCoverage(indices=(0,))
    assert lemma.proof_pdf_regions == [
        AppPdfRegion(page_index=0, bbox_2d=(1.0, 5.0, 3.0, 6.0))
    ]
    assert lemma.proof_line_regions == [
        AppLineRegion(page_index=0, bbox_2d=None, block_index=0, line_index=2)
    ]
    assert lemma.equations == ["1.1"]
    assert lemma.references == []
    assert lemma.used_by == [1]

    assert stored_lemma is not None
    assert stored_lemma.page_indices_json == [0]
    assert stored_lemma.pdf_regions_json == [
        {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
    ]
    assert stored_lemma.line_regions_json == [
        {
            "page_index": 0,
            "bbox_2d": None,
            "block_index": 0,
            "line_index": 1,
        }
    ]
    assert stored_lemma.proof_page_indices_json == [0]
    assert stored_lemma.proof_pdf_regions_json == [
        {"page_index": 0, "bbox_2d": [1.0, 5.0, 3.0, 6.0]}
    ]
    assert stored_lemma.proof_line_regions_json == [
        {
            "page_index": 0,
            "bbox_2d": None,
            "block_index": 0,
            "line_index": 2,
        }
    ]
    assert stored_lemma.equations == ["1.1"]
    assert stored_lemma.references == []
    assert stored_lemma.used_by == [1]
    assert payload_statement.pdf_regions is not stored_lemma.pdf_regions_json
    assert payload_statement.line_regions is not stored_lemma.line_regions_json
    assert (
        payload_statement.proof_pdf_regions is not stored_lemma.proof_pdf_regions_json
    )
    assert (
        payload_statement.proof_line_regions is not stored_lemma.proof_line_regions_json
    )
    assert payload_statement.equations is not stored_lemma.equations
    assert payload_statement.references is not stored_lemma.references
    assert payload_statement.used_by is not stored_lemma.used_by


async def test_statement_index_find_overlapping_offsets_uses_half_open_boundaries(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=[
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "markdown_start_offset": 0,
                "markdown_end_offset": 10,
                "proof_markdown_start_offset": 20,
                "proof_markdown_end_offset": 30,
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "statement": "Theorem 2.",
                "markdown_start_offset": 10,
                "markdown_end_offset": 20,
            },
        ],
    )

    async with session_factory() as session:
        service = StatementIndexQueries(session)
        statement_overlap = await service.find_overlapping_offsets(
            document_id=document_id,
            start=10,
            end=15,
        )
        proof_overlap = await service.find_overlapping_offsets(
            document_id=document_id,
            start=20,
            end=25,
        )
        proof_adjacent = await service.find_overlapping_offsets(
            document_id=document_id,
            start=30,
            end=31,
        )
        with pytest.raises(ValueError):
            await service.find_overlapping_offsets(
                document_id=document_id,
                start=30,
                end=29,
            )

    assert [item.statement_index for item in statement_overlap] == [1]
    assert [item.statement_index for item in proof_overlap] == [0]
    assert proof_adjacent == []


@pytest.mark.parametrize(
    ("field_name", "malformed_value"),
    [
        ("pdf_regions_json", [{"page_index": 0}]),
        ("page_indices_json", {"unexpected": 1}),
    ],
)
async def test_statement_index_hydration_failure_reports_canonical_row_identity(
    session_factory,
    field_name: str,
    malformed_value: object,
) -> None:
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=_resolved_payload()["statements"],
    )

    async with session_factory() as session:
        row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )
        assert row is not None
        setattr(row, field_name, malformed_value)
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(StatementIndexStorageInvariantError) as exc_info:
            await StatementIndexQueries(session).get_statement(
                document_id=document_id,
                statement_index=0,
            )

    message = str(exc_info.value)
    assert "durable invariant" in message
    assert str(document_id) in message
    assert "statement_index=0" in message


@pytest.mark.parametrize(
    "overrides",
    [
        {"markdown_start_offset": 0, "markdown_end_offset": None},
        {"markdown_start_line": 1, "markdown_end_line": None},
        {
            "markdown_start_offset": 4,
            "markdown_end_offset": 4,
            "markdown_start_line": 1,
            "markdown_end_line": 1,
        },
        {
            "markdown_start_offset": True,
            "markdown_end_offset": 4,
            "markdown_start_line": 1,
            "markdown_end_line": 1,
        },
        {"page_start_index": 1, "page_end_index": 2, "page_indices_json": []},
        {"page_start_index": 1, "page_end_index": 2, "page_indices_json": [2, 1]},
        {"page_start_index": 1, "page_end_index": 2, "page_indices_json": [1, 1]},
        {"page_start_index": 1, "page_end_index": 2, "page_indices_json": [1, 3]},
        {
            "proof_markdown_start_offset": 1,
            "proof_markdown_end_offset": None,
        },
        {
            "proof_page_start_index": 0,
            "proof_page_end_index": 1,
            "proof_page_indices_json": [1, 0],
        },
    ],
)
def test_statement_index_scalar_hydration_failure_reports_row_identity(
    overrides: dict[str, object],
) -> None:
    document_id = uuid4()
    values: dict[str, object] = {
        "id": uuid4(),
        "document_id": document_id,
        "statement_index": 7,
        "statement_type": "Theorem",
        "system_number": "8",
        "statement_text": "Trusted stored statement.",
        "statement_text_origin": "llm",
        "page_indices_json": [],
        "pdf_regions_json": [],
        "line_regions_json": [],
        "proof_page_indices_json": [],
        "proof_pdf_regions_json": [],
        "proof_line_regions_json": [],
        "equations": [],
        "references": [],
        "used_by": [],
    }
    values.update(overrides)
    statement = DocumentStatement(**values)  # type: ignore[arg-type]

    with pytest.raises(StatementIndexStorageInvariantError) as exc_info:
        _hydrate_statement_index_record(statement)

    message = str(exc_info.value)
    assert "durable scalar invariant" in message
    assert str(document_id) in message
    assert "statement_index=7" in message


def test_statement_index_hydration_does_not_revalidate_or_repair_pointer_members() -> (
    None
):
    page_indices = [1, 3]
    proof_page_indices = [2, 5]
    equations = cast(list[str], ["2.1", "1.1", "2.1", 7])
    references = cast(list[int], [4, 2, 4, False, "reference"])
    used_by = cast(list[int], [8, 1, 8, True, "used-by"])
    statement = DocumentStatement(
        id=uuid4(),
        document_id=uuid4(),
        statement_index=7,
        statement_type="Theorem",
        system_number="8",
        statement_text="Trusted stored statement.",
        statement_text_origin="llm",
        page_start_index=1,
        page_end_index=3,
        page_indices_json=page_indices,
        pdf_regions_json=[],
        line_regions_json=[],
        proof_page_start_index=2,
        proof_page_end_index=5,
        proof_page_indices_json=proof_page_indices,
        proof_pdf_regions_json=[],
        proof_line_regions_json=[],
        equations=equations,
        references=references,
        used_by=used_by,
    )

    record = _hydrate_statement_index_record(statement)

    assert record.page_coverage == StatementPageCoverage(indices=(1, 3))
    assert record.proof_page_coverage == StatementPageCoverage(indices=(2, 5))
    assert record.equations == equations
    assert record.references == references
    assert record.used_by == used_by
    assert record.equations is not equations
    assert record.references is not references
    assert record.used_by is not used_by


async def test_statement_index_round_trips_valid_pointer_payload(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "references": [1, 1, {"resolved_index": 1}],
                "used_by": [999],
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "statement": "Theorem 2.",
                "references": [
                    0,
                    0,
                    {"resolved_index": 0},
                ],
                "used_by": [{"statement_index": 0}],
            },
            {
                "index": 2,
                "type": "Corollary",
                "author_label": "3",
                "statement": "Corollary 3.",
                "references": [],
                "used_by": [3],
            },
            {
                "index": 3,
                "type": "Proposition",
                "author_label": "4",
                "statement": "Proposition 4.",
                "references": [
                    {"resolved_index": 2},
                    0,
                    2,
                    {"resolved_index": 1},
                    {"resolved_index": 0},
                ],
                "used_by": [0],
            },
        ]
    }

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        rows = (
            await session.scalars(
                select(DocumentStatement)
                .where(DocumentStatement.document_id == document_id)
                .order_by(DocumentStatement.statement_index.asc())
            )
        ).all()
        service = StatementIndexQueries(session)
        first_export = await service.list_by_document(document_id=document_id)

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        rows_after_replace = (
            await session.scalars(
                select(DocumentStatement)
                .where(DocumentStatement.document_id == document_id)
                .order_by(DocumentStatement.statement_index.asc())
            )
        ).all()
        service = StatementIndexQueries(session)
        second_export = await service.list_by_document(document_id=document_id)

    rows_by_index = {row.statement_index: row for row in rows}
    rows_after_replace_by_index = {
        row.statement_index: row for row in rows_after_replace
    }
    assert set(rows_by_index) == {0, 1, 2, 3}
    assert set(rows_after_replace_by_index) == {0, 1, 2, 3}
    assert rows_by_index[0].references == [1]
    assert rows_by_index[0].used_by == [1, 3]
    assert rows_by_index[1].references == [0]
    assert rows_by_index[1].used_by == [0, 3]
    assert rows_by_index[2].references == []
    assert rows_by_index[2].used_by == [3]
    assert rows_by_index[3].references == [2, 0, 1]
    assert rows_by_index[3].used_by == []
    assert rows_after_replace_by_index[3].references == [2, 0, 1]
    assert first_export[0].references == [1]
    assert first_export[0].used_by == [1, 3]
    assert first_export[1].references == [0]
    assert first_export[1].used_by == [0, 3]
    assert first_export[2].references == []
    assert first_export[2].used_by == [3]
    assert first_export[3].references == [2, 0, 1]
    assert first_export[3].used_by == []
    assert second_export[0].references == [1]
    assert second_export[0].used_by == [1, 3]
    assert second_export[1].references == [0]
    assert second_export[1].used_by == [0, 3]
    assert second_export[2].references == []
    assert second_export[2].used_by == [3]
    assert second_export[3].references == [2, 0, 1]
    assert second_export[3].used_by == []
    assert all(
        isinstance(pointer_index, int) and not isinstance(pointer_index, bool)
        for statement in [*first_export, *second_export]
        for pointer_index in [*statement.references, *statement.used_by]
    )


def test_statement_index_projects_reference_pointer_losses() -> None:
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "references": [
                    2,
                    2,
                    {"resolved_index": 3},
                    {"raw": "Theorem 9", "resolved_index": None},
                    {"raw": "Lemma 2"},
                    True,
                    {"resolved_index": True},
                    {"resolved_index": "4"},
                    {"resolved_index": ["bad"]},
                    {"resolved_index": {"bad": 1}},
                    {"resolved_index": SimpleNamespace(value=5)},
                    "3",
                    ["nested"],
                    None,
                    4.5,
                    {"resolved_index": 2},
                    1,
                ],
            }
        ]
    }

    resolved = _app_resolved(payload)

    assert resolved.as_dict()["statements"][0]["references"] == [2, 3, 1]
    assert resolved.statement_rows()[0].references == (2, 3, 1)


def test_statement_index_rejects_non_list_references_payload() -> None:
    payload = {
        "statements": [
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "1",
                "statement": "Lemma 1.",
                "references": {"resolved_index": 1},
            }
        ]
    }

    with pytest.raises(StatementIndexContractError, match="references must be a list"):
        _app_resolved(payload)


async def test_statement_index_replacement_is_idempotent_and_dedupes_label_results(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        repository = StatementIndexRepository(session)
        payload = _resolved_payload()
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        await repository.replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        statement_count = await session.scalar(select(func.count(DocumentStatement.id)))
        label_count = await session.scalar(
            select(func.count()).select_from(DocumentStatementLabel)
        )
        assert statement_count == 2
        assert label_count == 4

        by_label = await StatementIndexQueries(session).find_by_label(
            document_id=document_id,
            statement_type="Lemma",
            label="1",
        )
        assert [item.statement_index for item in by_label] == [0]


async def test_mentioned_statement_resolver_finds_metadata_in_longer_message(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "4.1",
                            "statement": "Theorem 4.1.",
                        },
                        {
                            "index": 1,
                            "type": "Proposition",
                            "author_label": "4.3",
                            "statement": "Proposition 4.3.",
                        },
                        {
                            "index": 2,
                            "type": "Lemma",
                            "author_label": "4.5",
                            "statement": "Lemma 4.5.",
                            "proof": "Proof of Lemma 4.5.",
                            "markdown_start_line": 120,
                            "markdown_end_line": 128,
                            "proof_markdown_start_line": 129,
                            "proof_markdown_end_line": 160,
                            "references": [0, 1],
                        },
                        {
                            "index": 3,
                            "type": "Theorem",
                            "author_label": "4.7",
                            "statement": "Theorem 4.7.",
                            "references": [2],
                        },
                    ]
                }
            ),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.commit()

    async with session_factory() as session:
        mentions = await resolve_mentioned_statement_context(
            session=session,
            document_id=document_id,
            text="How does Lemma 4.5 depend on previous results?",
        )

    assert [mention.to_metadata() for mention in mentions] == [
        {
            "statement_index": 2,
            "name": "Lemma 4.5",
            "reference_names": ["Theorem 4.1", "Proposition 4.3"],
            "used_by_names": ["Theorem 4.7"],
            "markdown_start_line": 120,
            "markdown_end_line": 128,
            "proof_markdown_start_line": 129,
            "proof_markdown_end_line": 160,
        }
    ]


async def test_mentioned_statement_resolver_rejects_dangling_relationships(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Lemma",
                            "author_label": "4.5",
                            "statement": "Lemma 4.5.",
                        }
                    ]
                }
            ),
            ocr_markdown=OCR_MARKDOWN,
        )
        row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )
        assert row is not None
        row.references = [999]
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(
            StatementIndexContractError, match="target_statement_index=999"
        ):
            await resolve_mentioned_statement_context(
                session=session,
                document_id=document_id,
                text="How does Lemma 4.5 depend on previous results?",
            )


async def test_mentioned_statement_resolver_preserves_order_dedupes_and_applies_limit(
    session_factory,
) -> None:
    document_id = await _seed_mention_boundary_index(session_factory)

    async with session_factory() as session:
        mentions = await _mention_statement_indices(
            session,
            document_id=document_id,
            text="Does teorem 2.1 use LEMMA 4.5? Lemma 4.5 appears twice.",
        )
        bare_number = await _mention_statement_indices(
            session,
            document_id=document_id,
            text="Does 4.5 appear here?",
        )
        limited = await _mention_statement_indices(
            session,
            document_id=document_id,
            text=(
                "Proposition 3-A:2, Theorem 2.1, and Lemma 4.5. "
                "Proposition 3-A:2 appears twice."
            ),
            limit=2,
        )

    assert mentions == [2, 0]
    assert bare_number == []
    assert limited == [1, 2]


async def test_mentioned_statement_resolver_rejects_boundary_false_positives(
    session_factory,
) -> None:
    document_id = await _seed_mention_boundary_index(session_factory)

    rejected_texts = [
        "Lemma 4.5abc",
        "Lemma 4.5_extra",
        "Lemma 4.5(foo)",
        "Lemma 4.5'sabc",
        "Use Lemma 4.5(i)(a).",
        "Does 4.5 appear here?",
    ]

    async with session_factory() as session:
        for text in rejected_texts:
            mentions = await _mention_statement_indices(
                session,
                document_id=document_id,
                text=text,
            )
            assert mentions == [], text


async def test_mentioned_statement_resolver_accepts_boundaries_possessives_and_subparts(
    session_factory,
) -> None:
    document_id = await _seed_mention_boundary_index(session_factory)
    cases = [
        ("Lemma 4.5.", [0]),
        ("Lemma 4.5's assertion", [0]),
        ("Lemma 4.5\u2019s proof", [0]),
        ("xLemma 4.5", [0]),
        ("Lemma 4.5(i)", [0]),
        ("Use Theorem 2.1(a).", [2]),
        ("Use Proposition 3-A:2.", [1]),
    ]

    async with session_factory() as session:
        for text, expected_indices in cases:
            mentions = await _mention_statement_indices(
                session,
                document_id=document_id,
                text=text,
            )
            assert mentions == expected_indices, text


async def test_mentioned_statement_resolver_prefers_exact_parenthesized_labels(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=[
            {
                "index": 0,
                "type": "Lemma",
                "author_label": "4.5",
                "statement": "Lemma 4.5.",
            },
            {
                "index": 1,
                "type": "Lemma",
                "author_label": "4.5(i)",
                "statement": "Lemma 4.5(i).",
            },
            {
                "index": 2,
                "type": "Lemma",
                "author_label": "4.5(foo)",
                "statement": "Lemma 4.5(foo).",
            },
        ],
    )

    async with session_factory() as session:
        subpart_mentions = await resolve_mentioned_statement_context(
            session=session,
            document_id=document_id,
            text="Use Lemma 4.5(i).",
        )
        arbitrary_parenthesized_mentions = await resolve_mentioned_statement_context(
            session=session,
            document_id=document_id,
            text="Use Lemma 4.5(foo).",
        )
        possessive_subpart_mentions = await resolve_mentioned_statement_context(
            session=session,
            document_id=document_id,
            text="Use Lemma 4.5(i)'s proof.",
        )

    assert [mention.statement_index for mention in subpart_mentions] == [1]
    assert [
        mention.statement_index for mention in arbitrary_parenthesized_mentions
    ] == [2]
    assert [mention.statement_index for mention in possessive_subpart_mentions] == [1]


async def _seed_statement_search_index(session_factory):
    first_document_id = uuid4()
    second_document_id = uuid4()
    other_document_id = uuid4()
    theorem_text = "Theorem 2. Spectral gap."
    proof_text = "Proof uses compactness from Lemma 1."
    first_ocr_markdown = "\n".join(
        (
            "Lemma 1. Compactness.",
            proof_text,
            "Intervening lemma.",
            theorem_text,
        )
    )
    proof_start = first_ocr_markdown.index(proof_text)
    theorem_start = first_ocr_markdown.index(theorem_text)

    async with session_factory() as session:
        first_document = Document(
            id=first_document_id,
            title="Alpha Notes",
            original_filename="alpha.pdf",
            file_size=15,
            checksum_sha256="b" * 64,
            status=DocumentStatus.statements_ready,
        )
        second_document = Document(
            id=second_document_id,
            title="Beta Notes",
            original_filename="beta.pdf",
            file_size=15,
            checksum_sha256="c" * 64,
            status=DocumentStatus.statements_ready,
        )
        other_document = Document(
            id=other_document_id,
            title="Other Notes",
            original_filename="other.pdf",
            file_size=15,
            checksum_sha256="d" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add_all([first_document, second_document, other_document])
        await session.flush()
        session.add_all(
            [
                DocumentArtifact(
                    document_id=first_document_id,
                    ocr_markdown=first_ocr_markdown,
                    ocr_blocks_json=[],
                ),
                DocumentArtifact(
                    document_id=second_document_id,
                    ocr_markdown="Theorem 2. Duplicate statement.",
                    ocr_blocks_json=[],
                ),
                DocumentArtifact(
                    document_id=other_document_id,
                    ocr_markdown="Theorem 2. Cross project spectral result.",
                    ocr_blocks_json=[],
                ),
            ]
        )
        repository = StatementIndexRepository(session)
        await repository.replace_for_document(
            document_id=first_document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Lemma",
                            "author_label": "1",
                            "statement": "Lemma 1. Compactness estimate.",
                            "proof": "Proof of compactness.",
                            "markdown_start_offset": 0,
                            "markdown_end_offset": 21,
                            "pdf_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                            "line_regions": [
                                {"page_index": 0, "block_index": 0, "line_index": 1}
                            ],
                            "references": [],
                        },
                        {
                            "index": 1,
                            "type": "Theorem",
                            "author_label": "2",
                            "system_number": "II",
                            "statement": theorem_text,
                            "proof": proof_text,
                            "markdown_start_offset": theorem_start,
                            "markdown_end_offset": theorem_start + len(theorem_text),
                            "proof_markdown_start_offset": proof_start,
                            "proof_markdown_end_offset": proof_start + len(proof_text),
                            "proof_pdf_regions": [
                                {"page_index": 1, "bbox_2d": [2, 3, 4, 5]}
                            ],
                            "proof_line_regions": [
                                {"page_index": 1, "global_line_index": 3}
                            ],
                            "proof_location": {
                                "schema_version": "statement-location-v5",
                                "text_locations": [
                                    {
                                        "source_kind": "proof",
                                        "span": {
                                            "start_offset": proof_start,
                                            "end_offset": proof_start + len(proof_text),
                                        },
                                        "role": "canonical",
                                        "source_order": 0,
                                        "navigation": True,
                                        "atomic_chunk_protection": True,
                                    }
                                ],
                                "geometry_slices": [
                                    {
                                        "text_location_index": 0,
                                        "span": {
                                            "start_offset": proof_start,
                                            "end_offset": proof_start + len(proof_text),
                                        },
                                        "pdf_regions": [
                                            {
                                                "page_index": 1,
                                                "bbox_2d": [2, 3, 4, 5],
                                            }
                                        ],
                                        "line_regions": [],
                                    }
                                ],
                            },
                            "equations": ["2.1"],
                            "references": [0],
                        },
                        {
                            "index": 2,
                            "type": "Corollary",
                            "author_label": "3",
                            "statement": "Corollary 3. Uses Theorem 2.",
                            "references": [1],
                        },
                        {
                            "index": 3,
                            "type": "Proposition",
                            "author_label": "4",
                            "statement": "Proposition 4. Long type typo target.",
                        },
                        {
                            "index": 4,
                            "type": "Theorem",
                            "author_label": "1",
                            "statement": "Theorem 1. Parent theorem.",
                        },
                        {
                            "index": 5,
                            "type": "Theorem",
                            "author_label": "1(i)",
                            "statement": "Theorem 1(i). Subitem theorem.",
                        },
                    ]
                }
            ),
            ocr_markdown=first_ocr_markdown,
        )
        await repository.replace_for_document(
            document_id=second_document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "2",
                            "statement": "Theorem 2. Duplicate project result.",
                        }
                    ]
                }
            ),
            ocr_markdown="Theorem 2. Duplicate statement.",
        )
        await repository.replace_for_document(
            document_id=other_document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "2",
                            "statement": "Theorem 2. Other project spectral result.",
                        }
                    ]
                }
            ),
            ocr_markdown="Theorem 2. Cross project spectral result.",
        )
        await session.commit()

    return first_document_id, second_document_id, other_document_id


async def test_statement_search_exact_lookup_returns_statement_relationships_and_locations(
    session_factory,
    monkeypatch,
) -> None:
    first_document_id, _, _ = await _seed_statement_search_index(session_factory)
    label_lookups: list[tuple[object, tuple[object, ...]]] = []
    relationship_lookups: list[list[int]] = []
    original_find_by_labels = StatementIndexQueries.find_by_labels
    original_get_statements_by_indices = StatementIndexQueries.get_statements_by_indices

    async def record_find_by_labels(self, **kwargs):
        label_lookups.append((kwargs["document_id"], tuple(kwargs["labels"])))
        return await original_find_by_labels(self, **kwargs)

    async def record_get_statements_by_indices(self, **kwargs):
        relationship_lookups.append(list(kwargs["statement_indices"]))
        return await original_get_statements_by_indices(self, **kwargs)

    async def reject_full_document_scan(self, **kwargs):
        del self, kwargs
        raise AssertionError("exact statement search must not scan full document rows")

    monkeypatch.setattr(
        StatementIndexQueries,
        "find_by_labels",
        record_find_by_labels,
    )
    monkeypatch.setattr(
        StatementIndexQueries,
        "get_statements_by_indices",
        record_get_statements_by_indices,
    )
    monkeypatch.setattr(
        StatementIndexQueries,
        "list_document_statement_records",
        reject_full_document_scan,
    )

    async with session_factory() as session:
        exact = await StatementNameSearch(session).search_document_statement(
            document_id=first_document_id,
            query="THEOREM 2",
        )

    assert exact is not None
    assert (exact["document_title"], exact["name"]) == ("Alpha Notes", "Theorem 2")
    assert exact["statement"] == "Theorem 2. Spectral gap."
    assert exact["proof"] == "Proof uses compactness from Lemma 1."
    assert exact["markdown_location"] == {
        "start_line": 4,
        "end_line": 4,
        "start_offset": 78,
        "end_offset": 102,
    }
    assert exact["proof_markdown_location"] == {
        "start_line": 2,
        "end_line": 2,
        "start_offset": 22,
        "end_offset": 58,
    }
    assert exact["equations"] == ["2.1"]
    assert exact["references"] == ["Lemma 1"]
    assert exact["used_by"] == ["Corollary 3"]
    assert exact["name_resolution"] == {
        "method": "exact",
        "type_match_method": "exact",
        "ambiguous": False,
        "candidate_count": 1,
    }
    assert "proof_pdf_regions" not in exact
    assert "citation_id" not in exact
    assert label_lookups == [(first_document_id, ("2",))]
    assert relationship_lookups == [[0, 2]]


async def test_statement_search_normalizes_case_whitespace_and_limited_type_typos(
    session_factory,
) -> None:
    first_document_id, _, _ = await _seed_statement_search_index(session_factory)
    cases = [
        (" theorem   2. ", "Theorem 2"),
        ("theorm 2", "Theorem 2"),
        ("there 2", "Theorem 2"),
        ("xheorem 2", "Theorem 2"),
        ("thexxm 2", "Theorem 2"),
        ("lema 1", "Lemma 1"),
        ("proposiion 4", "Proposition 4"),
    ]

    async with session_factory() as session:
        service = StatementNameSearch(session)
        for query, expected_name in cases:
            result = await service.search_document_statement(
                document_id=first_document_id,
                query=query,
            )
            assert result is not None, query
            assert (result["document_title"], result["name"]) == (
                "Alpha Notes",
                expected_name,
            )


async def test_statement_search_scopes_results_to_document(session_factory) -> None:
    (
        first_document_id,
        second_document_id,
        other_document_id,
    ) = await _seed_statement_search_index(session_factory)

    async with session_factory() as session:
        service = StatementNameSearch(session)
        first_result = await service.search_document_statement(
            document_id=first_document_id,
            query="Theorem 2",
        )
        second_result = await service.search_document_statement(
            document_id=second_document_id,
            query="Theorem 2",
        )
        other_result = await service.search_document_statement(
            document_id=other_document_id,
            query="Theorem 2",
        )

    assert first_result is not None
    assert (first_result["document_title"], first_result["name"]) == (
        "Alpha Notes",
        "Theorem 2",
    )
    assert second_result is not None
    assert (second_result["document_title"], second_result["name"]) == (
        "Beta Notes",
        "Theorem 2",
    )
    assert other_result is not None
    assert (other_result["document_title"], other_result["name"]) == (
        "Other Notes",
        "Theorem 2",
    )


async def test_statement_search_distinguishes_parenthesized_labels(
    session_factory,
) -> None:
    first_document_id, _, _ = await _seed_statement_search_index(session_factory)

    async with session_factory() as session:
        service = StatementNameSearch(session)
        parent_result = await service.search_document_statement(
            document_id=first_document_id,
            query="Theorem 1",
        )
        subitem_result = await service.search_document_statement(
            document_id=first_document_id,
            query="Theorem 1(i)",
        )

    assert parent_result is not None
    assert (parent_result["document_title"], parent_result["name"]) == (
        "Alpha Notes",
        "Theorem 1",
    )
    assert subitem_result is not None
    assert (subitem_result["document_title"], subitem_result["name"]) == (
        "Alpha Notes",
        "Theorem 1(i)",
    )


async def test_statement_search_returns_none_for_invalid_or_missing_queries(
    session_factory,
) -> None:
    first_document_id, _, _ = await _seed_statement_search_index(session_factory)
    queries = [
        "   ",
        "Lemma",
        "Theorem 9",
        "2",
    ]

    async with session_factory() as session:
        service = StatementNameSearch(session)
        for query in queries:
            assert (
                await service.search_document_statement(
                    document_id=first_document_id,
                    query=query,
                )
                is None
            ), query


async def test_statement_search_with_source_returns_compact_statement_artifact(
    session_factory,
) -> None:
    first_document_id, _, _ = await _seed_statement_search_index(session_factory)

    async with session_factory() as session:
        service = StatementNameSearch(session)
        exact = await service.search_document_statement(
            document_id=first_document_id,
            query="THEOREM 2",
        )
        exact_with_source = await service.search_document_statement_with_source(
            document_id=first_document_id,
            query="THEOREM 2",
        )

    assert exact_with_source is not None
    exact_model, exact_artifact = exact_with_source
    assert exact_model == exact
    assert exact_artifact == {
        "citationId": f"{first_document_id}:statement:1",
        "documentId": str(first_document_id),
        "title": "Alpha Notes",
        "statementIndex": 1,
        "name": "Theorem 2",
        "target": {
            "kind": "pdf",
            "pageIndices": [1],
            "regions": [{"page_index": 1, "bbox_2d": [2.0, 3.0, 4.0, 5.0]}],
        },
    }


async def test_statement_search_rejects_dangling_relationship_pointers(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        row = await session.scalar(
            select(DocumentStatement).where(
                DocumentStatement.document_id == document_id,
                DocumentStatement.statement_index == 0,
            )
        )
        assert row is not None
        row.references = [999]
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(
            StatementIndexContractError, match="target_statement_index=999"
        ):
            await StatementNameSearch(session).search_document_statement(
                document_id=document_id,
                query="Lemma 1",
            )


async def test_statement_index_rows_are_deleted_with_document(session_factory) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        document = await session.get(Document, document_id)
        assert document is not None
        await session.delete(document)
        await session.commit()

    async with session_factory() as session:
        statement_count = await session.scalar(select(func.count(DocumentStatement.id)))
        label_count = await session.scalar(
            select(func.count()).select_from(DocumentStatementLabel)
        )
        assert statement_count == 0
        assert label_count == 0
