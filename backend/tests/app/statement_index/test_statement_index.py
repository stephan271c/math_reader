from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import func, select

import app.statement_index.name_search as statement_name_search_module
from app.documents.alignment.reader import (
    AlignmentInvariantError,
    AlignmentUnavailableError,
)
from app.documents.alignment.resolver import ResolvedMarkdownGeometry
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.documents.regions import (
    AppPdfRegion,
)
from app.rag.retrieval_results import RetrievalResult
from app.statement_index.context import statement_metadata_for_retrieval_results
from app.statement_index.contracts import (
    StatementIndexContractError,
)
from app.statement_index.mentions import resolve_mentioned_statement_context
from app.statement_index.models import (
    DocumentStatement,
    DocumentStatementEdge,
    DocumentStatementLabel,
)
from app.statement_index.name_search import StatementNameSearch
from app.statement_index.queries import (
    StatementIndexQueries,
)
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.schemas import (
    SelectedStatementSpan,
    StatementIndexRecord,
    StatementRetrievalGraphRecord,
)
from tests.app.statement_index.raw_row_seeding import seed_statement_index_rows
from tests.app.statement_index.statement_index_test_support import (
    OCR_MARKDOWN,
)
from tests.app.statement_index.statement_index_test_support import (
    app_resolved as _app_resolved,
)
from tests.app.statement_index.statement_index_test_support import (
    resolved_payload as _resolved_payload,
)
from tests.app.statement_index.statement_index_test_support import (
    seed_document as _seed_document,
)
from tests.app.statement_index.statement_index_test_support import (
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
                "markdown_start_offset": 0,
                "markdown_end_offset": 1,
            },
            {
                "index": 1,
                "type": "Proposition",
                "author_label": "3-A:2",
                "statement": "Proposition 3-A:2.",
                "markdown_start_offset": 1,
                "markdown_end_offset": 2,
            },
            {
                "index": 2,
                "type": "Theorem",
                "author_label": "2.1",
                "statement": "Theorem 2.1.",
                "markdown_start_offset": 2,
                "markdown_end_offset": 3,
            },
            {
                "index": 3,
                "type": "Lemma",
                "author_label": "4.5(i)(a)",
                "statement": "Lemma 4.5(i)(a).",
                "markdown_start_offset": 3,
                "markdown_end_offset": 4,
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
        await repository.publish_for_document(
            document_id=document_id,
            app_resolved_statements=_app_resolved(_resolved_payload()),
            ocr_markdown=OCR_MARKDOWN,
        )
        await session.flush()

        with pytest.raises(
            StatementIndexContractError, match="unknown statement index"
        ):
            await repository.publish_for_document(
                document_id=document_id,
                app_resolved_statements=_app_resolved(
                    {
                        "statements": [
                            {
                                "index": 0,
                                "type": "Lemma",
                                "author_label": "1",
                                "statement": "Replacement with bad pointer.",
                                "markdown_start_offset": 0,
                                "markdown_end_offset": 1,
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
        await seed_statement_index_rows(
            session,
            document_id=document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "4.1",
                            "statement": "Theorem 4.1.",
                            "markdown_start_offset": 0,
                            "markdown_end_offset": 1,
                        },
                        {
                            "index": 1,
                            "type": "Theorem",
                            "author_label": "4.1",
                            "statement": "Historical duplicate display name.",
                            "markdown_start_offset": 1,
                            "markdown_end_offset": 2,
                        },
                        {
                            "index": 2,
                            "type": "Lemma",
                            "author_label": "4.5",
                            "statement": "Lemma 4.5.",
                            "markdown_start_offset": 2,
                            "markdown_end_offset": 3,
                            "references": [0, 1, 1],
                        },
                        {
                            "index": 3,
                            "type": "Corollary",
                            "author_label": "4.6",
                            "statement": "Corollary 4.6.",
                            "markdown_start_offset": 3,
                            "markdown_end_offset": 4,
                            "references": [2],
                        },
                    ]
                }
            ),
            ocr_markdown=OCR_MARKDOWN,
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


async def test_retrieval_metadata_omits_semantic_text_beside_ocr_chunk() -> None:
    document_id = uuid4()
    ocr_chunk = r"Theorem 7. Let $x^{\prime}$ be fixed."
    semantic_statement = r"Theorem 7. Let $x^\prime$ be fixed."
    result = RetrievalResult(
        document_id=document_id,
        chunk_id="chunk-semantic-text",
        score=0.9,
        text=ocr_chunk,
        markdown_start_offset=0,
        markdown_end_offset=len(ocr_chunk),
        markdown_start_line=1,
        markdown_end_line=1,
        page_indices=[],
        pdf_regions=[],
        line_regions=[],
        statement_indices=[7],
        math_spans=[],
    )

    class FocusedQueries:
        async def get_retrieval_graph_by_indices(self, **kwargs):
            assert kwargs == {
                "document_id": document_id,
                "statement_indices": [7],
            }
            return [
                StatementRetrievalGraphRecord(
                    document_id=document_id,
                    statement_index=7,
                    name="Theorem 7",
                    statement_text=semantic_statement,
                    references=(),
                    used_by=(),
                )
            ]

        async def get_display_names_by_indices(self, **kwargs):
            assert kwargs == {
                "document_id": document_id,
                "statement_indices": [],
            }
            return []

    contexts = await statement_metadata_for_retrieval_results(
        queries=FocusedQueries(),  # type: ignore[arg-type]
        results=[result],
    )

    assert result.text == ocr_chunk
    assert contexts[(document_id, result.chunk_id)] == [
        {
            "name": "Theorem 7",
            "references": [],
            "used_by": [],
        }
    ]
    assert semantic_statement not in str(contexts)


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
        await seed_statement_index_rows(
            session,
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

    assert payload_statement.source_span == SelectedStatementSpan(
        start_offset=0,
        end_offset=11,
    )
    assert payload_statement.proof_source_span == SelectedStatementSpan(
        start_offset=12,
        end_offset=29,
    )
    assert payload_statement.references == []
    assert payload_statement.used_by == [1]

    assert lemma is not None
    assert lemma.statement_text == "Lemma 1. A."
    assert lemma.proof_text == "Proof of Lemma 1."
    assert lemma.source_span == SelectedStatementSpan(
        start_offset=0,
        end_offset=11,
    )
    assert lemma.proof_source_span == SelectedStatementSpan(
        start_offset=12,
        end_offset=29,
    )
    assert lemma.references == []
    assert lemma.used_by == [1]

    assert stored_lemma is not None
    assert stored_lemma.markdown_start_offset == 0
    assert stored_lemma.markdown_end_offset == 11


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
                "proof": "Proof.",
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
                "markdown_start_offset": 0,
                "markdown_end_offset": 1,
                "references": [1, 1, {"resolved_index": 1}],
                "used_by": [999],
            },
            {
                "index": 1,
                "type": "Theorem",
                "author_label": "2",
                "statement": "Theorem 2.",
                "markdown_start_offset": 1,
                "markdown_end_offset": 2,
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
                "markdown_start_offset": 2,
                "markdown_end_offset": 3,
                "references": [],
                "used_by": [3],
            },
            {
                "index": 3,
                "type": "Proposition",
                "author_label": "4",
                "statement": "Proposition 4.",
                "markdown_start_offset": 3,
                "markdown_end_offset": 4,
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
        await seed_statement_index_rows(
            session,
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
        await seed_statement_index_rows(
            session,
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
        payload = _resolved_payload()
        await seed_statement_index_rows(
            session,
            document_id=document_id,
            app_resolved_statements=_app_resolved(payload),
            ocr_markdown=OCR_MARKDOWN,
        )
        await seed_statement_index_rows(
            session,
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
        await seed_statement_index_rows(
            session,
            document_id=document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "4.1",
                            "statement": "Theorem 4.1.",
                            "markdown_start_offset": 0,
                            "markdown_end_offset": 1,
                        },
                        {
                            "index": 1,
                            "type": "Proposition",
                            "author_label": "4.3",
                            "statement": "Proposition 4.3.",
                            "markdown_start_offset": 1,
                            "markdown_end_offset": 2,
                        },
                        {
                            "index": 2,
                            "type": "Lemma",
                            "author_label": "4.5",
                            "statement": "Lemma 4.5.",
                            "proof": "Proof of Lemma 4.5.",
                            "markdown_start_offset": 2,
                            "markdown_end_offset": 3,
                            "proof_markdown_start_offset": 3,
                            "proof_markdown_end_offset": 4,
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
                            "markdown_start_offset": 4,
                            "markdown_end_offset": 5,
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
            "markdown_start_line": None,
            "markdown_end_line": None,
            "proof_markdown_start_line": None,
            "proof_markdown_end_line": None,
        }
    ]


async def test_mentioned_statement_resolver_preserves_order_dedupes_and_applies_limit(
    session_factory,
) -> None:
    document_id = await _seed_mention_boundary_index(session_factory)

    async with session_factory() as session:
        mentions = await _mention_statement_indices(
            session,
            document_id=document_id,
            text="Does Theorem 2.1 use LEMMA 4.5? Lemma 4.5 appears twice.",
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
        ("xLemma 4.5", []),
        ("Lemma 4.5(i)", []),
        ("Use Theorem 2.1(a).", []),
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
                "markdown_start_offset": 0,
                "markdown_end_offset": 1,
            },
            {
                "index": 1,
                "type": "Lemma",
                "author_label": "4.5(i)",
                "statement": "Lemma 4.5(i).",
                "markdown_start_offset": 1,
                "markdown_end_offset": 2,
            },
            {
                "index": 2,
                "type": "Lemma",
                "author_label": "4.5(foo)",
                "statement": "Lemma 4.5(foo).",
                "markdown_start_offset": 2,
                "markdown_end_offset": 3,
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
            status=DocumentStatus.statements_ready,
        )
        second_document = Document(
            id=second_document_id,
            title="Beta Notes",
            original_filename="beta.pdf",
            status=DocumentStatus.statements_ready,
        )
        other_document = Document(
            id=other_document_id,
            title="Other Notes",
            original_filename="other.pdf",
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
        await seed_statement_index_rows(
            session,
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
                            "proof_markdown_start_offset": proof_start,
                            "proof_markdown_end_offset": proof_start + 1,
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
                                "schema_version": "statement-location-v1",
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
                            "markdown_start_offset": 0,
                            "markdown_end_offset": 1,
                            "references": [1],
                        },
                        {
                            "index": 3,
                            "type": "Proposition",
                            "author_label": "4",
                            "statement": "Proposition 4. Long type typo target.",
                            "markdown_start_offset": 1,
                            "markdown_end_offset": 2,
                        },
                        {
                            "index": 4,
                            "type": "Theorem",
                            "author_label": "1",
                            "statement": "Theorem 1. Parent theorem.",
                            "markdown_start_offset": 2,
                            "markdown_end_offset": 3,
                        },
                        {
                            "index": 5,
                            "type": "Theorem",
                            "author_label": "1(i)",
                            "statement": "Theorem 1(i). Subitem theorem.",
                            "markdown_start_offset": 3,
                            "markdown_end_offset": 4,
                        },
                    ]
                }
            ),
            ocr_markdown=first_ocr_markdown,
        )
        await seed_statement_index_rows(
            session,
            document_id=second_document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "2",
                            "statement": "Theorem 2. Duplicate project result.",
                            "markdown_start_offset": 0,
                            "markdown_end_offset": 1,
                        }
                    ]
                }
            ),
            ocr_markdown="Theorem 2. Duplicate statement.",
        )
        await seed_statement_index_rows(
            session,
            document_id=other_document_id,
            app_resolved_statements=_app_resolved(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "2",
                            "statement": "Theorem 2. Other project spectral result.",
                            "markdown_start_offset": 0,
                            "markdown_end_offset": 1,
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

    assert exact == {
        "matches": [
            {
                "name": "Theorem 2",
                "statement": "Theorem 2. Spectral gap.",
                "source": "project",
                "reference": "alpha.pdf",
                "file_path": f"/documents/{first_document_id}.md",
                "start_line": 4,
                "proof": "Proof uses compactness from Lemma 1.",
                "references": ["Lemma 1"],
                "used_by": ["Corollary 3"],
                "source_ref": f"{first_document_id}:statement:1",
            }
        ]
    }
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
            assert [match["name"] for match in result["matches"]] == [expected_name], (
                query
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

    assert [match["statement"] for match in first_result["matches"]] == [
        "Theorem 2. Spectral gap."
    ]
    assert [match["statement"] for match in second_result["matches"]] == [
        "Theorem 2. Duplicate project result."
    ]
    assert [match["statement"] for match in other_result["matches"]] == [
        "Theorem 2. Other project spectral result."
    ]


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

    assert [match["name"] for match in parent_result["matches"]] == ["Theorem 1"]
    assert [match["name"] for match in subitem_result["matches"]] == ["Theorem 1(i)"]


async def test_statement_search_returns_empty_matches_for_invalid_or_missing_queries(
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
            assert await service.search_document_statement(
                document_id=first_document_id,
                query=query,
            ) == {"matches": []}, query


async def test_statement_search_caps_duplicate_name_candidates_at_five(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    statements = [
        {
            "index": index,
            "type": "Theorem",
            "author_label": "8",
            "statement": f"Theorem 8. Candidate {index}.",
            "markdown_start_offset": index,
            "markdown_end_offset": index + 1,
        }
        for index in range(7)
    ]
    async with session_factory() as session:
        await seed_statement_index_rows(
            session,
            document_id=document_id,
            app_resolved_statements=_app_resolved({"statements": statements}),
            ocr_markdown="\n".join(item["statement"] for item in statements),
        )
        await session.commit()

    async with session_factory() as session:
        result = await StatementNameSearch(session).search_document_statement(
            document_id=document_id,
            query="Theorem 8",
        )

    assert [match["statement"] for match in result["matches"]] == [
        f"Theorem 8. Candidate {index}." for index in range(5)
    ]
    assert [match["source_ref"] for match in result["matches"]] == [
        f"{document_id}:statement:{index}" for index in range(5)
    ]


async def test_statement_search_with_source_returns_compact_statement_artifact(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved_spans = []

    async def resolve(_document_id, spans, *, session):
        del session
        resolved_spans.extend(spans)
        return tuple(
            ResolvedMarkdownGeometry(
                span=span,
                pdf_regions=(AppPdfRegion(page_index=1, bbox_2d=(2, 3, 4, 5)),),
                line_regions=(),
            )
            for span in spans
        )

    monkeypatch.setattr(
        statement_name_search_module,
        "resolve_geometry_for_markdown_spans",
        resolve,
    )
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

    exact_model, exact_artifact = exact_with_source
    assert exact_model == exact
    assert [(span.start, span.end) for span in resolved_spans] == [(78, 102)]
    assert exact_artifact == {
        "sources": [
            {
                "citationId": f"{first_document_id}:statement:1",
                "sourceRef": f"{first_document_id}:statement:1",
                "documentId": str(first_document_id),
                "title": "Alpha Notes",
                "statementIndex": 1,
                "name": "Theorem 2",
                "rank": 1,
                "markdownLocation": {
                    "start_line": None,
                    "end_line": None,
                    "start_offset": 78,
                    "end_offset": 102,
                },
                "proofMarkdownLocation": {
                    "start_line": None,
                    "end_line": None,
                    "start_offset": 22,
                    "end_offset": 58,
                },
                "nameResolution": {
                    "method": "exact",
                    "type_match_method": "exact",
                    "ambiguous": False,
                    "candidate_count": 1,
                },
                "target": {
                    "kind": "pdf",
                    "pageIndices": [1],
                    "regions": [{"page_index": 1, "bbox_2d": [2.0, 3.0, 4.0, 5.0]}],
                },
            }
        ]
    }


@pytest.mark.parametrize(
    "alignment_error",
    [
        AlignmentUnavailableError(
            requested_page_indices=[0],
            missing_page_indices=[0],
            stale_page_indices=[],
        ),
        AlignmentUnavailableError(
            requested_page_indices=[0],
            missing_page_indices=[],
            stale_page_indices=[0],
        ),
    ],
)
async def test_statement_search_preserves_match_when_alignment_is_unavailable(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    alignment_error: Exception,
) -> None:
    async def unavailable(*_args, **_kwargs):
        raise alignment_error

    monkeypatch.setattr(
        statement_name_search_module,
        "resolve_geometry_for_markdown_spans",
        unavailable,
    )
    document_id, _, _ = await _seed_statement_search_index(session_factory)

    async with session_factory() as session:
        model_result, artifact = await StatementNameSearch(
            session
        ).search_document_statement_with_source(
            document_id=document_id,
            query="THEOREM 2",
        )

    assert len(model_result["matches"]) == 1
    assert artifact["sources"][0]["target"] is None


@pytest.mark.parametrize("alignment_state", ["stale", "undrawable"])
async def test_statement_search_preserves_match_for_optional_alignment_state(
    session_factory,
    alignment_state: str,
) -> None:
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=[
            {
                "index": 0,
                "type": "Theorem",
                "author_label": "2",
                "statement": "Theorem 2. By Lemma 1, B.",
                "markdown_start_offset": 31,
                "markdown_end_offset": len(OCR_MARKDOWN),
            }
        ],
    )
    async with session_factory() as session:
        page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 0},
        )
        assert page is not None
        if alignment_state == "stale":
            page.ocr_revision += 1
        else:
            page.alignment_json = {"mappings": []}
        await session.commit()

    async with session_factory() as session:
        model_result, artifact = await StatementNameSearch(
            session
        ).search_document_statement_with_source(
            document_id=document_id,
            query="THEOREM 2",
        )

    assert len(model_result["matches"]) == 1
    assert artifact["sources"][0]["target"] is None


async def test_statement_search_propagates_malformed_current_alignment(
    session_factory,
) -> None:
    document_id = uuid4()
    await _seed_statement_index(
        session_factory,
        document_id=document_id,
        statements=[
            {
                "index": 0,
                "type": "Theorem",
                "author_label": "2",
                "statement": "Theorem 2. By Lemma 1, B.",
                "markdown_start_offset": 31,
                "markdown_end_offset": len(OCR_MARKDOWN),
            }
        ],
    )
    async with session_factory() as session:
        page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 0},
        )
        assert page is not None
        page.alignment_json = {"mappings": [{"markdown_start": "malformed"}]}
        await session.commit()

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError):
            await StatementNameSearch(session).search_document_statement_with_source(
                document_id=document_id,
                query="THEOREM 2",
            )


async def test_statement_search_propagates_unexpected_geometry_failure(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defect = RuntimeError("unexpected repository failure")

    async def fail(*_args, **_kwargs):
        raise defect

    monkeypatch.setattr(
        statement_name_search_module,
        "resolve_geometry_for_markdown_spans",
        fail,
    )
    document_id, _, _ = await _seed_statement_search_index(session_factory)

    async with session_factory() as session:
        with pytest.raises(RuntimeError) as exc_info:
            await StatementNameSearch(session).search_document_statement_with_source(
                document_id=document_id,
                query="THEOREM 2",
            )

    assert exc_info.value is defect


async def test_statement_index_rows_are_deleted_with_document(session_factory) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)

    async with session_factory() as session:
        await seed_statement_index_rows(
            session,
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
        edge_count = await session.scalar(
            select(func.count()).select_from(DocumentStatementEdge)
        )
        assert statement_count == 0
        assert label_count == 0
        assert edge_count == 0
