from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from app.chat.agent.tool.artifacts import (
    RetrievalCitationRef,
    retrieval_artifact_source,
    retrieval_model_result,
)
from app.rag.chunk_contracts import RagStatementPartKind, RagStatementPartMembership
from app.rag.retrieval_results import RetrievalResult
import app.statement_index.context as statement_context
from app.documents.alignment.resolver import ResolvedMarkdownGeometry
from app.documents.regions import AppLineRegion
from app.statement_index.context import statement_companions_for_retrieval_results
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.schemas import SelectedStatementSpan, StatementIndexRecord


def _statement(
    document_id: UUID,
    statement_index: int,
    *,
    proof_text: str | None = "Canonical delayed proof.",
) -> StatementIndexRecord:
    statement_start = 10 + statement_index * 200
    statement_end = statement_start + 40
    proof_start = statement_end + 100
    proof_end = proof_start + 50
    return StatementIndexRecord(
        id=uuid4(),
        document_id=document_id,
        statement_index=statement_index,
        statement_type="Theorem",
        author_label=str(statement_index),
        system_number=str(statement_index + 1),
        statement_text=f"Canonical statement {statement_index}.",
        proof_text=proof_text,
        labels=[],
        source_span=SelectedStatementSpan(
            start_offset=statement_start,
            end_offset=statement_end,
        ),
        proof_source_span=(
            SelectedStatementSpan(
                start_offset=proof_start,
                end_offset=proof_end,
            )
            if proof_text is not None
            else None
        ),
        references=[],
        used_by=[],
    )


def _result(
    document_id: UUID,
    chunk_id: str,
    memberships: list[RagStatementPartMembership],
    *,
    score: float,
    text: str,
) -> RetrievalResult:
    return RetrievalResult(
        document_id=document_id,
        chunk_id=chunk_id,
        score=score,
        text=text,
        markdown_start_offset=0,
        markdown_end_offset=len(text),
        markdown_start_line=1,
        markdown_end_line=1,
        page_indices=[0],
        pdf_regions=[],
        line_regions=[],
        statement_indices=[item.statement_index for item in memberships],
        statement_parts=memberships,
        math_spans=[],
    )


class _RecordingQueries:
    def __init__(self, statements: list[StatementIndexRecord]) -> None:
        self.statements = {item.statement_index: item for item in statements}
        self.requests: list[tuple[UUID, list[int]]] = []
        self.session = None

    async def get_statements_by_indices(self, **kwargs):
        indices = list(kwargs["statement_indices"])
        self.requests.append((kwargs["document_id"], indices))
        return [self.statements[index] for index in indices if index in self.statements]


def _install_alignment_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    async def resolve(_document_id, spans, *, session):
        del session
        output = []
        for span in spans:
            if span.end - span.start == 50:
                statement_index = (span.start - 150) // 200
                pages = (statement_index + 10, statement_index + 11)
            else:
                statement_index = (span.start - 10) // 200
                pages = (statement_index,)
            output.append(
                ResolvedMarkdownGeometry(
                    span=span,
                    pdf_regions=(),
                    line_regions=tuple(
                        AppLineRegion(
                            page_index=page_index,
                            bbox_2d=(1.0, 2.0, 3.0, 4.0),
                        )
                        for page_index in pages
                    ),
                )
            )
        return tuple(output)

    monkeypatch.setattr(
        statement_context, "resolve_geometry_for_markdown_spans", resolve
    )


async def test_selected_chunks_receive_only_missing_canonical_parts_in_stable_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_alignment_geometry(monkeypatch)
    document_id = uuid4()
    statements = [
        _statement(document_id, 1),
        _statement(document_id, 2),
        _statement(document_id, 3, proof_text=None),
    ]
    results = [
        _result(
            document_id,
            "statement-only",
            [RagStatementPartMembership(statement_index=1, parts=("statement",))],
            score=0.9,
            text="Raw selected statement chunk.",
        ),
        _result(
            document_id,
            "proof-only",
            [RagStatementPartMembership(statement_index=1, parts=("proof",))],
            score=0.8,
            text="Raw selected proof chunk.",
        ),
        _result(
            document_id,
            "both",
            [
                RagStatementPartMembership(
                    statement_index=1,
                    parts=("statement", "proof"),
                )
            ],
            score=0.7,
            text="Raw chunk already containing both parts.",
        ),
        _result(
            document_id,
            "several",
            [
                RagStatementPartMembership(
                    statement_index=2,
                    parts=("statement",),
                ),
                RagStatementPartMembership(
                    statement_index=3,
                    parts=("statement",),
                ),
                RagStatementPartMembership(
                    statement_index=1,
                    parts=("proof",),
                ),
            ],
            score=0.6,
            text="Raw multi-owner chunk.",
        ),
        _result(
            document_id,
            "legacy",
            [],
            score=0.5,
            text="Legacy raw chunk with only bare indices.",
        ),
    ]
    raw_snapshot = [
        (item.chunk_id, item.score, item.text, list(item.statement_indices))
        for item in results
    ]
    queries = _RecordingQueries(statements)

    companions = await statement_companions_for_retrieval_results(
        queries=queries,  # type: ignore[arg-type]
        results=results,
    )

    assert queries.requests == [(document_id, [1, 2, 3])]
    assert [item.part_kind for item in companions[(document_id, "statement-only")]] == [
        "proof"
    ]
    assert companions[(document_id, "statement-only")][0].text == (
        "Canonical delayed proof."
    )
    assert [item.part_kind for item in companions[(document_id, "proof-only")]] == [
        "statement"
    ]
    assert companions[(document_id, "proof-only")][0].text == "Canonical statement 1."
    assert companions[(document_id, "both")] == []
    assert [
        (item.statement_index, item.part_kind)
        for item in companions[(document_id, "several")]
    ] == [(1, "statement"), (2, "proof")]
    assert companions[(document_id, "legacy")] == []
    assert raw_snapshot == [
        (item.chunk_id, item.score, item.text, list(item.statement_indices))
        for item in results
    ]


async def test_companion_artifacts_keep_primary_and_disconnected_targets_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_alignment_geometry(monkeypatch)
    document_id = uuid4()
    statement = _statement(document_id, 4)
    result = _result(
        document_id,
        "chunk-primary",
        [RagStatementPartMembership(statement_index=4, parts=("statement",))],
        score=0.75,
        text="Unchanged raw theorem chunk.",
    )
    queries = _RecordingQueries([statement])
    companions_by_result = await statement_companions_for_retrieval_results(
        queries=queries,  # type: ignore[arg-type]
        results=[result],
    )
    companions = companions_by_result[(document_id, "chunk-primary")]

    model_result = retrieval_model_result(
        result,
        document_title="Paper",
        document_reference="paper.pdf",
        citation_ref=RetrievalCitationRef(
            document_ref="D1", source_ref="chunk-primary"
        ),
        statements=[],
        companions=companions,
    )
    artifact = retrieval_artifact_source(
        result,
        rank=1,
        document_title="Paper",
        citation_ref=RetrievalCitationRef(
            document_ref="D1", source_ref="chunk-primary"
        ),
        companions=companions,
    )

    assert model_result["text"] == result.text
    assert model_result["source"] == "project"
    assert model_result["reference"] == "paper.pdf"
    assert model_result["offset"] == result.markdown_start_line - 1
    assert model_result["source_ref"] == result.chunk_id
    assert model_result["additional_statement_parts"] == [
        {
            "name": "Theorem 4",
            "kind": "proof",
            "text": "Canonical delayed proof.",
        }
    ]
    assert artifact["citationId"] == f"{document_id}:chunk:chunk-primary"
    assert artifact["chunkId"] == "chunk-primary"
    assert artifact["rank"] == 1
    assert artifact["score"] == result.score
    assert artifact["target"] == {"kind": "pdf", "pageIndices": [0], "regions": []}
    assert [item["target"] for item in artifact["companions"]] == [
        {
            "kind": "lines",
            "regions": [
                {"page_index": 14, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
                {"page_index": 15, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
            ],
        },
    ]
    assert all(item["partKind"] == "proof" for item in artifact["companions"])


async def test_companion_geometry_comes_from_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_alignment_geometry(monkeypatch)
    document_id = uuid4()
    statement = _statement(document_id, 5)
    result = _result(
        document_id,
        "chunk-without-companion-geometry",
        [RagStatementPartMembership(statement_index=5, parts=("statement",))],
        score=0.4,
        text="Statement chunk.",
    )
    companions_by_result = await statement_companions_for_retrieval_results(
        queries=_RecordingQueries([statement]),  # type: ignore[arg-type]
        results=[result],
    )
    companions = companions_by_result[(document_id, result.chunk_id)]

    artifact = retrieval_artifact_source(
        result,
        rank=1,
        document_title="Paper",
        citation_ref=RetrievalCitationRef(
            document_ref="D1", source_ref=result.chunk_id
        ),
        companions=companions,
    )

    assert companions[0].text == "Canonical delayed proof."
    assert artifact["companions"] == [
        {
            "statementIndex": 5,
            "name": "Theorem 5",
            "partKind": "proof",
            "markdownLocation": {
                "start_line": None,
                "end_line": None,
                "start_offset": 1150,
                "end_offset": 1200,
            },
            "target": {
                "kind": "lines",
                "regions": [
                    {"page_index": 15, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
                    {"page_index": 16, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
                ],
            },
        },
    ]


async def test_companions_reject_missing_statement_membership() -> None:
    document_id = uuid4()
    result = _result(
        document_id,
        "missing-statement",
        [RagStatementPartMembership(statement_index=7, parts=("statement",))],
        score=0.4,
        text="Statement chunk.",
    )

    with pytest.raises(
        StatementIndexContractError,
        match=r"statement part membership does not resolve.*statement_indices=\[7\]",
    ):
        await statement_companions_for_retrieval_results(
            queries=_RecordingQueries([]),  # type: ignore[arg-type]
            results=[result],
        )


@pytest.mark.parametrize("present_part", ["statement", "proof"])
async def test_companions_keep_text_when_alignment_has_no_geometry(
    monkeypatch: pytest.MonkeyPatch,
    present_part: RagStatementPartKind,
) -> None:
    async def resolve(_document_id, spans, *, session):
        return tuple(
            ResolvedMarkdownGeometry(span=span, pdf_regions=(), line_regions=())
            for span in spans
        )

    monkeypatch.setattr(
        statement_context, "resolve_geometry_for_markdown_spans", resolve
    )
    document_id = uuid4()
    result = _result(
        document_id,
        "without-geometry",
        [RagStatementPartMembership(statement_index=1, parts=(present_part,))],
        score=0.4,
        text="Selected chunk.",
    )

    companions = await statement_companions_for_retrieval_results(
        queries=_RecordingQueries([_statement(document_id, 1)]),  # type: ignore[arg-type]
        results=[result],
    )

    (companion,) = companions[(document_id, result.chunk_id)]
    assert companion.part_kind == (
        "proof" if present_part == "statement" else "statement"
    )
    assert companion.text == (
        "Canonical delayed proof."
        if present_part == "statement"
        else "Canonical statement 1."
    )
    assert companion.targets == ()
