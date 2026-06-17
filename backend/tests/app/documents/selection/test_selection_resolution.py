"""Selection resolution service and runtime pipeline tests.

Scenario map:
- raw fallback for unmatched current alignment;
- raw-edge preservation around mapped markdown;
- partial-line selection expansion;
- bounded markdown span inference with raw edges preserved outside it;
- statement expansion after alignment;
- service fallback when alignment has no matching line geometry;
- statement metadata attachment;
- statement/proof expansion after alignment;
- response DTO serialization;
- session requirement and DB-backed statement context behavior.
"""

from __future__ import annotations

from dataclasses import replace
from uuid import UUID
from uuid import uuid4

import pytest

from app.documents.alignment.service import (
    AlignmentIndexService,
    SelectionAlignmentInvariantError,
    SelectionAlignmentUnavailableError,
)
from app.documents.alignment.sources import SelectionAlignmentReadSource
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.schemas import SelectionResolvePageRequest, SelectionStatementContext
from app.selection.geometry import StrictSelectionRect
from app.documents.selection.resolution import (
    ResolvedSelectionDraft,
    SelectionResolutionService,
    SelectionStatementDraft,
)
from app.region_geometry import AppLineRegion, AppPdfRegion
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from app.statement_index.schemas import StatementIndexRecord
from app.statement_index.types import statement_markdown_location
from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    compute_ocr_markdown_sha256,
)
from doc_processing.selection.resolution import (
    MatchedBlocksByPage,
    SelectionLineRegion,
    SelectionOffsets,
    SelectionResolutionDebugMetrics,
    SelectionResolutionResult,
)


def _selection_payload(result):
    if hasattr(result, "to_response"):
        return result.to_response().model_dump(mode="python")
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="python")
    return result


def _selection_source(document_id: UUID, markdown: str) -> SelectionAlignmentReadSource:
    return SelectionAlignmentReadSource(
        document_id=document_id,
        ocr_markdown=markdown,
        source_hashes=AlignmentSourceHashes(
            ocr_markdown_sha256=compute_ocr_markdown_sha256(markdown),
            ocr_blocks_sha256="c" * 64,
            source_pdf_sha256=None,
        ),
    )


def _typed_selection_result(
    *,
    text: str,
    raw_pdf_text: str | None = None,
    source_offsets: SelectionOffsets | None = None,
    sentence_indices: tuple[int, ...] = (),
    matched_page_indices: tuple[int, ...] = (),
    line_regions: tuple[SelectionLineRegion, ...] = (),
    matched_blocks_by_page: tuple[MatchedBlocksByPage, ...] = (),
    text_match_score: float = 1.0,
    resolution_method: str = "selection_alignment",
    selected_line_count: int = 1,
    mapped_line_count: int = 1,
    raw_line_count: int = 0,
    selected_page_indices: tuple[int, ...] = (),
) -> SelectionResolutionResult:
    offsets = source_offsets or SelectionOffsets(start=None, end=None)
    raw = raw_pdf_text if raw_pdf_text is not None else text
    debug_metrics = SelectionResolutionDebugMetrics(
        resolution_method=resolution_method,
        final_resolution_method=resolution_method,
        text_match_score=text_match_score,
        raw_text_length=len(raw),
        resolved_text_length=len(text),
        selected_line_count=selected_line_count,
        mapped_line_count=mapped_line_count,
        raw_line_count=raw_line_count,
        selected_page_indices=selected_page_indices,
        preserved_raw_edges=False,
        fell_back_to_raw=resolution_method == "raw_pdf_text",
        partial_line_expanded=False,
        partial_line_expansion_count=0,
        has_source_offsets=offsets.has_valid_span,
        statement_expanded=False,
    )
    return SelectionResolutionResult(
        text=text,
        raw_pdf_text=raw,
        sentence_indices=sentence_indices,
        source_offsets=offsets,
        matched_page_indices=matched_page_indices,
        line_regions=line_regions,
        matched_blocks_by_page=matched_blocks_by_page,
        text_match_score=text_match_score,
        resolution_method=resolution_method,
        debug_metrics=debug_metrics,
    )


def _statement_index_record(
    *,
    statement_index: int = 7,
    statement_type: str | None = "Lemma",
    author_label: str | None = "2",
    system_number: str | None = None,
    labels: list[dict[str, str]] | None = None,
    references: list[int] | None = None,
    used_by: list[int] | None = None,
) -> StatementIndexRecord:
    return StatementIndexRecord(
        id=object(),
        document_id=uuid4(),
        statement_index=statement_index,
        statement_type=statement_type,
        author_label=author_label,
        system_number=system_number,
        statement_text="Lemma 2. Every compact set is closed.",
        proof_text="Proof. Use the open cover definition.",
        labels=labels if labels is not None else [{"label": "Lemma 2"}],
        markdown_start_offset=10,
        markdown_end_offset=45,
        markdown_start_line=1,
        markdown_end_line=2,
        page_start_index=0,
        page_end_index=0,
        page_indices=[0],
        pdf_regions=[AppPdfRegion(page_index=0, bbox_2d=(0.0, 0.0, 100.0, 20.0))],
        line_regions=[
            AppLineRegion(
                page_index=0,
                bbox_2d=(0.0, 0.0, 100.0, 20.0),
                global_line_index=4,
                block_index=1,
                line_index=2,
            )
        ],
        proof_markdown_start_offset=46,
        proof_markdown_end_offset=83,
        proof_markdown_start_line=3,
        proof_markdown_end_line=4,
        proof_page_start_index=0,
        proof_page_end_index=0,
        proof_page_indices=[0],
        proof_pdf_regions=[
            AppPdfRegion(page_index=0, bbox_2d=(0.0, 20.0, 100.0, 40.0))
        ],
        proof_line_regions=[
            AppLineRegion(
                page_index=0,
                bbox_2d=(0.0, 20.0, 100.0, 40.0),
                global_line_index=5,
                block_index=1,
                line_index=3,
            )
        ],
        equations=[],
        references=references if references is not None else [1, 2],
        used_by=used_by if used_by is not None else [9],
    )


async def _seed_statement_document(
    session_factory,
    *,
    document_id,
    markdown: str,
    resolved_payload: dict,
) -> None:
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Selection Doc",
                original_filename="selection.pdf",
                content_type="application/pdf",
                file_size=10,
                checksum_sha256="d" * 64,
                status=DocumentStatus.statements_ready,
            )
        )
        session.add(
            DocumentArtifact(
                document_id=document_id,
                ocr_markdown=markdown,
                ocr_blocks_json=[],
            )
        )
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                resolved_payload
            ),
            ocr_markdown=markdown,
        )
        await session.commit()


async def test_selection_resolution_adds_statement_metadata_without_expansion(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    statement = "Lemma 1. Short statement."
    proof = "Proof. This proof is deliberately much longer than the statement text."
    markdown = f"{statement}\n{proof}"
    await _seed_statement_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        resolved_payload={
            "statements": [
                {
                    "index": 0,
                    "type": "Theorem",
                    "author_label": "0",
                    "statement": "Theorem 0.",
                    "references": [],
                    "used_by": [],
                },
                {
                    "index": 2,
                    "statement": "Unlabeled intermediate statement.",
                    "references": [],
                    "used_by": [],
                },
                {
                    "index": 3,
                    "type": "Lemma",
                    "author_label": "1",
                    "statement": statement,
                    "proof": proof,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                    "proof_markdown_start_offset": len(statement) + 1,
                    "proof_markdown_end_offset": len(markdown),
                    "line_regions": [
                        {
                            "page_index": 0,
                            "block_index": 0,
                            "line_index": 0,
                            "global_line_index": 0,
                            "bbox_2d": [0, 0, 100, 20],
                        }
                    ],
                    "proof_line_regions": [
                        {
                            "page_index": 0,
                            "block_index": 0,
                            "line_index": 1,
                            "global_line_index": 1,
                            "bbox_2d": [0, 20, 100, 40],
                        }
                    ],
                    "references": [0, 2],
                    "used_by": [{"statement_index": 4}],
                },
                {
                    "index": 4,
                    "type": "Corollary",
                    "author_label": "4",
                    "statement": "Corollary 4.",
                    "references": [3],
                    "used_by": [],
                },
            ]
        },
    )

    async def fake_shards(self, *, source, page_indices, session):
        del self, source, page_indices, session
        return [
            {
                "lines": [
                    {
                        "global_line_index": 0,
                        "page_index": 0,
                        "block_index": 0,
                        "line_index": 0,
                        "bbox_2d": [0, 0, 100, 20],
                        "text": statement,
                        "markdown_fragments": [
                            {
                                "text": statement,
                                "markdown_offsets": {
                                    "start": 0,
                                    "end": len(statement),
                                },
                                "sentence_indices": [0],
                            }
                        ],
                    }
                ]
            }
        ]

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_page_shards",
        fake_shards,
    )

    async with session_factory() as session:
        result = await SelectionResolutionService().resolve_with_alignment(
            source=_selection_source(document_id, markdown),
            pages=[
                SelectionResolvePageRequest(
                    page_index=0,
                    rects=[StrictSelectionRect(x0=0, y0=0, x1=100, y1=20)],
                )
            ],
            raw_text=statement,
            session=session,
        )
    result = _selection_payload(result)

    assert result["text"] == statement
    assert result["selection_expansion"] is None
    assert [statement["statement_index"] for statement in result["statements"]] == [3]
    assert result["statements"][0]["statement_index"] == 3
    assert result["statements"][0]["name"] == "Lemma 1"
    assert result["statements"][0]["references"] == [0]
    assert result["statements"][0]["used_by"] == [4]
    assert result["statements"][0]["reference_names"] == ["Theorem 0"]
    assert result["statements"][0]["used_by_names"] == ["Corollary 4"]
    assert result["statements"][0]["matched_parts"] == ["statement"]
    assert result["statements"][0]["markdown_location"] == {
        "start_line": 1,
        "end_line": 1,
        "start_offset": 0,
        "end_offset": len(statement),
    }
    assert result["statements"][0]["proof_markdown_location"] == {
        "start_line": 2,
        "end_line": 2,
        "start_offset": len(statement) + 1,
        "end_offset": len(markdown),
    }


async def test_selection_resolution_expands_statement_and_proof(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    statement = "Theorem 2. This statement is much longer than its proof."
    proof = "Proof. Done."
    markdown = f"{statement}\n{proof}"
    await _seed_statement_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        resolved_payload={
            "statements": [
                {
                    "index": 8,
                    "type": "Theorem",
                    "author_label": "2",
                    "statement": statement,
                    "proof": proof,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                    "proof_markdown_start_offset": len(statement) + 1,
                    "proof_markdown_end_offset": len(markdown),
                    "line_regions": [
                        {
                            "page_index": 0,
                            "block_index": 0,
                            "line_index": 0,
                            "global_line_index": 0,
                            "bbox_2d": [0, 0, 100, 20],
                        }
                    ],
                    "proof_line_regions": [
                        {
                            "page_index": 0,
                            "block_index": 0,
                            "line_index": 1,
                            "global_line_index": 1,
                            "bbox_2d": [0, 20, 100, 40],
                        }
                    ],
                }
            ]
        },
    )

    async def fake_shards(self, *, source, page_indices, session):
        del self, source, page_indices, session
        return [
            {
                "lines": [
                    {
                        "global_line_index": 0,
                        "page_index": 0,
                        "block_index": 0,
                        "line_index": 0,
                        "bbox_2d": [0, 0, 100, 20],
                        "text": statement,
                        "markdown_fragments": [
                            {
                                "text": statement,
                                "markdown_offsets": {
                                    "start": 0,
                                    "end": len(statement),
                                },
                                "sentence_indices": [0],
                            }
                        ],
                    }
                ]
            }
        ]

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_page_shards",
        fake_shards,
    )

    async with session_factory() as session:
        result = await SelectionResolutionService().resolve_with_alignment(
            source=_selection_source(document_id, markdown),
            pages=[
                SelectionResolvePageRequest(
                    page_index=0,
                    rects=[StrictSelectionRect(x0=0, y0=0, x1=100, y1=20)],
                )
            ],
            raw_text=statement,
            session=session,
        )
    result = _selection_payload(result)

    assert result["text"] == markdown
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}
    assert result["selection_expansion"] == {
        "original_offsets": {"start": 0, "end": len(statement)},
        "expanded_offsets": {"start": 0, "end": len(markdown)},
        "threshold": 0.5,
        "expanded_statement_indices": [8],
        "expanded_statement_names": ["Theorem 2"],
    }
    assert result["debug_metrics"]["final_resolution_method"].endswith(
        "_statement_expanded"
    )
    assert result["debug_metrics"]["statement_expanded"] is True
    assert result["debug_metrics"]["expanded_statement_indices"] == [8]
    assert result["resolved_pages"] == [
        {
            "page_index": 0,
            "rects": [
                {"x0": 0.0, "y0": 0.0, "x1": 100.0, "y1": 20.0},
                {"x0": 0.0, "y0": 20.0, "x1": 100.0, "y1": 40.0},
            ],
        }
    ]
    assert result["statements"][0]["coverage"] >= 0.5
    assert result["statements"][0]["markdown_location"] == {
        "start_line": 1,
        "end_line": 1,
        "start_offset": 0,
        "end_offset": len(statement),
    }
    assert result["statements"][0]["proof_markdown_location"] == {
        "start_line": 2,
        "end_line": 2,
        "start_offset": len(statement) + 1,
        "end_offset": len(markdown),
    }


async def test_selection_resolution_expands_statement_without_proof(
    session_factory,
) -> None:
    document_id = uuid4()
    statement = "Corollary 5. A standalone statement with no proof metadata."
    selected_end = int(len(statement) * 0.6)
    await _seed_statement_document(
        session_factory,
        document_id=document_id,
        markdown=statement,
        resolved_payload={
            "statements": [
                {
                    "index": 5,
                    "type": "Corollary",
                    "author_label": "5",
                    "statement": statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                    "line_regions": [
                        {
                            "page_index": 0,
                            "block_index": 0,
                            "line_index": 0,
                            "global_line_index": 0,
                            "bbox_2d": [0, 0, 100, 20],
                        }
                    ],
                }
            ]
        },
    )

    async with session_factory() as session:
        result = await SelectionResolutionService()._with_statement_context(
            document_id=document_id,
            markdown_text=statement,
            result=ResolvedSelectionDraft.from_resolution_result(
                document_id=document_id,
                result=_typed_selection_result(
                    text=statement[:selected_end],
                    source_offsets=SelectionOffsets(start=0, end=selected_end),
                    sentence_indices=(0,),
                    matched_page_indices=(0,),
                    selected_page_indices=(0,),
                ),
            ),
            session=session,
        )
    result = _selection_payload(result)

    assert result["text"] == statement
    assert result["source_offsets"] == {"start": 0, "end": len(statement)}
    assert result["selection_expansion"]["expanded_statement_indices"] == [5]
    assert result["statements"][0]["name"] == "Corollary 5"


async def test_selection_resolution_partial_statement_without_expansion_keeps_full_locations(
    session_factory,
) -> None:
    document_id = uuid4()
    statement = "Lemma 6. A long standalone claim with several relevant terms."
    proof = (
        "Proof. The supporting argument is deliberately longer than the selected "
        "fragment so a small partial selection stays below the expansion threshold."
    )
    markdown = f"{statement}\n{proof}"
    selected_end = 12
    await _seed_statement_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        resolved_payload={
            "statements": [
                {
                    "index": 6,
                    "type": "Lemma",
                    "author_label": "6",
                    "statement": statement,
                    "proof": proof,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                    "proof_markdown_start_offset": len(statement) + 1,
                    "proof_markdown_end_offset": len(markdown),
                    "line_regions": [
                        {
                            "page_index": 0,
                            "block_index": 0,
                            "line_index": 0,
                            "global_line_index": 0,
                            "bbox_2d": [0, 0, 100, 20],
                        }
                    ],
                    "proof_line_regions": [
                        {
                            "page_index": 0,
                            "block_index": 0,
                            "line_index": 1,
                            "global_line_index": 1,
                            "bbox_2d": [0, 20, 100, 40],
                        }
                    ],
                }
            ]
        },
    )

    async with session_factory() as session:
        result = await SelectionResolutionService()._with_statement_context(
            document_id=document_id,
            markdown_text=markdown,
            result=ResolvedSelectionDraft.from_resolution_result(
                document_id=document_id,
                result=_typed_selection_result(
                    text=statement[:selected_end],
                    source_offsets=SelectionOffsets(start=0, end=selected_end),
                    sentence_indices=(0,),
                    matched_page_indices=(0,),
                    selected_page_indices=(0,),
                ),
            ),
            session=session,
        )
    result = _selection_payload(result)

    assert result["text"] == statement[:selected_end]
    assert result["source_offsets"] == {"start": 0, "end": selected_end}
    assert result["selection_expansion"] is None
    assert result["statements"][0]["name"] == "Lemma 6"
    assert result["statements"][0]["matched_parts"] == ["statement"]
    assert result["statements"][0]["coverage"] < 0.5
    assert result["statements"][0]["markdown_location"] == {
        "start_line": 1,
        "end_line": 1,
        "start_offset": 0,
        "end_offset": len(statement),
    }
    assert result["statements"][0]["proof_markdown_location"] == {
        "start_line": 2,
        "end_line": 2,
        "start_offset": len(statement) + 1,
        "end_offset": len(markdown),
    }


async def test_selection_resolution_raw_fallback_has_no_statement_metadata() -> None:
    result = SelectionResolutionService()._raw_fallback(uuid4(), "raw text")
    result = _selection_payload(result)

    assert result["statements"] == []
    assert result["selection_expansion"] is None
    assert result["resolved_pages"] is None


def test_resolved_selection_draft_maps_typed_result_to_response_shape() -> None:
    statement_draft = SelectionStatementDraft(
        statement_index=7,
        name="Lemma 2",
        statement_type="Lemma",
        author_label="2",
        system_number=None,
        labels=[{"label": "Lemma 2"}],
        references=[1],
        used_by=[9],
        reference_names=["Theorem 1"],
        used_by_names=["Corollary 9"],
        matched_parts=["statement"],
        coverage=0.123456,
        markdown_location=statement_markdown_location(
            start_line=10,
            end_line=12,
            start_offset=3,
            end_offset=14,
        ),
        proof_markdown_location=statement_markdown_location(
            start_line=13,
            end_line=20,
            start_offset=15,
            end_offset=40,
        ),
    )
    draft = ResolvedSelectionDraft.from_resolution_result(
        document_id=uuid4(),
        result=_typed_selection_result(
            text="mapped text",
            raw_pdf_text="raw text",
            source_offsets=SelectionOffsets(start=3, end=14),
            sentence_indices=(2,),
            matched_page_indices=(1,),
            line_regions=(
                SelectionLineRegion(
                    page_index=1,
                    block_index=4,
                    line_index=5,
                    global_line_index=9,
                    bbox_2d=(0.0, 1.0, 2.0, 3.0),
                    text_excerpt="mapped text",
                    match_modes=("direct",),
                ),
            ),
            matched_blocks_by_page=(
                MatchedBlocksByPage(page_index=1, block_indices=(4,)),
            ),
            selected_page_indices=(1,),
        ),
    )
    draft = replace(draft, statements=[statement_draft])
    payload = draft.to_payload()

    assert draft.line_regions == [
        AppLineRegion(
            page_index=1,
            block_index=4,
            line_index=5,
            global_line_index=9,
            bbox_2d=(0.0, 1.0, 2.0, 3.0),
        )
    ]
    assert payload["text"] == "mapped text"
    assert payload["raw_pdf_text"] == "raw text"
    assert payload["sentence_indices"] == [2]
    assert payload["source_offsets"] == {"start": 3, "end": 14}
    assert payload["matched_page_indices"] == [1]
    assert payload["line_regions"] == [
        {
            "page_index": 1,
            "block_index": 4,
            "line_index": 5,
            "global_line_index": 9,
            "bbox_2d": [0.0, 1.0, 2.0, 3.0],
        }
    ]
    assert payload["matched_blocks_by_page"] == [
        {"page_index": 1, "block_indices": [4]}
    ]
    assert payload["statements"] == [statement_draft.to_payload()]
    assert set(payload["statements"][0]) == set(SelectionStatementContext.model_fields)


def test_selection_statement_draft_serializes_selection_response_fields_only() -> None:
    matched_parts = ["statement"]
    statement = _statement_index_record(
        labels=[{"label": "Lemma 2"}],
        references=[1, 2],
        used_by=[9],
    )

    draft = SelectionStatementDraft.from_statement(
        statement,
        statement_names_by_index={
            1: "Theorem 1",
            2: "Definition 2",
            9: "Corollary 9",
        },
        matched_parts=matched_parts,
        coverage=0.987654,
    )
    matched_parts.append("proof")
    statement.labels.append({"label": "mutated"})
    statement.references.append(99)
    statement.used_by.append(100)
    payload = draft.to_payload()

    assert not isinstance(draft, dict)
    assert set(payload) == set(SelectionStatementContext.model_fields)
    assert payload == {
        "statement_index": 7,
        "name": "Lemma 2",
        "statement_type": "Lemma",
        "author_label": "2",
        "system_number": None,
        "labels": [{"label": "Lemma 2"}],
        "references": [1, 2],
        "used_by": [9],
        "reference_names": ["Theorem 1", "Definition 2"],
        "used_by_names": ["Corollary 9"],
        "matched_parts": ["statement"],
        "coverage": 0.9877,
        "markdown_location": {
            "start_line": 1,
            "end_line": 2,
            "start_offset": 10,
            "end_offset": 45,
        },
        "proof_markdown_location": {
            "start_line": 3,
            "end_line": 4,
            "start_offset": 46,
            "end_offset": 83,
        },
    }
    assert {
        "pdf_regions",
        "line_regions",
        "statement",
        "proof",
        "markdown_start_offset",
        "markdown_end_offset",
        "markdown_start_line",
        "markdown_end_line",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
        "page_indices",
        "proof_markdown_start_offset",
        "proof_markdown_end_offset",
        "proof_page_indices",
    }.isdisjoint(payload)


@pytest.mark.asyncio
async def test_resolve_with_alignment_requires_session() -> None:
    with pytest.raises(ValueError, match="requires an AsyncSession"):
        await SelectionResolutionService().resolve_with_alignment(
            source=_selection_source(uuid4(), "Markdown."),
            pages=[
                SelectionResolvePageRequest(
                    page_index=0,
                    rects=[StrictSelectionRect(x0=0, y0=0, x1=100, y1=20)],
                )
            ],
            raw_text="Raw EmbedPDF text",
            session=None,
        )


@pytest.mark.asyncio
async def test_resolve_with_alignment_propagates_unavailable_alignment_without_raw_fallback(
    session_factory,
    monkeypatch,
) -> None:
    async def unavailable_shards(self, *, source, page_indices, session):
        del self, source, page_indices, session
        raise SelectionAlignmentUnavailableError(
            requested_page_indices=[0],
            missing_page_indices=[0],
            stale_page_indices=[],
        )

    def fail_raw_fallback(self, document_id, raw_text):
        del self, document_id, raw_text
        raise AssertionError("raw fallback should not handle unavailable alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_page_shards",
        unavailable_shards,
    )
    monkeypatch.setattr(
        SelectionResolutionService,
        "_raw_fallback",
        fail_raw_fallback,
    )

    async with session_factory() as session:
        with pytest.raises(SelectionAlignmentUnavailableError) as exc_info:
            await SelectionResolutionService().resolve_with_alignment(
                source=_selection_source(uuid4(), "Markdown."),
                pages=[
                    SelectionResolvePageRequest(
                        page_index=0,
                        rects=[StrictSelectionRect(x0=0, y0=0, x1=100, y1=20)],
                    )
                ],
                raw_text="Raw EmbedPDF text",
                session=session,
            )

    assert exc_info.value.details == {
        "requested_page_indices": [0],
        "missing_page_indices": [0],
        "stale_page_indices": [],
    }


@pytest.mark.asyncio
async def test_resolve_with_alignment_propagates_corrupt_alignment_without_raw_fallback(
    session_factory,
    monkeypatch,
) -> None:
    async def corrupt_shards(self, *, source, page_indices, session):
        del self, source, page_indices, session
        raise SelectionAlignmentInvariantError("current alignment page is malformed")

    def fail_raw_fallback(self, document_id, raw_text):
        del self, document_id, raw_text
        raise AssertionError("raw fallback should not handle corrupt alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_page_shards",
        corrupt_shards,
    )
    monkeypatch.setattr(
        SelectionResolutionService,
        "_raw_fallback",
        fail_raw_fallback,
    )

    async with session_factory() as session:
        with pytest.raises(SelectionAlignmentInvariantError):
            await SelectionResolutionService().resolve_with_alignment(
                source=_selection_source(uuid4(), "Markdown."),
                pages=[
                    SelectionResolvePageRequest(
                        page_index=0,
                        rects=[StrictSelectionRect(x0=0, y0=0, x1=100, y1=20)],
                    )
                ],
                raw_text="Raw EmbedPDF text",
                session=session,
            )


@pytest.mark.asyncio
async def test_resolve_with_alignment_returns_raw_text_when_no_line_geometry_matches(
    session_factory,
    monkeypatch,
) -> None:
    markdown = "Markdown."
    document_id = uuid4()
    source = _selection_source(document_id, markdown)

    async def fake_shards(self, *, source, page_indices, session):
        del self, source, page_indices, session
        return [
            {
                "lines": [
                    {
                        "global_line_index": 0,
                        "page_index": 0,
                        "block_index": 0,
                        "line_index": 0,
                        "bbox_2d": [0, 0, 100, 20],
                        "text": "Markdown.",
                        "markdown_fragments": [
                            {
                                "text": "Markdown.",
                                "markdown_offsets": {
                                    "start": 0,
                                    "end": len(markdown),
                                },
                                "sentence_indices": [0],
                            }
                        ],
                    }
                ]
            }
        ]

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_page_shards",
        fake_shards,
    )

    async with session_factory() as session:
        result = await SelectionResolutionService().resolve_with_alignment(
            source=source,
            pages=[
                SelectionResolvePageRequest(
                    page_index=0,
                    rects=[StrictSelectionRect(x0=200, y0=200, x1=300, y1=300)],
                )
            ],
            raw_text="Raw EmbedPDF text",
            session=session,
        )
    result = _selection_payload(result)

    assert result["text"] == "Raw EmbedPDF text"
    assert result["source_offsets"] == {"start": None, "end": None}
    assert result["resolution_method"] == "raw_pdf_text"
