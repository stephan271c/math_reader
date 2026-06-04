from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.documents.alignment import AlignmentIndexService
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.schemas import Rect, SelectionPageRequest, SelectionStatementContext
from app.documents.selection_resolution import (
    ResolvedSelectionDraft,
    SelectionResolutionService,
    SelectionStatementDraft,
)
from app.region_geometry import AppLineRegion, AppPdfRegion
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from app.statement_index.schemas import StatementIndexRecord
from doc_processing.selection.resolution import (
    MatchedBlocksByPage,
    SelectionLineRegion,
    SelectionOffsets,
    SelectionResolutionDebugMetrics,
    SelectionResolutionResult,
    resolve_from_alignment_index,
)
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_VERSION,
)


def _selection_payload(result):
    if hasattr(result, "to_response"):
        return result.to_response().model_dump(mode="python")
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="python")
    return result


def _resolver_payload(result: SelectionResolutionResult) -> dict:
    return {
        "text": result.text,
        "raw_pdf_text": result.raw_pdf_text,
        "sentence_indices": list(result.sentence_indices),
        "source_offsets": {
            "start": result.source_offsets.start,
            "end": result.source_offsets.end,
        },
        "matched_page_indices": list(result.matched_page_indices),
        "line_regions": [
            {
                "page_index": region.page_index,
                "block_index": region.block_index,
                "line_index": region.line_index,
                "global_line_index": region.global_line_index,
                "bbox_2d": list(region.bbox_2d) if region.bbox_2d is not None else None,
                "text_excerpt": region.text_excerpt,
                **(
                    {"match_modes": list(region.match_modes)}
                    if region.match_modes
                    else {}
                ),
            }
            for region in result.line_regions
        ],
        "matched_blocks_by_page": [
            {"page_index": item.page_index, "block_indices": list(item.block_indices)}
            for item in result.matched_blocks_by_page
        ],
        "text_match_score": result.text_match_score,
        "resolution_method": result.resolution_method,
        "debug_metrics": {
            "resolution_method": result.debug_metrics.resolution_method,
            "final_resolution_method": result.debug_metrics.final_resolution_method,
            "text_match_score": result.debug_metrics.text_match_score,
            "raw_text_length": result.debug_metrics.raw_text_length,
            "resolved_text_length": result.debug_metrics.resolved_text_length,
            "selected_line_count": result.debug_metrics.selected_line_count,
            "mapped_line_count": result.debug_metrics.mapped_line_count,
            "raw_line_count": result.debug_metrics.raw_line_count,
            "selected_page_indices": list(result.debug_metrics.selected_page_indices),
            "preserved_raw_edges": result.debug_metrics.preserved_raw_edges,
            "fell_back_to_raw": result.debug_metrics.fell_back_to_raw,
            "partial_line_expanded": result.debug_metrics.partial_line_expanded,
            "partial_line_expansion_count": (
                result.debug_metrics.partial_line_expansion_count
            ),
            "has_source_offsets": result.debug_metrics.has_source_offsets,
            "statement_expanded": result.debug_metrics.statement_expanded,
        },
    }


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
                ocr_blocks_json={"pages": []},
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

    async def fake_shards(self, *, document, page_indices, session):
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
        "get_current_page_shards",
        fake_shards,
    )

    async with session_factory() as session:
        result = await SelectionResolutionService().resolve_with_alignment(
            document=SimpleNamespace(
                id=document_id,
                artifact=SimpleNamespace(ocr_markdown=markdown),
            ),
            pages=[
                SelectionPageRequest(
                    page_index=0,
                    rects=[Rect(x0=0, y0=0, x1=100, y1=20)],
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

    async def fake_shards(self, *, document, page_indices, session):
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
        "get_current_page_shards",
        fake_shards,
    )

    async with session_factory() as session:
        result = await SelectionResolutionService().resolve_with_alignment(
            document=SimpleNamespace(
                id=document_id,
                artifact=SimpleNamespace(ocr_markdown=markdown),
            ),
            pages=[
                SelectionPageRequest(
                    page_index=0,
                    rects=[Rect(x0=0, y0=0, x1=100, y1=20)],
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
            document=SimpleNamespace(
                id=document_id,
                artifact=SimpleNamespace(ocr_markdown=statement),
            ),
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
        "page_indices",
        "proof_markdown_start_offset",
        "proof_markdown_end_offset",
        "proof_page_indices",
    }.isdisjoint(payload)


def test_resolve_from_alignment_index_returns_typed_result() -> None:
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Raw Line",
                "markdown_fragments": [],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=20)],
            )
        ],
        raw_text="Raw Line",
    )

    assert isinstance(result, SelectionResolutionResult)
    assert not isinstance(result, dict)
    assert result.text == "Raw Line"


def test_resolve_from_alignment_index_returns_fully_mapped_line_fragments():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 7,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "For every n the sequence converges.",
                "markdown_fragments": [
                    {
                        "text": "For every $n > 0$ the sequence converges.",
                        "markdown_offsets": {"start": 10, "end": 53},
                        "sentence_indices": [0],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=20)],
            )
        ],
        raw_text="For every n the sequence converges.",
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == "For every $n > 0$ the sequence converges."
    assert result["sentence_indices"] == [0]
    assert result["source_offsets"] == {"start": 10, "end": 53}
    assert result["matched_page_indices"] == [0]
    assert result["matched_blocks_by_page"] == [{"page_index": 0, "block_indices": [7]}]
    assert result["resolution_method"] == "selection_alignment"
    assert result["debug_metrics"]["resolution_method"] == "selection_alignment"
    assert result["debug_metrics"]["selected_line_count"] == 1
    assert result["debug_metrics"]["mapped_line_count"] == 1
    assert result["debug_metrics"]["raw_line_count"] == 0
    assert result["debug_metrics"]["partial_line_expanded"] is False


def test_resolve_from_alignment_index_stitches_mapped_and_unmapped_lines():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Unmapped Line 0",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 1,
                "line_index": 0,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Mapped Line 1",
                "markdown_fragments": [
                    {
                        "text": "This is the clean mapped line.",
                        "markdown_offsets": {"start": 10, "end": 40},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 2,
                "page_index": 0,
                "block_index": 2,
                "line_index": 0,
                "bbox_2d": [0, 40, 100, 60],
                "text": "Unmapped Line 2",
                "markdown_fragments": [],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=60)],
            )
        ],
        raw_text="Unmapped Line 0 Mapped Line 1 Unmapped Line 2",
    )

    assert result is not None
    result = _resolver_payload(result)
    assert (
        result["text"]
        == "Unmapped Line 0 This is the clean mapped line. Unmapped Line 2"
    )
    assert result["sentence_indices"] == [0]
    assert result["matched_page_indices"] == [0]
    assert result["source_offsets"] == {"start": 10, "end": 40}
    assert result["resolution_method"] == "selection_alignment_mixed"
    assert result["debug_metrics"]["resolution_method"] == "selection_alignment_mixed"
    assert result["debug_metrics"]["mapped_line_count"] == 1
    assert result["debug_metrics"]["raw_line_count"] == 2


def test_resolve_from_alignment_index_returns_raw_lines_when_no_lines_are_mapped():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Raw Line 0",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 1,
                "line_index": 0,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Raw Line 1",
                "markdown_fragments": [],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=40)],
            )
        ],
        raw_text="Raw Line 0 Raw Line 1",
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == "Raw Line 0 Raw Line 1"
    assert result["sentence_indices"] == []
    assert result["source_offsets"] == {"start": None, "end": None}
    assert result["resolution_method"] == "raw_pdf_text"
    assert result["debug_metrics"]["resolution_method"] == "raw_pdf_text"
    assert result["debug_metrics"]["has_source_offsets"] is False


def test_resolve_from_alignment_index_expands_partial_line_to_markdown_fragment():
    fragment = (
        "We denote by $\\mathbb{G}$ the synthetic glim indices, "
        "by $\\mathbb{G}^{+}$ the positive glim indices."
    )
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 300, 20],
                "text": (
                    "We denote by G the synthetic glim indices, "
                    "by G+ the positive glim indices."
                ),
                "markdown_fragments": [
                    {
                        "text": fragment,
                        "markdown_offsets": {"start": 0, "end": len(fragment)},
                        "sentence_indices": [0],
                    }
                ],
            }
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=80, y0=0, x1=180, y1=20)],
            )
        ],
        raw_text="G the synthetic glim indices",
        markdown_text=fragment,
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == fragment
    assert result["source_offsets"] == {"start": 0, "end": len(fragment)}
    assert result["resolution_method"] == "selection_alignment"
    assert result["debug_metrics"]["partial_line_expanded"] is True
    assert result["debug_metrics"]["partial_line_expansion_count"] == 1


def test_resolve_from_alignment_index_keeps_multi_line_partial_selection_grouped():
    markdown = "First line with middle text.\nSecond selected line."
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 300, 20],
                "text": "First line with middle text.",
                "markdown_fragments": [
                    {
                        "text": "First line with middle text.",
                        "markdown_offsets": {"start": 0, "end": 28},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 300, 40],
                "text": "Second selected line.",
                "markdown_fragments": [
                    {
                        "text": "Second selected line.",
                        "markdown_offsets": {"start": 29, "end": len(markdown)},
                        "sentence_indices": [1],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=300, y1=40)],
            )
        ],
        raw_text="middle text",
        markdown_text=markdown,
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == markdown
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}
    assert result["debug_metrics"]["mapped_line_count"] == 2
    assert result["debug_metrics"]["partial_line_expanded"] is False


def test_resolve_from_alignment_index_skips_partial_expansion_when_unrelated():
    fragment = "We denote by $\\mathbb{G}$ the synthetic glim indices."
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 300, 20],
                "text": "We denote by G the synthetic glim indices.",
                "markdown_fragments": [
                    {
                        "text": fragment,
                        "markdown_offsets": {"start": 0, "end": len(fragment)},
                        "sentence_indices": [0],
                    }
                ],
            }
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=80, y0=0, x1=180, y1=20)],
            )
        ],
        raw_text="unrelated selected text",
        markdown_text=fragment,
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == "unrelated selected text"
    assert result["resolution_method"] == "raw_pdf_text"
    assert result["debug_metrics"]["partial_line_expanded"] is False


def test_resolve_from_alignment_index_skips_ambiguous_partial_expansion():
    markdown = "Alpha term. Another alpha term."
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 300, 20],
                "text": "Alpha term. Another alpha term.",
                "markdown_fragments": [
                    {
                        "text": "Alpha term.",
                        "markdown_offsets": {"start": 0, "end": 11},
                        "sentence_indices": [0],
                    },
                    {
                        "text": "Another alpha term.",
                        "markdown_offsets": {"start": 12, "end": len(markdown)},
                        "sentence_indices": [1],
                    },
                ],
            }
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=300, y1=20)],
            )
        ],
        raw_text="alpha",
        markdown_text=markdown,
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == "Alpha term. Another alpha term."
    assert result["debug_metrics"]["partial_line_expanded"] is False


def test_resolve_from_alignment_index_repeated_sentence_uses_line_fragments_once():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "First half",
                "markdown_fragments": [
                    {
                        "text": "First markdown half",
                        "markdown_offsets": {"start": 0, "end": 19},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Second half",
                "markdown_fragments": [
                    {
                        "text": "second markdown half.",
                        "markdown_offsets": {"start": 20, "end": 41},
                        "sentence_indices": [0],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=40)],
            )
        ],
        raw_text="First half Second half",
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == "First markdown half second markdown half."
    assert result["sentence_indices"] == [0]


def test_resolve_from_alignment_index_returns_only_selected_line_fragment():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Alpha x plus y",
                "markdown_fragments": [
                    {
                        "text": "Alpha $x + y$",
                        "markdown_offsets": {"start": 0, "end": 13},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Beta z conclusion.",
                "markdown_fragments": [
                    {
                        "text": "Beta $z$ conclusion.",
                        "markdown_offsets": {"start": 14, "end": 35},
                        "sentence_indices": [1],
                    }
                ],
            },
        ],
    }

    second_line = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=20, x1=100, y1=40)],
            )
        ],
        raw_text="Beta z conclusion.",
    )
    both_lines = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=40)],
            )
        ],
        raw_text="Alpha x plus y Beta z conclusion.",
    )

    assert second_line is not None
    second_line = _resolver_payload(second_line)
    assert second_line["text"] == "Beta $z$ conclusion."
    assert second_line["source_offsets"] == {"start": 14, "end": 35}
    assert both_lines is not None
    both_lines = _resolver_payload(both_lines)
    assert both_lines["text"] == "Alpha $x + y$ Beta $z$ conclusion."
    assert both_lines["source_offsets"] == {"start": 0, "end": 35}


def test_resolve_from_alignment_index_preserves_raw_prefix_when_alignment_starts_late():
    markdown = (
        "Some but not all of those violet widgets display stable behavior on unseen trays. "
        "Thus, the synthetic question is understanding the nature of the selection rule - "
        "the properties that make some widgets preferable."
    )
    thus_start = markdown.index("Thus,")
    question_start = markdown.index("question")
    properties_start = markdown.index("the properties")
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "ofthosevioletwidgetsdisplaystablebehavioronunseentrays.Thus,thesynthe-",
                "markdown_fragments": [
                    {
                        "text": "Thus,",
                        "markdown_offsets": {
                            "start": thus_start,
                            "end": thus_start + len("Thus,"),
                        },
                        "sentence_indices": [1],
                    }
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "ticquestionisunderstandingthenatureoftheselectionrule-theproperties",
                "markdown_fragments": [
                    {
                        "text": "question is understanding the nature of the selection rule -",
                        "markdown_offsets": {
                            "start": question_start,
                            "end": properties_start - 1,
                        },
                        "sentence_indices": [1],
                    }
                ],
            },
        ],
    }
    raw_text = (
        "display stable behavior on unseen trays. Thus, the synthetic question "
        "is understanding the nature of the selection rule -"
    )

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=40)],
            )
        ],
        raw_text=raw_text,
        markdown_text=markdown,
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"].startswith(
        "display stable behavior on unseen trays. Thus,"
    )
    assert (
        "question is understanding the nature of the selection rule" in result["text"]
    )
    assert result["source_offsets"] == {
        "start": thus_start,
        "end": properties_start - 1,
    }
    assert result["resolution_method"] == "selection_alignment_mixed"


def test_resolve_from_alignment_index_preserves_raw_edges_around_mapped_middle():
    markdown = "Mapped middle."
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Mapped middle.",
                "markdown_fragments": [
                    {
                        "text": markdown,
                        "markdown_offsets": {"start": 0, "end": len(markdown)},
                        "sentence_indices": [0],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=20)],
            )
        ],
        raw_text="Raw prefix. Mapped middle. Raw suffix.",
        markdown_text=markdown,
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == "Raw prefix. Mapped middle. Raw suffix."
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}
    assert result["resolution_method"] == "selection_alignment_mixed"


def test_resolve_from_alignment_index_falls_back_when_resolved_text_is_unrelated():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 27,
                "page_index": 2,
                "block_index": 0,
                "line_index": 3,
                "bbox_2d": [40.0, 120.0, 360.0, 136.0],
                "text": '. . .everyvioletglimshouldmakesureitreachesthezeroshimmererror".Whilemore',
                "markdown_fragments": [
                    {
                        "text": 'shimmer error". While',
                        "markdown_offsets": {"start": 59, "end": 80},
                        "sentence_indices": [10],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=2,
                rects=[Rect(x0=90, y0=120, x1=160, y1=136)],
            )
        ],
        raw_text="let glim sho",
        markdown_text='... every violet glim should make sure it reaches the zero shimmer error". While more',
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == "let glim sho"
    assert result["raw_pdf_text"] == "let glim sho"
    assert result["sentence_indices"] == []
    assert result["source_offsets"] == {"start": None, "end": None}
    assert result["matched_page_indices"] == []
    assert result["line_regions"] == []
    assert result["matched_blocks_by_page"] == []
    assert result["text_match_score"] == 0.0
    assert result["resolution_method"] == "raw_pdf_text"


def test_resolve_from_alignment_index_keeps_related_superset_result():
    markdown = "every violet glim should make sure it reaches the zero shimmer error"
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "every violet glim should make sure it reaches the zero shimmer error",
                "markdown_fragments": [
                    {
                        "text": markdown,
                        "markdown_offsets": {"start": 0, "end": len(markdown)},
                        "sentence_indices": [0],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=20)],
            )
        ],
        raw_text="every violet glim",
        markdown_text=markdown,
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == markdown
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}
    assert result["sentence_indices"] == [0]
    assert result["resolution_method"] == "selection_alignment"


def test_resolve_from_alignment_index_uses_contiguous_markdown_span_for_line_group():
    markdown = "First sentence. Second sentence."
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "First sentence.",
                "markdown_fragments": [
                    {
                        "text": "First sentence.",
                        "markdown_offsets": {"start": 0, "end": 15},
                        "sentence_indices": [0],
                    },
                    {
                        "text": "Second",
                        "markdown_offsets": {"start": 16, "end": 22},
                        "sentence_indices": [1],
                    },
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Second sentence.",
                "markdown_fragments": [
                    {
                        "text": "First",
                        "markdown_offsets": {"start": 0, "end": 5},
                        "sentence_indices": [0],
                    },
                    {
                        "text": "Second sentence.",
                        "markdown_offsets": {"start": 16, "end": 32},
                        "sentence_indices": [1],
                    },
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=40)],
            )
        ],
        raw_text="First sentence. Second sentence.",
        markdown_text=markdown,
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == markdown
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}


def test_resolve_from_alignment_index_fills_bounded_middle_gap_from_markdown_span():
    markdown = "Match 0.\nMiddle clean markdown.\nMatch 2."
    last_start = markdown.index("Match 2.")
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Match 0.",
                "markdown_fragments": [
                    {
                        "text": "Match 0.",
                        "markdown_offsets": {"start": 0, "end": len("Match 0.")},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Raw OCR middle line",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 2,
                "page_index": 0,
                "block_index": 0,
                "line_index": 2,
                "bbox_2d": [0, 40, 100, 60],
                "text": "Match 2.",
                "markdown_fragments": [
                    {
                        "text": "Match 2.",
                        "markdown_offsets": {"start": last_start, "end": len(markdown)},
                        "sentence_indices": [2],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=60)],
            )
        ],
        raw_text="Match 0. Raw OCR middle line Match 2.",
        markdown_text=markdown,
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == markdown
    assert "Raw OCR middle line" not in result["text"]
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}
    assert result["sentence_indices"] == [0, 2]
    assert result["resolution_method"] == "selection_alignment"


def test_resolve_from_alignment_index_preserves_raw_outside_bounded_span():
    markdown = "Mapped A.\nInferred markdown middle.\nMapped B."
    second_start = markdown.index("Mapped B.")
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Raw prefix 0",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Raw prefix 1",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 2,
                "page_index": 0,
                "block_index": 0,
                "line_index": 2,
                "bbox_2d": [0, 40, 100, 60],
                "text": "Mapped A.",
                "markdown_fragments": [
                    {
                        "text": "Mapped A.",
                        "markdown_offsets": {"start": 0, "end": len("Mapped A.")},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 3,
                "page_index": 0,
                "block_index": 0,
                "line_index": 3,
                "bbox_2d": [0, 60, 100, 80],
                "text": "Raw middle",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 4,
                "page_index": 0,
                "block_index": 0,
                "line_index": 4,
                "bbox_2d": [0, 80, 100, 100],
                "text": "Mapped B.",
                "markdown_fragments": [
                    {
                        "text": "Mapped B.",
                        "markdown_offsets": {
                            "start": second_start,
                            "end": len(markdown),
                        },
                        "sentence_indices": [2],
                    }
                ],
            },
            {
                "global_line_index": 5,
                "page_index": 0,
                "block_index": 0,
                "line_index": 5,
                "bbox_2d": [0, 100, 100, 120],
                "text": "Raw suffix",
                "markdown_fragments": [],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=120)],
            )
        ],
        raw_text="Raw prefix 0 Raw prefix 1 Mapped A. Raw middle Mapped B. Raw suffix",
        markdown_text=markdown,
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == f"Raw prefix 0 Raw prefix 1 {markdown} Raw suffix"
    assert "Raw middle" not in result["text"]
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}
    assert result["resolution_method"] == "selection_alignment_mixed"


def test_resolve_from_alignment_index_keeps_single_mapped_line_mixed_fallback():
    markdown = "Only mapped line."
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Raw before",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "Only mapped line.",
                "markdown_fragments": [
                    {
                        "text": markdown,
                        "markdown_offsets": {"start": 0, "end": len(markdown)},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 2,
                "page_index": 0,
                "block_index": 0,
                "line_index": 2,
                "bbox_2d": [0, 40, 100, 60],
                "text": "Raw after",
                "markdown_fragments": [],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=60)],
            )
        ],
        raw_text="Raw before Only mapped line. Raw after",
        markdown_text=markdown,
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == "Raw before Only mapped line. Raw after"
    assert result["resolution_method"] == "selection_alignment_mixed"


def test_resolve_from_alignment_index_rejects_implausibly_large_bounded_span():
    markdown = "A" + ("x" * 1998) + "B"
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "A",
                "markdown_fragments": [
                    {
                        "text": "A",
                        "markdown_offsets": {"start": 0, "end": 1},
                        "sentence_indices": [0],
                    }
                ],
            },
            {
                "global_line_index": 1,
                "page_index": 0,
                "block_index": 0,
                "line_index": 1,
                "bbox_2d": [0, 20, 100, 40],
                "text": "short raw middle",
                "markdown_fragments": [],
            },
            {
                "global_line_index": 2,
                "page_index": 0,
                "block_index": 0,
                "line_index": 2,
                "bbox_2d": [0, 40, 100, 60],
                "text": "B",
                "markdown_fragments": [
                    {
                        "text": "B",
                        "markdown_offsets": {"start": 1999, "end": 2000},
                        "sentence_indices": [1],
                    }
                ],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=0, y0=0, x1=100, y1=60)],
            )
        ],
        raw_text="A short raw middle B",
        markdown_text=markdown,
    )

    assert result is not None
    result = _resolver_payload(result)
    assert result["text"] == "A short raw middle B"
    assert result["source_offsets"] == {"start": 0, "end": 2000}
    assert result["resolution_method"] == "selection_alignment_mixed"


def test_resolve_from_alignment_index_returns_none_when_no_line_matches():
    alignment = {
        "version": SELECTION_ALIGNMENT_VERSION,
        "lines": [
            {
                "global_line_index": 0,
                "page_index": 0,
                "bbox_2d": [0, 0, 100, 20],
                "text": "Unmapped Line 0",
                "markdown_fragments": [],
            },
        ],
    }

    result = resolve_from_alignment_index(
        alignment=alignment,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=200, y0=200, x1=300, y1=300)],
            )
        ],
        raw_text="Some noisy text",
    )

    assert result is None


@pytest.mark.asyncio
async def test_resolve_with_alignment_returns_raw_text_when_no_line_geometry_matches():
    markdown = "Markdown."
    blocks: dict = {"pages": []}
    document_id = uuid4()
    document = SimpleNamespace(
        id=document_id,
        artifact=SimpleNamespace(
            ocr_markdown=markdown,
            ocr_blocks_json=blocks,
            source_pdf=None,
        ),
    )

    result = await SelectionResolutionService().resolve_with_alignment(
        document=document,
        pages=[
            SelectionPageRequest(
                page_index=0,
                rects=[Rect(x0=200, y0=200, x1=300, y1=300)],
            )
        ],
        raw_text="Raw EmbedPDF text",
        session=None,
    )
    result = _selection_payload(result)

    assert result["text"] == "Raw EmbedPDF text"
    assert result["source_offsets"] == {"start": None, "end": None}
    assert result["resolution_method"] == "raw_pdf_text"
