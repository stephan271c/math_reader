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
- session requirement and DB-backed statement context behavior.
"""

from __future__ import annotations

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
from app.documents.schemas import SelectionResolvePageRequest
from app.documents.selection.response_drafts import ResolvedSelectionDraft
from app.documents.selection.resolution import SelectionResolutionService
from app.documents.selection.statement_expansion import (
    add_statement_context_to_selection,
)
from app.selection.geometry import StrictSelectionRect
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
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
        result = await add_statement_context_to_selection(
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
        result = await add_statement_context_to_selection(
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


async def test_statement_context_scores_line_regions_and_expands_deduped_regions(
    session_factory,
) -> None:
    document_id = uuid4()
    statement = "Lemma 7. A statement selected by line geometry."
    proof = "Proof. The proof line is selected too."
    markdown = f"{statement}\n{proof}"
    await _seed_statement_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        resolved_payload={
            "statements": [
                {
                    "index": 7,
                    "type": "Lemma",
                    "author_label": "7",
                    "statement": statement,
                    "proof": proof,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(statement),
                    "proof_markdown_start_offset": len(statement) + 1,
                    "proof_markdown_end_offset": len(markdown),
                    "line_regions": [
                        {
                            "page_index": 0,
                            "block_index": 1,
                            "line_index": 2,
                            "global_line_index": 2,
                            "bbox_2d": [0, 40, 100, 60],
                        },
                        {
                            "page_index": 0,
                            "block_index": 1,
                            "line_index": 0,
                            "global_line_index": 0,
                            "bbox_2d": [0, 0, 100, 20],
                        },
                    ],
                    "proof_line_regions": [
                        {
                            "page_index": 0,
                            "block_index": 1,
                            "line_index": 2,
                            "global_line_index": 2,
                            "bbox_2d": [0, 40, 100, 60],
                        },
                        {
                            "page_index": 0,
                            "block_index": 1,
                            "line_index": 1,
                            "global_line_index": 1,
                            "bbox_2d": [0, 20, 100, 40],
                        },
                    ],
                }
            ]
        },
    )

    async with session_factory() as session:
        result = await add_statement_context_to_selection(
            document_id=document_id,
            markdown_text=markdown,
            result=ResolvedSelectionDraft.from_resolution_result(
                document_id=document_id,
                result=_typed_selection_result(
                    text="line selection",
                    line_regions=(
                        SelectionLineRegion(
                            page_index=0,
                            block_index=1,
                            line_index=0,
                            global_line_index=0,
                            bbox_2d=(0, 0, 100, 20),
                            text_excerpt=statement,
                        ),
                        SelectionLineRegion(
                            page_index=0,
                            block_index=1,
                            line_index=1,
                            global_line_index=1,
                            bbox_2d=(0, 20, 100, 40),
                            text_excerpt=proof,
                        ),
                    ),
                    matched_page_indices=(0,),
                    selected_page_indices=(0,),
                ),
            ),
            session=session,
        )
    result = _selection_payload(result)

    assert result["text"] == markdown
    assert result["source_offsets"] == {"start": 0, "end": len(markdown)}
    assert result["statements"][0]["statement_index"] == 7
    assert result["statements"][0]["matched_parts"] == ["statement", "proof"]
    assert result["statements"][0]["coverage"] == 0.5
    assert result["selection_expansion"] == {
        "original_offsets": {"start": None, "end": None},
        "expanded_offsets": {"start": 0, "end": len(markdown)},
        "threshold": 0.5,
        "expanded_statement_indices": [7],
        "expanded_statement_names": ["Lemma 7"],
    }
    assert [region["global_line_index"] for region in result["line_regions"]] == [
        0,
        1,
        2,
    ]
    assert result["matched_blocks_by_page"] == [{"page_index": 0, "block_indices": [1]}]
    assert result["matched_page_indices"] == [0]
    assert result["resolved_pages"] == [
        {
            "page_index": 0,
            "rects": [
                {"x0": 0.0, "y0": 0.0, "x1": 100.0, "y1": 20.0},
                {"x0": 0.0, "y0": 20.0, "x1": 100.0, "y1": 40.0},
                {"x0": 0.0, "y0": 40.0, "x1": 100.0, "y1": 60.0},
            ],
        }
    ]
    assert result["debug_metrics"]["statement_expanded"] is True
    assert result["debug_metrics"]["expanded_statement_indices"] == [7]


async def test_statement_context_bbox_fallback_requires_page_and_overlap_threshold(
    session_factory,
) -> None:
    document_id = uuid4()
    matched_statement = "Lemma 8. Bbox overlap is enough."
    exact_threshold_statement = "Lemma 9. Exact threshold is not enough."
    other_page_statement = "Lemma 10. Other page does not match."
    markdown = "\n".join(
        [matched_statement, exact_threshold_statement, other_page_statement]
    )
    exact_start = len(matched_statement) + 1
    other_page_start = exact_start + len(exact_threshold_statement) + 1
    await _seed_statement_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        resolved_payload={
            "statements": [
                {
                    "index": 8,
                    "type": "Lemma",
                    "author_label": "8",
                    "statement": matched_statement,
                    "markdown_start_offset": 0,
                    "markdown_end_offset": len(matched_statement),
                    "line_regions": [
                        {
                            "page_index": 0,
                            "bbox_2d": [84, 0, 184, 100],
                        }
                    ],
                },
                {
                    "index": 9,
                    "type": "Lemma",
                    "author_label": "9",
                    "statement": exact_threshold_statement,
                    "markdown_start_offset": exact_start,
                    "markdown_end_offset": exact_start + len(exact_threshold_statement),
                    "line_regions": [
                        {
                            "page_index": 0,
                            "bbox_2d": [85, 0, 185, 100],
                        }
                    ],
                },
                {
                    "index": 10,
                    "type": "Lemma",
                    "author_label": "10",
                    "statement": other_page_statement,
                    "markdown_start_offset": other_page_start,
                    "markdown_end_offset": other_page_start + len(other_page_statement),
                    "line_regions": [
                        {
                            "page_index": 1,
                            "bbox_2d": [0, 0, 100, 100],
                        }
                    ],
                },
            ]
        },
    )

    async with session_factory() as session:
        result = await add_statement_context_to_selection(
            document_id=document_id,
            markdown_text=markdown,
            result=ResolvedSelectionDraft.from_resolution_result(
                document_id=document_id,
                result=_typed_selection_result(
                    text="bbox selection",
                    line_regions=(
                        SelectionLineRegion(
                            page_index=0,
                            block_index=None,
                            line_index=None,
                            global_line_index=None,
                            bbox_2d=(0, 0, 100, 100),
                            text_excerpt="bbox selection",
                        ),
                    ),
                    matched_page_indices=(0,),
                    selected_page_indices=(0,),
                ),
            ),
            session=session,
        )
    result = _selection_payload(result)

    assert result["text"] == matched_statement
    assert [statement["statement_index"] for statement in result["statements"]] == [8]
    assert result["statements"][0]["coverage"] == 1.0
    assert result["selection_expansion"]["expanded_statement_indices"] == [8]
    assert result["source_offsets"] == {"start": 0, "end": len(matched_statement)}


async def test_statement_context_without_offsets_or_line_regions_returns_selection(
    session_factory,
) -> None:
    document_id = uuid4()
    draft = ResolvedSelectionDraft.from_resolution_result(
        document_id=document_id,
        result=_typed_selection_result(
            text="Unmapped selection.",
            source_offsets=SelectionOffsets(start=None, end=None),
            selected_line_count=0,
            mapped_line_count=0,
            selected_page_indices=(),
        ),
    )

    async with session_factory() as session:
        result = await add_statement_context_to_selection(
            document_id=document_id,
            markdown_text="Unmapped selection.",
            result=draft,
            session=session,
        )
    result = _selection_payload(result)

    assert result["text"] == "Unmapped selection."
    assert result["source_offsets"] == {"start": None, "end": None}
    assert result["line_regions"] == []
    assert result["statements"] == []
    assert result["selection_expansion"] is None
    assert result["debug_metrics"]["statement_expanded"] is False
    assert result["debug_metrics"]["has_source_offsets"] is False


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

    def fail_raw_fallback(document_id, raw_text):
        del document_id, raw_text
        raise AssertionError("raw fallback should not handle unavailable alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_page_shards",
        unavailable_shards,
    )
    monkeypatch.setattr(
        ResolvedSelectionDraft,
        "raw_fallback",
        staticmethod(fail_raw_fallback),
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

    def fail_raw_fallback(document_id, raw_text):
        del document_id, raw_text
        raise AssertionError("raw fallback should not handle corrupt alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_page_shards",
        corrupt_shards,
    )
    monkeypatch.setattr(
        ResolvedSelectionDraft,
        "raw_fallback",
        staticmethod(fail_raw_fallback),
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
