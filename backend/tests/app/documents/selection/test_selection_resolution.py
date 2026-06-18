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
from app.documents.selection.resolution import SelectionResolutionService
from app.selection.geometry import StrictSelectionRect
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.selection.source_hashes import (
    AlignmentSourceHashes,
    compute_ocr_markdown_sha256,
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
            source_pdf_sha256="d" * 64,
        ),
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

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_page_shards",
        unavailable_shards,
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

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_page_shards",
        corrupt_shards,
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
