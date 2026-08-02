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

import app.documents.selection.resolution as selection_resolution_module
from app.documents.alignment.service import (
    AlignmentIndexService,
    AlignmentInvariantError,
    AlignmentUnavailableError,
)
from app.documents.alignment.sources import AlignmentReadSource
from app.documents.enums import DocumentStatus
from app.documents.exceptions import DocumentSelectionUnresolvableError
from app.documents.models import Document, DocumentArtifact
from app.documents.schemas import SelectionResolvePageRequest
from app.documents.selection.resolution import SelectionResolutionService
from app.selection.geometry import StrictSelectionRect
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.selection.shards import (
    AlignmentFragmentReadModel,
    AlignmentLineReadModel,
    SelectionAlignmentIndex,
)


def _selection_payload(result):
    if hasattr(result, "to_response"):
        return result.to_response().model_dump(mode="python")
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="python")
    return result


def _selection_source(
    document_id: UUID,
    markdown: str,
    *,
    pipeline_generation_id: UUID | None = None,
    ocr_revision: int = 0,
) -> AlignmentReadSource:
    return AlignmentReadSource(
        document_id=document_id,
        ocr_markdown=markdown,
        pipeline_generation_id=pipeline_generation_id or uuid4(),
        ocr_revision=ocr_revision,
    )


def _alignment_line(
    text: str,
    *,
    markdown_start: int | None,
    markdown_end: int | None,
    sentence_indices: tuple[int, ...] = (),
) -> AlignmentLineReadModel:
    return AlignmentLineReadModel(
        global_line_index=0,
        page_index=0,
        block_index=0,
        line_index=0,
        bbox_2d=(0.0, 0.0, 100.0, 20.0),
        text=text,
        text_excerpt=text,
        markdown_fragments=(
            AlignmentFragmentReadModel(
                text=text,
                markdown_start=markdown_start,
                markdown_end=markdown_end,
                sentence_indices=sentence_indices,
            ),
        ),
        match_modes=(),
    )


def _selection_alignment_index(line: AlignmentLineReadModel) -> SelectionAlignmentIndex:
    return SelectionAlignmentIndex(lines=(line,))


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
                    "system_number": "1",
                    "statement": "Theorem 0.",
                    "references": [],
                },
                {
                    "index": 3,
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "4",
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
                    "references": [0],
                },
                {
                    "index": 4,
                    "type": "Corollary",
                    "author_label": "4",
                    "system_number": "5",
                    "statement": "Corollary 4.",
                    "references": [3],
                },
            ]
        },
    )

    async def fake_alignment_index(self, *, source, page_indices, session):
        del self, source, page_indices, session
        return _selection_alignment_index(
            _alignment_line(
                statement,
                markdown_start=0,
                markdown_end=len(statement),
                sentence_indices=(0,),
            )
        )

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_alignment_index",
        fake_alignment_index,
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
                    "system_number": "9",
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

    async def fake_alignment_index(self, *, source, page_indices, session):
        del self, source, page_indices, session
        return _selection_alignment_index(
            _alignment_line(
                statement,
                markdown_start=0,
                markdown_end=len(statement),
                sentence_indices=(0,),
            )
        )

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_alignment_index",
        fake_alignment_index,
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
        "policy": "majority_record",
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
async def test_resolve_with_alignment_rejects_empty_page_geometry(
    session_factory,
    monkeypatch,
) -> None:
    async def fail_alignment_index(self, *, source, page_indices, session):
        del self, source, page_indices, session
        raise AssertionError("empty selection geometry should fail before alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_alignment_index",
        fail_alignment_index,
    )

    async with session_factory() as session:
        with pytest.raises(DocumentSelectionUnresolvableError) as exc_info:
            await SelectionResolutionService().resolve_with_alignment(
                source=_selection_source(uuid4(), "Markdown."),
                pages=[],
                raw_text="Raw EmbedPDF text",
                session=session,
            )

    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "document_selection_unresolvable"
    assert exc_info.value.details["reason"] == (
        "SelectionGeometry.pages must be a non-empty tuple"
    )


@pytest.mark.asyncio
async def test_resolve_with_alignment_rejects_duplicate_page_geometry(
    session_factory,
    monkeypatch,
) -> None:
    async def fail_alignment_index(self, *, source, page_indices, session):
        del self, source, page_indices, session
        raise AssertionError(
            "duplicate selection geometry should fail before alignment"
        )

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_alignment_index",
        fail_alignment_index,
    )

    async with session_factory() as session:
        with pytest.raises(DocumentSelectionUnresolvableError) as exc_info:
            await SelectionResolutionService().resolve_with_alignment(
                source=_selection_source(uuid4(), "Markdown."),
                pages=[
                    SelectionResolvePageRequest(
                        page_index=0,
                        rects=[StrictSelectionRect(x0=0, y0=0, x1=100, y1=20)],
                    ),
                    SelectionResolvePageRequest(
                        page_index=0,
                        rects=[StrictSelectionRect(x0=200, y0=200, x1=300, y1=300)],
                    ),
                ],
                raw_text="Raw EmbedPDF text",
                session=session,
            )

    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "document_selection_unresolvable"
    assert exc_info.value.details["reason"] == (
        "SelectionGeometry rejects duplicate page_index 0"
    )


@pytest.mark.asyncio
async def test_resolve_with_alignment_propagates_unavailable_alignment_without_raw_fallback(
    session_factory,
    monkeypatch,
) -> None:
    async def unavailable_alignment_index(self, *, source, page_indices, session):
        del self, source, page_indices, session
        raise AlignmentUnavailableError(
            requested_page_indices=[0],
            missing_page_indices=[0],
            stale_page_indices=[],
        )

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_alignment_index",
        unavailable_alignment_index,
    )

    async with session_factory() as session:
        with pytest.raises(AlignmentUnavailableError) as exc_info:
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
    async def corrupt_alignment_index(self, *, source, page_indices, session):
        del self, source, page_indices, session
        raise AlignmentInvariantError("current alignment page is malformed")

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_alignment_index",
        corrupt_alignment_index,
    )

    async with session_factory() as session:
        with pytest.raises(AlignmentInvariantError):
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

    async def fake_alignment_index(self, *, source, page_indices, session):
        del self, source, page_indices, session
        return _selection_alignment_index(
            _alignment_line(
                "Markdown.",
                markdown_start=0,
                markdown_end=len(markdown),
                sentence_indices=(0,),
            )
        )

    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_alignment_index",
        fake_alignment_index,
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


@pytest.mark.asyncio
async def test_same_generation_ocr_republish_invalidates_bounded_sentence_span_cache(
    session_factory,
    monkeypatch,
) -> None:
    markdown_revisions = [
        f"OCR revision {revision}. A second sentence." for revision in range(9)
    ]
    segmented_markdown: list[str] = []
    original_splitter = selection_resolution_module.split_markdown_sentences

    def counting_splitter(markdown_text: str):
        segmented_markdown.append(markdown_text)
        return original_splitter(markdown_text)

    async def fake_alignment_index(self, *, source, page_indices, session):
        del self, source, page_indices, session
        return _selection_alignment_index(
            _alignment_line(
                "No geometry match.",
                markdown_start=None,
                markdown_end=None,
            )
        )

    selection_resolution_module._sentence_spans_by_generation.clear()
    monkeypatch.setattr(
        selection_resolution_module,
        "split_markdown_sentences",
        counting_splitter,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "require_current_alignment_index",
        fake_alignment_index,
    )
    pages = [
        SelectionResolvePageRequest(
            page_index=0,
            rects=[StrictSelectionRect(x0=200, y0=200, x1=300, y1=300)],
        )
    ]

    try:
        async with session_factory() as session:
            service = SelectionResolutionService()
            document_id = uuid4()
            pipeline_generation_id = uuid4()
            sources = [
                _selection_source(
                    document_id,
                    markdown,
                    pipeline_generation_id=pipeline_generation_id,
                    ocr_revision=revision,
                )
                for revision, markdown in enumerate(markdown_revisions)
            ]
            for source in sources:
                await service.resolve_with_alignment(
                    source=source,
                    pages=pages,
                    raw_text="Raw text",
                    session=session,
                )

            # A same-generation OCR republish gets its own sentence spans. The
            # newest of nine revisions remains cached, while the oldest was
            # evicted from the eight-entry cache and must be segmented again.
            await service.resolve_with_alignment(
                source=sources[-1],
                pages=pages,
                raw_text="Raw text",
                session=session,
            )
            await service.resolve_with_alignment(
                source=sources[0],
                pages=pages,
                raw_text="Raw text",
                session=session,
            )
    finally:
        selection_resolution_module._sentence_spans_by_generation.clear()

    assert segmented_markdown == [*markdown_revisions, markdown_revisions[0]]
