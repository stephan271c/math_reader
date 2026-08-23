"""Statement expansion post-processing tests."""

from __future__ import annotations

from uuid import UUID
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from app.documents.enums import DocumentStatus
from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.models import Document, DocumentArtifact
from app.documents.schemas import SelectionResolvePageRequest
from app.documents.selection.response_drafts import ResolvedSelectionDraft
from app.documents.selection.statement_expansion import (
    expand_selection_to_statements,
    normalize_statement_part_span,
)
from app.statement_index.models import DocumentStatement
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from app.selection.geometry import StrictSelectionRect
from doc_processing.markdown.parsing import (
    MarkdownSentenceSpan,
    split_markdown_sentences,
)
from doc_processing.selection.resolution import (
    SelectionLineRegion,
    SelectionOffsets,
)
from doc_processing.selection.shards import (
    AlignmentFragmentReadModel,
    AlignmentLineReadModel,
    SelectionAlignmentIndex,
)
from tests.selection_result_builders import selection_resolution_result


def _sentence_spans(markdown: str) -> tuple[MarkdownSentenceSpan, ...]:
    return tuple(split_markdown_sentences(markdown))


def _alignment_index(
    markdown: str,
    geometry: list[tuple[int, tuple[float, float, float, float]]] | None = None,
) -> SelectionAlignmentIndex:
    spans: list[tuple[int, int]] = []
    cursor = 0
    for line in markdown.splitlines(keepends=True):
        end = cursor + len(line.rstrip("\r\n"))
        if cursor < end:
            spans.append((cursor, end))
        cursor += len(line)
    if cursor < len(markdown):
        spans.append((cursor, len(markdown)))
    if not spans:
        spans.append((0, len(markdown)))
    if geometry is None:
        geometry = [
            (0, (0.0, float(index * 20), 100.0, float((index + 1) * 20)))
            for index in range(len(spans))
        ]
    assert len(geometry) == len(spans)
    return SelectionAlignmentIndex(
        lines=tuple(
            AlignmentLineReadModel(
                global_line_index=index,
                page_index=page_index,
                block_index=0,
                line_index=index,
                bbox_2d=bbox,
                text=markdown[start:end],
                text_excerpt=markdown[start:end],
                markdown_fragments=(
                    AlignmentFragmentReadModel(
                        text=markdown[start:end],
                        markdown_start=start,
                        markdown_end=end,
                    ),
                ),
                match_modes=("direct",),
            )
            for index, ((start, end), (page_index, bbox)) in enumerate(
                zip(spans, geometry, strict=True)
            )
        )
    )


async def _seed_statement_row(
    session_factory,
    *,
    document_id: UUID,
    markdown: str,
    **statement_overrides: object,
) -> None:
    statement_values = {
        "document_id": document_id,
        "statement_index": 3,
        "statement_type": "Lemma",
        "author_label": "3",
        "system_number": "3",
        "statement_text": "Lemma 3. A statement.",
        "proof_text": None,
        "markdown_start_offset": 0,
        "markdown_end_offset": 20,
        "markdown_start_line": 1,
        "markdown_end_line": 1,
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
    statement_values.update(statement_overrides)
    if (
        statement_values.get("proof_markdown_start_offset") is not None
        and statement_values.get("proof_markdown_end_offset") is not None
    ):
        statement_values.setdefault("proof_markdown_start_line", 2)
        statement_values.setdefault("proof_markdown_end_line", 2)

    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Selection Doc",
                original_filename="selection.pdf",
                file_size=10,
                checksum_sha256="s" * 64,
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
        session.add(DocumentStatement(**statement_values))
        await session.commit()


async def test_statement_context_includes_line_match_without_expandable_offsets(
    session_factory,
) -> None:
    document_id = uuid4()
    markdown = "Lemma 3. A statement."
    await _seed_statement_row(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        markdown_start_offset=None,
        markdown_end_offset=None,
        proof_markdown_start_offset=None,
        proof_markdown_end_offset=None,
        line_regions_json=[
            {
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "global_line_index": 0,
                "bbox_2d": [0, 0, 100, 20],
            }
        ],
    )

    draft = ResolvedSelectionDraft.from_resolution_result(
        document_id=document_id,
        result=selection_resolution_result(
            text="line selection",
            line_regions=(
                SelectionLineRegion(
                    page_index=0,
                    block_index=0,
                    line_index=0,
                    global_line_index=0,
                    bbox_2d=(0, 0, 100, 20),
                    text_excerpt=markdown,
                ),
            ),
            matched_page_indices=(0,),
            selected_page_indices=(0,),
        ),
    )
    async with session_factory() as session:
        result = await expand_selection_to_statements(
            document_id=document_id,
            markdown_text=markdown,
            sentence_spans=_sentence_spans(markdown),
            result=draft,
            session=session,
            alignment_index=_alignment_index(markdown),
        )

    assert result == draft


async def test_statement_context_prefers_stable_line_identity_over_shared_bbox(
    session_factory,
) -> None:
    document_id = uuid4()
    markdown = "Lemma 3. A statement."
    shared_bbox = [0, 0, 100, 20]
    await _seed_statement_row(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        line_regions_json=[
            {
                "page_index": 0,
                "global_line_index": 1,
                "bbox_2d": shared_bbox,
            }
        ],
    )
    draft = ResolvedSelectionDraft.from_resolution_result(
        document_id=document_id,
        result=selection_resolution_result(
            text="different line",
            line_regions=(
                SelectionLineRegion(
                    page_index=0,
                    block_index=None,
                    line_index=None,
                    global_line_index=2,
                    bbox_2d=(0, 0, 100, 20),
                    text_excerpt="different line",
                ),
            ),
            matched_page_indices=(0,),
            selected_page_indices=(0,),
        ),
    )

    async with session_factory() as session:
        result = await expand_selection_to_statements(
            document_id=document_id,
            markdown_text=markdown,
            sentence_spans=_sentence_spans(markdown),
            result=draft,
            session=session,
            alignment_index=_alignment_index(markdown),
        )

    assert result == draft


async def test_statement_context_expands_independent_proof_span(
    session_factory,
) -> None:
    document_id = uuid4()
    proof = "Proof. Optional proof span."
    markdown = f"Heading before proof. {proof}"
    proof_start = markdown.index(proof)
    proof_end = proof_start + len(proof)
    await _seed_statement_row(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        statement_text="Lemma 3. A statement.",
        proof_text=proof,
        markdown_start_offset=None,
        markdown_end_offset=None,
        proof_markdown_start_offset=proof_start,
        proof_markdown_end_offset=proof_end,
    )

    async with session_factory() as session:
        result = await expand_selection_to_statements(
            document_id=document_id,
            markdown_text=markdown,
            sentence_spans=_sentence_spans(markdown),
            result=ResolvedSelectionDraft.from_resolution_result(
                document_id=document_id,
                result=selection_resolution_result(
                    text=proof,
                    source_offsets=SelectionOffsets(start=proof_start, end=proof_end),
                    sentence_indices=(0,),
                ),
            ),
            session=session,
            alignment_index=_alignment_index(markdown),
        )
    assert result.text == proof
    assert result.source_offsets == SelectionOffsets(start=proof_start, end=proof_end)


async def test_statement_context_combines_preceding_proof_and_statement_spans(
    session_factory,
) -> None:
    document_id = uuid4()
    proof = "Proof text is here.."
    statement = "Statement text here."
    markdown = f"{proof} Gap. {statement}"
    statement_start = markdown.index(statement)
    statement_end = statement_start + len(statement)
    await _seed_statement_row(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        statement_text=statement,
        proof_text=proof,
        markdown_start_offset=statement_start,
        markdown_end_offset=statement_end,
        proof_markdown_start_offset=0,
        proof_markdown_end_offset=len(proof),
    )
    selected_start = len(proof) // 2
    selected_end = statement_start + len(statement) // 2

    async with session_factory() as session:
        result = await expand_selection_to_statements(
            document_id=document_id,
            markdown_text=markdown,
            sentence_spans=_sentence_spans(markdown),
            result=ResolvedSelectionDraft.from_resolution_result(
                document_id=document_id,
                result=selection_resolution_result(
                    text=markdown[selected_start:selected_end],
                    source_offsets=SelectionOffsets(
                        start=selected_start,
                        end=selected_end,
                    ),
                ),
            ),
            session=session,
            alignment_index=_alignment_index(markdown),
        )

    assert result.text == markdown
    assert result.source_offsets == SelectionOffsets(start=0, end=statement_end)


@pytest.mark.parametrize(
    "overrides",
    [
        {"markdown_start_offset": 10, "markdown_end_offset": None},
        {"markdown_start_offset": -1, "markdown_end_offset": 20},
        {"markdown_start_offset": 20, "markdown_end_offset": 20},
        {"markdown_start_offset": 21, "markdown_end_offset": 20},
        {"proof_markdown_start_offset": 10, "proof_markdown_end_offset": None},
        {"proof_markdown_start_offset": -1, "proof_markdown_end_offset": 20},
        {"proof_markdown_start_offset": 21, "proof_markdown_end_offset": 20},
    ],
)
async def test_statement_storage_rejects_malformed_present_spans(
    session_factory,
    overrides: dict[str, object],
) -> None:
    document_id = uuid4()
    markdown = "Lemma 3. A statement."
    with pytest.raises(IntegrityError, match="ck_doc_statements"):
        await _seed_statement_row(
            session_factory,
            document_id=document_id,
            markdown=markdown,
            line_regions_json=[
                {
                    "page_index": 0,
                    "block_index": 0,
                    "line_index": 0,
                    "global_line_index": 0,
                    "bbox_2d": [0, 0, 100, 20],
                }
            ],
            **overrides,
        )


@pytest.mark.parametrize(
    ("part_name", "start", "end"),
    [
        ("statement", True, 20),
        ("statement", 0, False),
        ("statement", "0", 20),
        ("statement", 0, "20"),
        ("statement", None, 20),
        ("statement", -1, 20),
        ("statement", 20, 20),
        ("body", 0, 20),
        ("proof", False, 20),
        ("proof", 0, True),
    ],
)
def test_statement_part_span_rejects_malformed_inputs(
    part_name: str,
    start: object,
    end: object,
) -> None:
    with pytest.raises(DocumentSelectionInvariantError):
        normalize_statement_part_span(
            statement_index=3,
            part_name=part_name,
            start=start,
            end=end,
        )


def test_statement_part_span_accepts_valid_span() -> None:
    span = normalize_statement_part_span(
        statement_index=3,
        part_name="proof",
        start=10,
        end=30,
    )

    assert span is not None
    assert span.offsets == SelectionOffsets(start=10, end=30)
    assert span.length == 20
    assert span.overlap_with(SelectionOffsets(start=15, end=40)) == 15


async def _seed_statement_document(
    session_factory,
    *,
    document_id: UUID,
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


async def test_statement_context_expands_statement_without_proof(
    session_factory,
) -> None:
    document_id = uuid4()
    statement = "Corollary 5. A standalone statement has no proof metadata."
    selected_end = len(statement) // 2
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
                    "system_number": "5",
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
        result = await expand_selection_to_statements(
            document_id=document_id,
            markdown_text=statement,
            sentence_spans=_sentence_spans(statement),
            result=ResolvedSelectionDraft.from_resolution_result(
                document_id=document_id,
                result=selection_resolution_result(
                    text=statement[:selected_end],
                    source_offsets=SelectionOffsets(start=0, end=selected_end),
                    sentence_indices=(0,),
                    matched_page_indices=(0,),
                    selected_page_indices=(0,),
                ),
            ),
            session=session,
            alignment_index=_alignment_index(statement),
        )
    assert result.text == statement
    assert result.source_offsets == SelectionOffsets(start=0, end=len(statement))


async def test_statement_context_below_threshold_keeps_selection_text_and_full_locations(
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
                    "system_number": "6",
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
        result = await expand_selection_to_statements(
            document_id=document_id,
            markdown_text=markdown,
            sentence_spans=_sentence_spans(markdown),
            result=ResolvedSelectionDraft.from_resolution_result(
                document_id=document_id,
                result=selection_resolution_result(
                    text=statement[:selected_end],
                    source_offsets=SelectionOffsets(start=0, end=selected_end),
                    sentence_indices=(0,),
                    matched_page_indices=(0,),
                    selected_page_indices=(0,),
                ),
            ),
            session=session,
            alignment_index=_alignment_index(markdown),
        )
    assert result.text == statement[:selected_end]
    assert result.source_offsets == SelectionOffsets(start=0, end=selected_end)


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
                    "system_number": "7",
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
        result = await expand_selection_to_statements(
            document_id=document_id,
            markdown_text=markdown,
            sentence_spans=_sentence_spans(markdown),
            result=ResolvedSelectionDraft.from_resolution_result(
                document_id=document_id,
                result=selection_resolution_result(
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
            alignment_index=_alignment_index(markdown),
        )
    assert result.text == markdown
    assert result.source_offsets == SelectionOffsets(start=0, end=len(markdown))
    assert [region.global_line_index for region in result.line_regions] == [0, 1]
    assert result.to_response(fallback_pages=[]).model_dump(mode="python") == {
        "document_id": document_id,
        "text": markdown,
        "pages": [
            {
                "page_index": 0,
                "rects": [
                    {"x0": 0.0, "y0": 0.0, "x1": 100.0, "y1": 20.0},
                    {"x0": 0.0, "y0": 20.0, "x1": 100.0, "y1": 40.0},
                ],
            }
        ],
        "sentence_indices": [0, 1, 2, 3],
        "source_offsets": {"start": 0, "end": len(markdown)},
    }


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
                    "system_number": "8",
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
                    "system_number": "9",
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
                    "system_number": "10",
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
        result = await expand_selection_to_statements(
            document_id=document_id,
            markdown_text=markdown,
            sentence_spans=_sentence_spans(markdown),
            result=ResolvedSelectionDraft.from_resolution_result(
                document_id=document_id,
                result=selection_resolution_result(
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
            alignment_index=_alignment_index(
                markdown,
                geometry=[
                    (0, (84.0, 0.0, 184.0, 100.0)),
                    (0, (85.0, 0.0, 185.0, 100.0)),
                    (1, (0.0, 0.0, 100.0, 100.0)),
                ],
            ),
        )
    assert result.text == matched_statement
    assert result.source_offsets == SelectionOffsets(
        start=0,
        end=len(matched_statement),
    )


async def test_statement_context_without_offsets_or_line_regions_returns_selection(
    session_factory,
) -> None:
    document_id = uuid4()
    draft = ResolvedSelectionDraft.from_resolution_result(
        document_id=document_id,
        result=selection_resolution_result(
            text="Unmapped selection.",
            source_offsets=SelectionOffsets(start=None, end=None),
            selected_page_indices=(),
        ),
    )

    async with session_factory() as session:
        result = await expand_selection_to_statements(
            document_id=document_id,
            markdown_text="Unmapped selection.",
            sentence_spans=_sentence_spans("Unmapped selection."),
            result=draft,
            session=session,
            alignment_index=_alignment_index("Unmapped selection."),
        )
    assert result == draft


async def test_dangling_relationship_does_not_block_compact_selection(
    session_factory,
) -> None:
    document_id = uuid4()
    statement = "Lemma 11. Dangling relationship pointer."
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Selection Doc",
                original_filename="selection.pdf",
                file_size=10,
                checksum_sha256="e" * 64,
                status=DocumentStatus.statements_ready,
            )
        )
        session.add(
            DocumentArtifact(
                document_id=document_id,
                ocr_markdown=statement,
                ocr_blocks_json=[],
            )
        )
        session.add(
            DocumentStatement(
                document_id=document_id,
                statement_index=11,
                statement_type="Lemma",
                author_label="11",
                system_number="11",
                statement_text=statement,
                markdown_start_offset=0,
                markdown_end_offset=len(statement),
                markdown_start_line=1,
                markdown_end_line=1,
                pdf_regions_json=[],
                line_regions_json=[],
                proof_pdf_regions_json=[],
                proof_line_regions_json=[],
                references=[999],
            )
        )
        await session.commit()

    async with session_factory() as session:
        result = await expand_selection_to_statements(
            document_id=document_id,
            markdown_text=statement,
            sentence_spans=_sentence_spans(statement),
            result=ResolvedSelectionDraft.from_resolution_result(
                document_id=document_id,
                result=selection_resolution_result(
                    text=statement[:20],
                    source_offsets=SelectionOffsets(start=0, end=20),
                ),
            ),
            session=session,
            alignment_index=_alignment_index(statement),
        )

    response = result.to_response(
        fallback_pages=[
            SelectionResolvePageRequest(
                page_index=0,
                rects=[StrictSelectionRect(x0=1, y0=2, x1=3, y1=4)],
            )
        ]
    )
    assert response.model_dump(mode="python") == {
        "document_id": document_id,
        "text": statement,
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 0.0, "y0": 0.0, "x1": 100.0, "y1": 20.0}],
            }
        ],
        "sentence_indices": [0, 1],
        "source_offsets": {"start": 0, "end": len(statement)},
    }
