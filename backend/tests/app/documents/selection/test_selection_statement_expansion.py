"""Statement expansion post-processing tests."""

from __future__ import annotations

from dataclasses import replace
from typing import cast
from uuid import UUID
from uuid import uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from app.documents.enums import DocumentStatus
from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.models import Document, DocumentArtifact
from app.documents.regions import AppLineRegion
from app.documents.selection.response_drafts import ResolvedSelectionDraft
from app.documents.selection.statement_expansion import (
    STATEMENT_EXPANSION_THRESHOLD,
    StatementPart,
    StatementSelectionMatch,
    _apply_statement_expansion,
    _score_statement_by_line_regions,
    _score_statement_by_offsets,
    add_statement_context_to_selection,
    normalize_statement_part_span,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.models import DocumentStatement
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from app.statement_index.schemas import StatementIndexRecord, statement_source_span
from doc_processing.selection.resolution import (
    SelectionLineRegion,
    SelectionOffsets,
)
from tests.selection_result_builders import selection_resolution_result


def _selection_payload(result):
    if hasattr(result, "to_response"):
        return result.to_response().model_dump(mode="python")
    if hasattr(result, "model_dump"):
        return result.model_dump(mode="python")
    return result


def _statement_record(
    *,
    statement_index: int = 3,
    markdown_start_offset: object = 0,
    markdown_end_offset: object = 20,
    proof_markdown_start_offset: object = None,
    proof_markdown_end_offset: object = None,
) -> StatementIndexRecord:
    return StatementIndexRecord(
        id=uuid4(),
        document_id=uuid4(),
        statement_index=statement_index,
        statement_type="Lemma",
        author_label=str(statement_index),
        system_number=str(statement_index),
        statement_text="Lemma. A statement.",
        proof_text="Proof. Argument.",
        labels=[],
        source_span=statement_source_span(
            start_offset=cast(int | None, markdown_start_offset),
            end_offset=cast(int | None, markdown_end_offset),
            start_line=1,
            end_line=1,
        ),
        page_coverage=None,
        pdf_regions=[],
        line_regions=[],
        proof_source_span=statement_source_span(
            start_offset=cast(int | None, proof_markdown_start_offset),
            end_offset=cast(int | None, proof_markdown_end_offset),
            start_line=2 if proof_markdown_start_offset is not None else None,
            end_line=2 if proof_markdown_end_offset is not None else None,
        ),
        proof_page_coverage=None,
        proof_pdf_regions=[],
        proof_line_regions=[],
        equations=[],
        references=[],
        used_by=[],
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

    async with session_factory() as session:
        result = await add_statement_context_to_selection(
            document_id=document_id,
            markdown_text=markdown,
            result=ResolvedSelectionDraft.from_resolution_result(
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
            ),
            session=session,
        )
    result = _selection_payload(result)

    assert result["text"] == "line selection"
    assert result["source_offsets"] == {"start": None, "end": None}
    assert result["selection_expansion"] is None
    assert result["statements"][0]["statement_index"] == 3
    assert result["statements"][0]["matched_parts"] == ["statement"]
    assert result["statements"][0]["coverage"] == 1.0


async def test_statement_context_keeps_independent_proof_offsets(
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
        result = await add_statement_context_to_selection(
            document_id=document_id,
            markdown_text=markdown,
            result=ResolvedSelectionDraft.from_resolution_result(
                document_id=document_id,
                result=selection_resolution_result(
                    text=proof,
                    source_offsets=SelectionOffsets(start=proof_start, end=proof_end),
                    sentence_indices=(0,),
                ),
            ),
            session=session,
        )
    result = _selection_payload(result)

    assert result["text"] == proof
    assert result["source_offsets"] == {"start": proof_start, "end": proof_end}
    assert result["statements"][0]["matched_parts"] == ["proof"]
    assert result["selection_expansion"]["expanded_statement_indices"] == [3]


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
    assert span.part == "proof"
    assert span.offsets == SelectionOffsets(start=10, end=30)
    assert span.length == 20
    assert span.overlap_with(SelectionOffsets(start=15, end=40)) == 15


def test_offset_scoring_rejects_candidate_without_usable_spans() -> None:
    statement = _statement_record(
        markdown_start_offset=None,
        markdown_end_offset=None,
        proof_markdown_start_offset=None,
        proof_markdown_end_offset=None,
    )

    with pytest.raises(DocumentSelectionInvariantError, match="no usable"):
        _score_statement_by_offsets(statement, start=0, end=10)


@pytest.mark.parametrize(
    ("start", "end"),
    [(10, 10), (12, 10)],
)
def test_statement_record_rejects_zero_length_or_reversed_spans(
    start: int,
    end: int,
) -> None:
    with pytest.raises(ValueError, match="start_offset < end_offset"):
        _statement_record(
            markdown_start_offset=start,
            markdown_end_offset=end,
        )


def test_offset_scoring_handles_proof_only_span() -> None:
    statement = _statement_record(
        markdown_start_offset=None,
        markdown_end_offset=None,
        proof_markdown_start_offset=10,
        proof_markdown_end_offset=30,
    )

    scored = _score_statement_by_offsets(statement, start=20, end=30)

    assert scored is not None
    assert scored.coverage == 0.5
    assert scored.statement_coverage == 0.0
    assert scored.proof_coverage == 0.5
    assert scored.record_coverage == 0.5
    assert scored.selection_precision == 1.0
    assert scored.evidence_method == "offsets"
    assert scored.matched_parts == ("proof",)
    assert scored.matched_part_names == ["proof"]
    assert scored.expanded_offsets == SelectionOffsets(start=10, end=30)


def test_offset_scoring_computes_statement_and_proof_coverage() -> None:
    statement = _statement_record(
        markdown_start_offset=0,
        markdown_end_offset=20,
        proof_markdown_start_offset=30,
        proof_markdown_end_offset=50,
    )

    scored = _score_statement_by_offsets(statement, start=10, end=40)

    assert scored is not None
    assert scored.coverage == 0.5
    assert scored.statement_coverage == 0.5
    assert scored.proof_coverage == 0.5
    assert scored.record_coverage == 0.5
    assert scored.selection_precision == pytest.approx(2 / 3)
    assert scored.evidence_method == "offsets"
    assert scored.matched_parts == ("statement", "proof")
    assert scored.matched_part_names == ["statement", "proof"]
    assert scored.expanded_offsets == SelectionOffsets(start=0, end=50)
    assert scored.has_overlap is True
    assert scored.can_expand(STATEMENT_EXPANSION_THRESHOLD) is True
    assert scored.can_expand(0.6) is False


def test_offset_scoring_rejects_coverage_just_below_shared_threshold() -> None:
    statement = _statement_record(markdown_start_offset=0, markdown_end_offset=100)

    scored = _score_statement_by_offsets(statement, start=0, end=49)

    assert scored is not None
    assert scored.coverage == 0.49
    assert scored.can_expand(STATEMENT_EXPANSION_THRESHOLD) is False


def test_line_region_scoring_uses_shared_threshold_boundary() -> None:
    statement_regions = [
        AppLineRegion(
            page_index=0,
            bbox_2d=None,
            global_line_index=index,
        )
        for index in range(100)
    ]
    statement = replace(_statement_record(), line_regions=statement_regions)

    below = _score_statement_by_line_regions(
        statement,
        selection_line_regions=statement_regions[:49],
    )
    exact = _score_statement_by_line_regions(
        statement,
        selection_line_regions=statement_regions[:50],
    )

    assert below is not None
    assert below.coverage == 0.49
    assert below.can_expand(STATEMENT_EXPANSION_THRESHOLD) is False
    assert exact is not None
    assert exact.coverage == 0.5
    assert exact.statement_coverage == 0.5
    assert exact.proof_coverage == 0.0
    assert exact.record_coverage == 0.5
    assert exact.selection_precision == 1.0
    assert exact.evidence_method == "line_identity"
    assert exact.can_expand(STATEMENT_EXPANSION_THRESHOLD) is True


def test_line_region_scoring_does_not_override_different_stable_identities_with_bbox() -> (
    None
):
    shared_bbox = (0.0, 0.0, 100.0, 20.0)
    statement = replace(
        _statement_record(),
        line_regions=[
            AppLineRegion(
                page_index=0,
                global_line_index=1,
                bbox_2d=shared_bbox,
            )
        ],
    )

    scored = _score_statement_by_line_regions(
        statement,
        selection_line_regions=[
            AppLineRegion(
                page_index=0,
                global_line_index=2,
                bbox_2d=shared_bbox,
            )
        ],
    )

    assert scored is not None
    assert scored.statement_coverage == 0.0
    assert scored.selection_precision == 0.0


@pytest.mark.parametrize("coverage", [-0.01, 1.01, float("nan"), float("inf")])
def test_statement_selection_match_rejects_invalid_coverage(coverage: float) -> None:
    with pytest.raises(DocumentSelectionInvariantError, match="coverage"):
        StatementSelectionMatch(
            statement=_statement_record(),
            coverage=coverage,
            matched_parts=("statement",),
            expanded_offsets=SelectionOffsets(start=0, end=20),
        )


def test_statement_selection_match_rejects_unknown_parts() -> None:
    with pytest.raises(DocumentSelectionInvariantError, match="matched_parts"):
        StatementSelectionMatch(
            statement=_statement_record(),
            coverage=1.0,
            matched_parts=cast(tuple[StatementPart, ...], ("body",)),
            expanded_offsets=SelectionOffsets(start=0, end=20),
        )


def test_statement_selection_match_rejects_mutable_matched_parts() -> None:
    with pytest.raises(DocumentSelectionInvariantError, match="immutable tuple"):
        StatementSelectionMatch(
            statement=_statement_record(),
            coverage=1.0,
            matched_parts=cast(tuple[StatementPart, ...], ["statement"]),
            expanded_offsets=SelectionOffsets(start=0, end=20),
        )


def test_apply_statement_expansion_rejects_accepted_candidate_without_offsets() -> None:
    document_id = uuid4()
    original = ResolvedSelectionDraft.from_resolution_result(
        document_id=document_id,
        result=selection_resolution_result(
            text="selected",
            source_offsets=SelectionOffsets(start=0, end=8),
        ),
    )
    statement = _statement_record()
    accepted_without_offsets = StatementSelectionMatch(
        statement=statement,
        coverage=1.0,
        matched_parts=("statement",),
        expanded_offsets=SelectionOffsets(start=None, end=None),
    )

    assert accepted_without_offsets.can_expand(STATEMENT_EXPANSION_THRESHOLD) is False
    with pytest.raises(DocumentSelectionInvariantError, match="expanded offsets"):
        _apply_statement_expansion(
            result=original,
            markdown_text="Lemma. A statement.",
            expanded=[accepted_without_offsets],
            threshold=0.5,
        )


def test_apply_statement_expansion_preserves_broad_slice_for_disjoint_matches() -> None:
    document_id = uuid4()
    markdown = "Intro. Lemma 1. First claim. Gap text. Lemma 2. Second claim. Tail."
    first_start = markdown.index("Lemma 1")
    first_end = markdown.index(" Gap text")
    second_start = markdown.index("Lemma 2")
    second_end = markdown.index(" Tail")
    original = ResolvedSelectionDraft.from_resolution_result(
        document_id=document_id,
        result=selection_resolution_result(
            text="First claim",
            source_offsets=SelectionOffsets(start=first_start, end=first_end),
        ),
    )

    result = _apply_statement_expansion(
        result=original,
        markdown_text=markdown,
        expanded=[
            StatementSelectionMatch(
                statement=_statement_record(
                    statement_index=1,
                    markdown_start_offset=first_start,
                    markdown_end_offset=first_end,
                ),
                coverage=1.0,
                matched_parts=("statement",),
                expanded_offsets=SelectionOffsets(start=first_start, end=first_end),
            ),
            StatementSelectionMatch(
                statement=_statement_record(
                    statement_index=2,
                    markdown_start_offset=second_start,
                    markdown_end_offset=second_end,
                ),
                coverage=1.0,
                matched_parts=("statement",),
                expanded_offsets=SelectionOffsets(start=second_start, end=second_end),
            ),
        ],
        threshold=0.5,
    )
    payload = _selection_payload(result)

    assert payload["text"] == markdown[first_start:second_end].strip()
    assert payload["source_offsets"] == {"start": first_start, "end": second_end}
    assert payload["selection_expansion"]["expanded_statement_indices"] == [1, 2]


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
        result = await add_statement_context_to_selection(
            document_id=document_id,
            markdown_text=statement,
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
        )
    result = _selection_payload(result)

    assert result["text"] == statement
    assert result["source_offsets"] == {"start": 0, "end": len(statement)}
    assert result["selection_expansion"]["expanded_statement_indices"] == [5]
    assert result["statements"][0]["coverage"] == 0.5
    assert result["selection_expansion"]["threshold"] == (STATEMENT_EXPANSION_THRESHOLD)
    assert result["statements"][0]["name"] == "Corollary 5"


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
        result = await add_statement_context_to_selection(
            document_id=document_id,
            markdown_text=markdown,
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
        )
    result = _selection_payload(result)

    assert result["text"] == statement[:selected_end]
    assert result["source_offsets"] == {"start": 0, "end": selected_end}
    assert result["selection_expansion"] is None
    assert result["statements"][0]["name"] == "Lemma 6"
    assert result["statements"][0]["matched_parts"] == ["statement"]
    assert result["statements"][0]["coverage"] < 0.5
    assert result["debug_metrics"]["resolved_text_length"] == len(
        statement[:selected_end]
    )
    assert result["debug_metrics"]["final_resolution_method"] == "alignment"
    assert result["debug_metrics"]["has_source_offsets"] is True
    assert result["debug_metrics"]["statement_expanded"] is False
    assert "expanded_statement_indices" not in result["debug_metrics"]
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
        result = await add_statement_context_to_selection(
            document_id=document_id,
            markdown_text=markdown,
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
        "threshold": STATEMENT_EXPANSION_THRESHOLD,
        "policy": "majority_record",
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
    assert result["resolution_method"] == "alignment_statement_expanded"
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
    assert result["debug_metrics"]["final_resolution_method"] == (
        "alignment_statement_expanded"
    )
    assert result["debug_metrics"]["resolved_text_length"] == len(markdown)
    assert result["debug_metrics"]["has_source_offsets"] is True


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
        result = await add_statement_context_to_selection(
            document_id=document_id,
            markdown_text=markdown,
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
        result=selection_resolution_result(
            text="Unmapped selection.",
            source_offsets=SelectionOffsets(start=None, end=None),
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


async def test_statement_context_rejects_dangling_relationship_pointers(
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
        with pytest.raises(
            StatementIndexContractError, match="target_statement_index=999"
        ):
            await add_statement_context_to_selection(
                document_id=document_id,
                markdown_text=statement,
                result=ResolvedSelectionDraft.from_resolution_result(
                    document_id=document_id,
                    result=selection_resolution_result(
                        text=statement[:20],
                        source_offsets=SelectionOffsets(start=0, end=20),
                    ),
                ),
                session=session,
            )
