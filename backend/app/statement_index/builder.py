"""Build persistable statement-index drafts from sanitized app payloads."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import cast

from app.documents.regions import (
    AppLineRegion,
    AppPdfRegion,
    page_indices_from_app_regions,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.location_evidence import StatementLocationEvidence
from app.statement_index.sanitization import (
    AppResolvedStatements,
    AppStatementRow,
    StatementBodyRepairProvenance,
    StatementTextOrigin,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)
from doc_processing.text_spans import (
    half_open_span_line_numbers,
    line_start_offsets,
)


@dataclass(slots=True, frozen=True)
class StatementIndexInput:
    """Sanitized resolver output plus OCR text needed to derive line spans."""

    app_resolved_statements: AppResolvedStatements
    ocr_markdown: str


@dataclass(slots=True, frozen=True)
class StatementRowDraft:
    """Persistable statement row before ORM construction.

    Markdown offsets are zero-based half-open spans. When offsets are present,
    markdown line fields are recomputed as one-based values from OCR text.
    """

    statement_index: int
    statement_type: str
    author_label: str | None
    system_number: str
    statement_text: str
    statement_text_origin: StatementTextOrigin
    body_repair: StatementBodyRepairProvenance | None
    proof_text: str | None
    markdown_start_offset: int | None
    markdown_end_offset: int | None
    markdown_start_line: int | None
    markdown_end_line: int | None
    page_start_index: int | None
    page_end_index: int | None
    page_indices: list[int]
    pdf_regions: list[AppPdfRegion]
    line_regions: list[AppLineRegion]
    statement_location: StatementLocationEvidence | None
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_page_start_index: int | None
    proof_page_end_index: int | None
    proof_page_indices: list[int]
    proof_pdf_regions: list[AppPdfRegion]
    proof_line_regions: list[AppLineRegion]
    proof_location: StatementLocationEvidence | None
    equations: list[str] | None
    references: list[int]
    used_by: list[int]


@dataclass(slots=True, frozen=True)
class StatementLabelDraft:
    """Normalized lookup label derived from one statement row draft."""

    label_kind: str
    normalized_type: str
    normalized_label: str


def build_statement_row_drafts(
    statement_input: StatementIndexInput,
) -> list[StatementRowDraft]:
    """Project canonical app rows into statement drafts for storage."""

    statement_rows = statement_input.app_resolved_statements.statement_rows()
    line_starts = line_start_offsets(statement_input.ocr_markdown)
    drafts: list[StatementRowDraft] = []
    for row in statement_rows:
        draft = _build_statement_row_draft(
            statement=row,
            line_starts=line_starts,
            ocr_markdown=statement_input.ocr_markdown,
        )
        drafts.append(draft)
    return drafts


def build_statement_label_drafts(
    row_draft: StatementRowDraft,
) -> list[StatementLabelDraft]:
    """Build normalized author/system labels used for exact name lookup."""

    normalized_statement_type = normalize_type(row_draft.statement_type)
    if not normalized_statement_type:
        return []

    rows: list[StatementLabelDraft] = []
    seen: set[tuple[str, str, str]] = set()
    for label_kind, raw_label in (
        ("author_label", row_draft.author_label),
        ("system_number", row_draft.system_number),
    ):
        normalized_label = normalize_label_canonical(raw_label)
        if not normalized_label:
            continue
        key = (label_kind, normalized_statement_type, normalized_label)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            StatementLabelDraft(
                label_kind=label_kind,
                normalized_type=normalized_statement_type,
                normalized_label=normalized_label,
            )
        )
    return rows


def link_statement_graph(
    drafts: Sequence[StatementRowDraft],
) -> list[StatementRowDraft]:
    """Resolve stored reference pointers and derive inverse `used_by` pointers."""

    known_indices = {draft.statement_index for draft in drafts}
    used_by_by_index: dict[int, list[int]] = {
        draft.statement_index: [] for draft in drafts
    }

    for source in drafts:
        for target_index in source.references:
            if target_index not in known_indices:
                raise StatementIndexContractError(
                    "Statement reference points to an unknown statement index "
                    f"source_statement_index={source.statement_index}, "
                    f"target_statement_index={target_index}."
                )
            used_by_by_index[target_index].append(source.statement_index)

    return [
        replace(draft, used_by=used_by_by_index[draft.statement_index])
        for draft in drafts
    ]


def _build_statement_row_draft(
    *,
    statement: AppStatementRow,
    line_starts: tuple[int, ...],
    ocr_markdown: str,
) -> StatementRowDraft:
    (
        markdown_start_offset,
        markdown_end_offset,
        markdown_start_line,
        markdown_end_line,
    ) = _offset_and_line_span(
        start=statement.markdown_start_offset,
        end=statement.markdown_end_offset,
        start_line=statement.markdown_start_line,
        end_line=statement.markdown_end_line,
        end_field="markdown_end_offset",
        line_starts=line_starts,
        ocr_markdown=ocr_markdown,
    )
    if statement.statement_text_origin == "ocr":
        if markdown_start_offset is None or markdown_end_offset is None:
            raise StatementIndexContractError(
                "OCR-origin statement text requires canonical OCR offsets for "
                f"statement_index={statement.statement_index}."
            )
        canonical_ocr_text = ocr_markdown[markdown_start_offset:markdown_end_offset]
        if statement.statement_text != canonical_ocr_text:
            raise StatementIndexContractError(
                "OCR-origin statement text must equal the complete canonical OCR "
                f"slice for statement_index={statement.statement_index}."
            )

    pdf_regions = list(statement.pdf_regions)
    line_regions = list(statement.line_regions)
    page_indices = page_indices_from_app_regions(pdf_regions, line_regions)
    page_start_index, page_end_index = _page_bounds(page_indices)

    (
        proof_markdown_start_offset,
        proof_markdown_end_offset,
        proof_markdown_start_line,
        proof_markdown_end_line,
    ) = _offset_and_line_span(
        start=statement.proof_markdown_start_offset,
        end=statement.proof_markdown_end_offset,
        start_line=statement.proof_markdown_start_line,
        end_line=statement.proof_markdown_end_line,
        end_field="proof_markdown_end_offset",
        line_starts=line_starts,
        ocr_markdown=ocr_markdown,
    )
    proof_pdf_regions = list(statement.proof_pdf_regions)
    proof_line_regions = list(statement.proof_line_regions)
    proof_page_indices = page_indices_from_app_regions(
        proof_pdf_regions, proof_line_regions
    )
    proof_page_start_index, proof_page_end_index = _page_bounds(proof_page_indices)

    return StatementRowDraft(
        statement_index=statement.statement_index,
        statement_type=statement.statement_type,
        author_label=statement.author_label,
        system_number=statement.system_number,
        statement_text=statement.statement_text,
        statement_text_origin=statement.statement_text_origin,
        body_repair=statement.body_repair,
        proof_text=statement.proof_text,
        markdown_start_offset=markdown_start_offset,
        markdown_end_offset=markdown_end_offset,
        markdown_start_line=markdown_start_line,
        markdown_end_line=markdown_end_line,
        page_start_index=page_start_index,
        page_end_index=page_end_index,
        page_indices=page_indices,
        pdf_regions=pdf_regions,
        line_regions=line_regions,
        statement_location=statement.statement_location,
        proof_markdown_start_offset=proof_markdown_start_offset,
        proof_markdown_end_offset=proof_markdown_end_offset,
        proof_markdown_start_line=proof_markdown_start_line,
        proof_markdown_end_line=proof_markdown_end_line,
        proof_page_start_index=proof_page_start_index,
        proof_page_end_index=proof_page_end_index,
        proof_page_indices=proof_page_indices,
        proof_pdf_regions=proof_pdf_regions,
        proof_line_regions=proof_line_regions,
        proof_location=statement.proof_location,
        equations=list(statement.equations)
        if statement.equations is not None
        else None,
        references=list(statement.references),
        used_by=[],
    )


def _offset_and_line_span(
    *,
    start: int | None,
    end: int | None,
    start_line: int | None,
    end_line: int | None,
    end_field: str,
    line_starts: tuple[int, ...],
    ocr_markdown: str,
) -> tuple[int | None, int | None, int | None, int | None]:
    """Check OCR bounds and derive lines from canonical half-open offsets."""

    if start is None:
        return (
            None,
            None,
            start_line,
            end_line,
        )

    end = cast(int, end)
    if end > len(ocr_markdown):
        raise StatementIndexContractError(
            f"Statement row draft field {end_field} must be within OCR markdown "
            f"bounds; got {end}, length={len(ocr_markdown)}."
        )
    start_line, end_line = half_open_span_line_numbers(
        line_starts=line_starts,
        start=start,
        end=end,
    )
    return start, end, start_line, end_line


def _page_bounds(page_indices: list[int]) -> tuple[int | None, int | None]:
    return (
        page_indices[0] if page_indices else None,
        page_indices[-1] if page_indices else None,
    )
