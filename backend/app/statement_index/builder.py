from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, replace
import re

from app.region_geometry import (
    AppLineRegion,
    AppPdfRegion,
    page_indices_from_app_regions,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.sanitization import (
    AppResolvedStatements,
    AppStatementRow,
    ordered_unique_ints,
)
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)


@dataclass(slots=True, frozen=True)
class StatementIndexInput:
    app_resolved_statements: AppResolvedStatements
    ocr_markdown: str | None
    source_payload_hash: str | None


@dataclass(slots=True, frozen=True)
class StatementRowDraft:
    statement_index: int
    statement_type: str | None
    author_label: str | None
    system_number: str | None
    statement_text: str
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
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_page_start_index: int | None
    proof_page_end_index: int | None
    proof_page_indices: list[int]
    proof_pdf_regions: list[AppPdfRegion]
    proof_line_regions: list[AppLineRegion]
    equations: list[str] | None
    references: list[int]
    used_by: list[int]
    source_resolved_statements_sha256: str | None


@dataclass(slots=True, frozen=True)
class StatementLabelDraft:
    label_kind: str
    normalized_type: str
    normalized_label: str


def build_statement_row_drafts(
    statement_input: StatementIndexInput,
) -> list[StatementRowDraft]:
    if not isinstance(statement_input.app_resolved_statements, AppResolvedStatements):
        raise StatementIndexContractError(
            "StatementIndexInput must include AppResolvedStatements."
        )

    statement_rows = statement_input.app_resolved_statements.statement_rows()
    line_starts = (
        _line_starts(statement_input.ocr_markdown)
        if isinstance(statement_input.ocr_markdown, str)
        else None
    )
    drafts: list[StatementRowDraft] = []
    seen_indexes: set[int] = set()
    for row in statement_rows:
        draft = _build_statement_row_draft(
            statement=row,
            line_starts=line_starts,
            ocr_markdown=statement_input.ocr_markdown,
            source_payload_hash=statement_input.source_payload_hash,
        )
        if draft.statement_index in seen_indexes:
            raise StatementIndexContractError(
                f"Duplicate statement index {draft.statement_index} in "
                "statement row draft input."
            )
        seen_indexes.add(draft.statement_index)
        drafts.append(draft)
    return drafts


def build_statement_label_drafts(
    row_draft: StatementRowDraft,
) -> list[StatementLabelDraft]:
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
    draft_by_index = {draft.statement_index: draft for draft in drafts}
    known_indices = set(draft_by_index)

    linked_drafts = [
        replace(
            draft,
            references=_stored_pointer_indices(
                draft.references,
                field_name="references",
                source_statement_index=draft.statement_index,
            ),
            used_by=[],
        )
        for draft in drafts
    ]
    used_by_by_index: dict[int, list[int]] = {
        draft.statement_index: [] for draft in linked_drafts
    }

    for source in linked_drafts:
        for target_index in _stored_pointer_indices(
            source.references,
            field_name="references",
            source_statement_index=source.statement_index,
        ):
            if target_index not in known_indices:
                raise StatementIndexContractError(
                    "Statement reference points to an unknown statement index "
                    f"source_statement_index={source.statement_index}, "
                    f"target_statement_index={target_index}."
                )
            used_by_by_index[target_index] = ordered_unique_ints(
                [*used_by_by_index.get(target_index, []), source.statement_index]
            )

    return [
        replace(draft, used_by=used_by_by_index.get(draft.statement_index, []))
        for draft in linked_drafts
    ]


def _build_statement_row_draft(
    *,
    statement: AppStatementRow,
    line_starts: list[int] | None,
    ocr_markdown: str | None,
    source_payload_hash: str | None,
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
        proof_markdown_start_offset=proof_markdown_start_offset,
        proof_markdown_end_offset=proof_markdown_end_offset,
        proof_markdown_start_line=proof_markdown_start_line,
        proof_markdown_end_line=proof_markdown_end_line,
        proof_page_start_index=proof_page_start_index,
        proof_page_end_index=proof_page_end_index,
        proof_page_indices=proof_page_indices,
        proof_pdf_regions=proof_pdf_regions,
        proof_line_regions=proof_line_regions,
        equations=list(statement.equations)
        if statement.equations is not None
        else None,
        references=_stored_pointer_indices(
            statement.references,
            field_name="references",
            source_statement_index=statement.statement_index,
        ),
        used_by=[],
        source_resolved_statements_sha256=source_payload_hash,
    )


def _line_starts(markdown_text: str) -> list[int]:
    return [0] + [match.end() for match in re.finditer(r"\n", markdown_text)]


def _line_number_for_offset(line_starts: list[int], offset: int) -> int:
    return bisect_right(line_starts, max(0, offset)) or 1


def _span_line_numbers(
    *,
    line_starts: list[int] | None,
    start: int | None,
    end: int | None,
) -> tuple[int | None, int | None]:
    if line_starts is None or start is None or end is None:
        return None, None
    start_line = _line_number_for_offset(line_starts, start)
    end_line = _line_number_for_offset(line_starts, max(start, end - 1))
    return start_line, end_line


def _offset_and_line_span(
    *,
    start: int | None,
    end: int | None,
    start_line: int | None,
    end_line: int | None,
    end_field: str,
    line_starts: list[int] | None,
    ocr_markdown: str | None,
) -> tuple[int | None, int | None, int | None, int | None]:
    if (start is None) != (end is None):
        missing_field = (
            end_field if start is not None else end_field.replace("_end_", "_start_")
        )
        raise StatementIndexContractError(
            "Statement row draft offset span has mismatched trusted values; "
            f"missing {missing_field}."
        )
    if start is None and end is None:
        return (
            None,
            None,
            start_line,
            end_line,
        )

    assert start is not None and end is not None
    if start < 0 or end < 0 or start > end:
        raise StatementIndexContractError(
            "Statement row draft offset span contains invalid trusted bounds; "
            f"got start={start}, end={end}."
        )
    if ocr_markdown is not None and end > len(ocr_markdown):
        raise StatementIndexContractError(
            f"Statement row draft field {end_field} must be within OCR markdown "
            f"bounds; got {end}, length={len(ocr_markdown)}."
        )
    start_line, end_line = _span_line_numbers(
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


def _stored_pointer_indices(
    value: Sequence[int],
    *,
    field_name: str,
    source_statement_index: int,
) -> list[int]:
    indices: list[int] = []
    for member_index, item in enumerate(value):
        if not isinstance(item, int) or isinstance(item, bool):
            raise StatementIndexContractError(
                f"Statement row draft {field_name}[{member_index}] for "
                f"statement_index={source_statement_index} must be a strict "
                f"integer; got {type(item).__name__}."
            )
        indices.append(item)
    return ordered_unique_ints(indices)
