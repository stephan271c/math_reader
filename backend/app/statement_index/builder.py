from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, replace
import re
from typing import Any

from app.region_geometry import (
    AppLineRegion,
    AppPdfRegion,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    page_indices_from_app_regions,
)
from app.statement_index.names import statement_display_name_from_parts
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)


@dataclass(slots=True, frozen=True)
class StatementIndexInput:
    resolved_statements_json: dict[str, Any]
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
    raw_statements = statement_input.resolved_statements_json.get("statements")
    if not isinstance(raw_statements, list):
        return []

    line_starts = (
        _line_starts(statement_input.ocr_markdown)
        if isinstance(statement_input.ocr_markdown, str)
        else None
    )
    drafts: list[StatementRowDraft] = []
    for fallback_index, raw_statement in enumerate(raw_statements):
        if not isinstance(raw_statement, dict):
            continue
        draft = _build_statement_row_draft(
            raw_statement=raw_statement,
            fallback_index=fallback_index,
            line_starts=line_starts,
            source_payload_hash=statement_input.source_payload_hash,
        )
        if draft is not None:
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
            references=_known_pointer_indices(draft.references, known_indices),
            used_by=[],
        )
        for draft in drafts
    ]
    used_by_by_index: dict[int, list[int]] = {
        draft.statement_index: [] for draft in linked_drafts
    }

    for source in linked_drafts:
        for target_index in _stored_pointer_indices(source.references):
            if target_index not in known_indices:
                continue
            used_by_by_index[target_index] = _dedupe_ints(
                [*used_by_by_index.get(target_index, []), source.statement_index]
            )

    return [
        replace(draft, used_by=used_by_by_index.get(draft.statement_index, []))
        for draft in linked_drafts
    ]


def _build_statement_row_draft(
    *,
    raw_statement: dict[str, Any],
    fallback_index: int,
    line_starts: list[int] | None,
    source_payload_hash: str | None,
) -> StatementRowDraft | None:
    statement_type = _str_or_none(raw_statement.get("type"))
    author_label = _str_or_none(raw_statement.get("author_label"))
    system_number = _str_or_none(raw_statement.get("system_number"))
    if (
        statement_display_name_from_parts(
            statement_type,
            author_label,
            system_number,
        )
        is None
    ):
        return None

    document_offsets = raw_statement.get("document_offsets")
    proof_document_offsets = raw_statement.get("proof_document_offsets")
    statement_index = _int_or_none(raw_statement.get("index"))
    markdown_start_offset = (
        _int_or_none(raw_statement.get("markdown_start_offset"))
        if "markdown_start_offset" in raw_statement
        else _offset_value(document_offsets, "start")
    )
    markdown_end_offset = (
        _int_or_none(raw_statement.get("markdown_end_offset"))
        if "markdown_end_offset" in raw_statement
        else _offset_value(document_offsets, "end")
    )
    markdown_start_line, markdown_end_line = _span_line_numbers(
        line_starts=line_starts,
        start=markdown_start_offset,
        end=markdown_end_offset,
    )
    if markdown_start_line is None:
        markdown_start_line = _int_or_none(raw_statement.get("markdown_start_line"))
    if markdown_end_line is None:
        markdown_end_line = _int_or_none(raw_statement.get("markdown_end_line"))

    pdf_regions = normalize_pdf_regions_for_app(
        _list_of_dicts(
            raw_statement.get("pdf_regions")
            if "pdf_regions" in raw_statement
            else raw_statement.get("highlight_regions")
        )
    )
    line_regions = normalize_line_regions_for_app(
        _list_of_dicts(raw_statement.get("line_regions"))
    )
    page_indices = page_indices_from_app_regions(pdf_regions, line_regions)
    page_start_index, page_end_index = _page_bounds(page_indices)

    proof_markdown_start_offset = (
        _int_or_none(raw_statement.get("proof_markdown_start_offset"))
        if "proof_markdown_start_offset" in raw_statement
        else _offset_value(proof_document_offsets, "start")
    )
    proof_markdown_end_offset = (
        _int_or_none(raw_statement.get("proof_markdown_end_offset"))
        if "proof_markdown_end_offset" in raw_statement
        else _offset_value(proof_document_offsets, "end")
    )
    proof_markdown_start_line, proof_markdown_end_line = _span_line_numbers(
        line_starts=line_starts,
        start=proof_markdown_start_offset,
        end=proof_markdown_end_offset,
    )
    if proof_markdown_start_line is None:
        proof_markdown_start_line = _int_or_none(
            raw_statement.get("proof_markdown_start_line")
        )
    if proof_markdown_end_line is None:
        proof_markdown_end_line = _int_or_none(
            raw_statement.get("proof_markdown_end_line")
        )
    proof_pdf_regions = normalize_pdf_regions_for_app(
        _list_of_dicts(
            raw_statement.get("proof_pdf_regions")
            if "proof_pdf_regions" in raw_statement
            else raw_statement.get("proof_highlight_regions")
        )
    )
    proof_line_regions = normalize_line_regions_for_app(
        _list_of_dicts(raw_statement.get("proof_line_regions"))
    )
    proof_page_indices = page_indices_from_app_regions(
        proof_pdf_regions, proof_line_regions
    )
    proof_page_start_index, proof_page_end_index = _page_bounds(proof_page_indices)

    return StatementRowDraft(
        statement_index=statement_index
        if statement_index is not None
        else fallback_index,
        statement_type=statement_type,
        author_label=author_label,
        system_number=system_number,
        statement_text=_statement_text(raw_statement),
        proof_text=_str_or_none(raw_statement.get("proof")),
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
        equations=_list_of_strings_or_none(raw_statement.get("equations")),
        references=_reference_pointer_indices(raw_statement.get("references")),
        used_by=[],
        source_resolved_statements_sha256=source_payload_hash,
    )


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) else None


def _strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _str_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _list_of_strings_or_none(value: Any) -> list[str] | None:
    if not isinstance(value, list):
        return None
    return [item for item in value if isinstance(item, str)]


def _list_of_dicts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _offset_value(payload: Any, field_name: str) -> int | None:
    if not isinstance(payload, dict):
        return None
    return _int_or_none(payload.get(field_name))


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


def _page_bounds(page_indices: list[int]) -> tuple[int | None, int | None]:
    return (
        page_indices[0] if page_indices else None,
        page_indices[-1] if page_indices else None,
    )


def _statement_text(statement: dict[str, Any]) -> str:
    raw_statement = statement.get("statement")
    if isinstance(raw_statement, str):
        return raw_statement
    content = statement.get("content")
    return content if isinstance(content, str) else ""


def _reference_pointer_indices(raw_references: Any) -> list[int]:
    if not isinstance(raw_references, list):
        return []
    indices: list[int] = []
    for reference in raw_references:
        direct_index = _strict_int_or_none(reference)
        if direct_index is not None:
            indices.append(direct_index)
            continue
        if not isinstance(reference, dict):
            continue
        resolved_index = _strict_int_or_none(reference.get("resolved_index"))
        if resolved_index is not None:
            indices.append(resolved_index)
    return _dedupe_ints(indices)


def _stored_pointer_indices(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    return _dedupe_ints(
        [item for item in value if _strict_int_or_none(item) is not None]
    )


def _known_pointer_indices(value: Any, known_indices: set[int]) -> list[int]:
    return [
        pointer_index
        for pointer_index in _stored_pointer_indices(value)
        if pointer_index in known_indices
    ]


def _dedupe_ints(values: list[int]) -> list[int]:
    output: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output
