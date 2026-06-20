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
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.names import statement_display_name_from_parts
from app.statement_index.sanitization import ordered_unique_ints
from doc_processing.latex_utils.references.normalization import (
    normalize_label_canonical,
    normalize_type,
)


@dataclass(slots=True, frozen=True)
class StatementIndexInput:
    app_resolved_statements_json: dict[str, Any]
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
    raw_statements = statement_input.app_resolved_statements_json.get("statements")
    if not isinstance(raw_statements, list):
        raise StatementIndexContractError(
            "StatementIndexInput app_resolved_statements_json must include a "
            "statements list."
        )

    line_starts = (
        _line_starts(statement_input.ocr_markdown)
        if isinstance(statement_input.ocr_markdown, str)
        else None
    )
    drafts: list[StatementRowDraft] = []
    seen_indexes: set[int] = set()
    for member_index, raw_statement in enumerate(raw_statements):
        if not isinstance(raw_statement, dict):
            raise StatementIndexContractError(
                f"Statement member {member_index} must be a dictionary; "
                f"got {type(raw_statement).__name__}."
            )
        draft = _build_statement_row_draft(
            raw_statement=raw_statement,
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
    _validate_supplied_used_by_targets(drafts, known_indices=known_indices)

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
    raw_statement: dict[str, Any],
    line_starts: list[int] | None,
    ocr_markdown: str | None,
    source_payload_hash: str | None,
) -> StatementRowDraft:
    statement_index = _required_int(raw_statement, "index")
    statement_type = _optional_display_string(
        raw_statement,
        "type",
        statement_index=statement_index,
    )
    author_label = _optional_display_string(
        raw_statement,
        "author_label",
        statement_index=statement_index,
    )
    system_number = _optional_display_string(
        raw_statement,
        "system_number",
        statement_index=statement_index,
    )
    if (
        statement_display_name_from_parts(
            statement_type,
            author_label,
            system_number,
        )
        is None
    ):
        raise StatementIndexContractError(
            "Statement row draft payload must include app-visible display metadata."
        )

    (
        markdown_start_offset,
        markdown_end_offset,
        markdown_start_line,
        markdown_end_line,
    ) = _offset_and_line_span(
        raw_statement=raw_statement,
        start_field="markdown_start_offset",
        end_field="markdown_end_offset",
        start_line_field="markdown_start_line",
        end_line_field="markdown_end_line",
        line_starts=line_starts,
        ocr_markdown=ocr_markdown,
    )

    pdf_regions = normalize_pdf_regions_for_app(
        _region_payloads(raw_statement, "pdf_regions"),
        field_name="pdf_regions",
    )
    line_regions = normalize_line_regions_for_app(
        _region_payloads(raw_statement, "line_regions"),
        field_name="line_regions",
    )
    page_indices = page_indices_from_app_regions(pdf_regions, line_regions)
    page_start_index, page_end_index = _page_bounds(page_indices)

    (
        proof_markdown_start_offset,
        proof_markdown_end_offset,
        proof_markdown_start_line,
        proof_markdown_end_line,
    ) = _offset_and_line_span(
        raw_statement=raw_statement,
        start_field="proof_markdown_start_offset",
        end_field="proof_markdown_end_offset",
        start_line_field="proof_markdown_start_line",
        end_line_field="proof_markdown_end_line",
        line_starts=line_starts,
        ocr_markdown=ocr_markdown,
    )
    proof_pdf_regions = normalize_pdf_regions_for_app(
        _region_payloads(raw_statement, "proof_pdf_regions"),
        field_name="proof_pdf_regions",
    )
    proof_line_regions = normalize_line_regions_for_app(
        _region_payloads(raw_statement, "proof_line_regions"),
        field_name="proof_line_regions",
    )
    proof_page_indices = page_indices_from_app_regions(
        proof_pdf_regions, proof_line_regions
    )
    proof_page_start_index, proof_page_end_index = _page_bounds(proof_page_indices)

    return StatementRowDraft(
        statement_index=statement_index,
        statement_type=statement_type,
        author_label=author_label,
        system_number=system_number,
        statement_text=_statement_text(raw_statement),
        proof_text=_optional_string(raw_statement, "proof"),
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
        equations=_optional_list_of_strings(raw_statement, "equations"),
        references=_stored_pointer_indices(
            _optional_pointer_list(raw_statement, "references"),
            field_name="references",
            source_statement_index=statement_index,
        ),
        used_by=_stored_pointer_indices(
            _optional_pointer_list(raw_statement, "used_by"),
            field_name="used_by",
            source_statement_index=statement_index,
        ),
        source_resolved_statements_sha256=source_payload_hash,
    )


def _required_int(raw_statement: dict[str, Any], field_name: str) -> int:
    if field_name not in raw_statement:
        raise StatementIndexContractError(
            f"Statement row draft payload is missing required {field_name}."
        )
    value = raw_statement[field_name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise StatementIndexContractError(
            f"Statement row draft field {field_name} must be a strict integer; "
            f"got {type(value).__name__}."
        )
    return value


def _optional_int(
    raw_statement: dict[str, Any],
    field_name: str,
    *,
    allow_negative: bool = True,
    allow_none: bool = True,
) -> int | None:
    if field_name not in raw_statement:
        return None
    value = raw_statement[field_name]
    if value is None:
        if not allow_none:
            raise StatementIndexContractError(
                f"Statement row draft field {field_name} must be non-null when present."
            )
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise StatementIndexContractError(
            f"Statement row draft field {field_name} must be a strict integer "
            f"when present; got {type(value).__name__}."
        )
    if not allow_negative and value < 0:
        raise StatementIndexContractError(
            f"Statement row draft field {field_name} must be non-negative; got {value}."
        )
    return value


def _optional_display_string(
    raw_statement: dict[str, Any],
    field_name: str,
    *,
    statement_index: int,
) -> str | None:
    if field_name not in raw_statement:
        return None
    value = raw_statement[field_name]
    if value is None:
        return None
    if not isinstance(value, str):
        raise StatementIndexContractError(
            f"Statement row draft display field {field_name} must be a string "
            f"or None for statement_index={statement_index}; "
            f"got {type(value).__name__}."
        )
    return value


def _optional_string(raw_statement: dict[str, Any], field_name: str) -> str | None:
    if field_name not in raw_statement:
        return None
    value = raw_statement[field_name]
    if value is None:
        return None
    if not isinstance(value, str):
        raise StatementIndexContractError(
            f"Statement row draft field {field_name} must be a string when "
            f"present; got {type(value).__name__}."
        )
    return value


def _optional_list_of_strings(
    raw_statement: dict[str, Any],
    field_name: str,
) -> list[str] | None:
    if field_name not in raw_statement:
        return None
    value = raw_statement[field_name]
    if not isinstance(value, list):
        raise StatementIndexContractError(
            f"Statement row draft field {field_name} must be a list when "
            f"present; got {type(value).__name__}."
        )
    result: list[str] = []
    for member_index, item in enumerate(value):
        if not isinstance(item, str):
            raise StatementIndexContractError(
                f"Statement row draft field {field_name}[{member_index}] must "
                f"be a string; got {type(item).__name__}."
            )
        result.append(item)
    return result


def _region_payloads(raw_statement: dict[str, Any], field_name: str) -> list[Any]:
    if field_name not in raw_statement:
        return []
    value = raw_statement[field_name]
    if not isinstance(value, list):
        raise StatementIndexContractError(
            f"Statement region field {field_name} must be a list when present; "
            f"got {type(value).__name__}."
        )
    return value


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
    raw_statement: dict[str, Any],
    start_field: str,
    end_field: str,
    start_line_field: str,
    end_line_field: str,
    line_starts: list[int] | None,
    ocr_markdown: str | None,
) -> tuple[int | None, int | None, int | None, int | None]:
    explicit_start_line = _optional_int(raw_statement, start_line_field)
    explicit_end_line = _optional_int(raw_statement, end_line_field)
    start_present = start_field in raw_statement
    end_present = end_field in raw_statement
    if start_present != end_present:
        missing_field = end_field if start_present else start_field
        raise StatementIndexContractError(
            f"Statement row draft offset span requires both {start_field} and "
            f"{end_field}; missing {missing_field}."
        )
    if not start_present and not end_present:
        return (
            None,
            None,
            explicit_start_line,
            explicit_end_line,
        )
    start = _optional_int(
        raw_statement,
        start_field,
        allow_negative=False,
        allow_none=False,
    )
    end = _optional_int(
        raw_statement,
        end_field,
        allow_negative=False,
        allow_none=False,
    )
    if start is None or end is None:
        raise StatementIndexContractError(
            f"Statement row draft offset span requires both {start_field} and "
            f"{end_field}."
        )
    if start > end:
        raise StatementIndexContractError(
            f"Statement row draft offset span {start_field}/{end_field} must be "
            f"ordered; got start={start}, end={end}."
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


def _statement_text(statement: dict[str, Any]) -> str:
    raw_statement = statement.get("statement")
    if not isinstance(raw_statement, str) or not raw_statement.strip():
        raise StatementIndexContractError(
            "Statement row draft payload statement must be a non-empty string."
        )
    return raw_statement


def _optional_pointer_list(
    raw_statement: dict[str, Any],
    field_name: str,
) -> list[Any]:
    if field_name not in raw_statement:
        return []
    value = raw_statement[field_name]
    if not isinstance(value, list):
        raise StatementIndexContractError(
            f"Statement row draft field {field_name} must be a list when "
            f"present; got {type(value).__name__}."
        )
    return value


def _stored_pointer_indices(
    value: Any,
    *,
    field_name: str,
    source_statement_index: int,
) -> list[int]:
    if not isinstance(value, list):
        raise StatementIndexContractError(
            f"Statement row draft {field_name} for statement_index="
            f"{source_statement_index} must be a list; got {type(value).__name__}."
        )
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


def _validate_supplied_used_by_targets(
    drafts: Sequence[StatementRowDraft],
    *,
    known_indices: set[int],
) -> None:
    for draft in drafts:
        for target_index in draft.used_by:
            if target_index not in known_indices:
                raise StatementIndexContractError(
                    "Statement used_by pointer points to an unknown statement index "
                    f"source_statement_index={draft.statement_index}, "
                    f"target_statement_index={target_index}."
                )
