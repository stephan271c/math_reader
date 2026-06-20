from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, cast

from app.db.sanitization import strip_nul_chars
from app.region_geometry import (
    AppLineRegion,
    AppPdfRegion,
    BBox2D,
    line_regions_to_payload,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    pdf_regions_to_payload,
)
from app.statement_index.contracts import StatementIndexContractError
from app.statement_index.names import statement_display_name_from_parts


APP_STATEMENT_FIELDS = frozenset(
    {
        "index",
        "type",
        "author_label",
        "system_number",
        "statement",
        "proof",
        "markdown_start_offset",
        "markdown_end_offset",
        "markdown_start_line",
        "markdown_end_line",
        "page_start_index",
        "page_end_index",
        "page_indices",
        "pdf_regions",
        "line_regions",
        "proof_markdown_start_offset",
        "proof_markdown_end_offset",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
        "proof_page_start_index",
        "proof_page_end_index",
        "proof_page_indices",
        "proof_pdf_regions",
        "proof_line_regions",
        "equations",
        "references",
    }
)


@dataclass(frozen=True, slots=True)
class AppStatementRow:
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
    page_indices: tuple[int, ...]
    pdf_regions: tuple[AppPdfRegion, ...]
    line_regions: tuple[AppLineRegion, ...]
    proof_markdown_start_offset: int | None
    proof_markdown_end_offset: int | None
    proof_markdown_start_line: int | None
    proof_markdown_end_line: int | None
    proof_page_start_index: int | None
    proof_page_end_index: int | None
    proof_page_indices: tuple[int, ...]
    proof_pdf_regions: tuple[AppPdfRegion, ...]
    proof_line_regions: tuple[AppLineRegion, ...]
    equations: tuple[str, ...] | None
    references: tuple[int, ...]


def strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def ordered_unique_ints(values: Iterable[int]) -> list[int]:
    output: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        output.append(value)
    return output


def _reference_pointer_indices(raw_references: Any) -> list[int]:
    if not isinstance(raw_references, list):
        raise StatementIndexContractError(
            f"Statement references must be a list when present; "
            f"got {type(raw_references).__name__}."
        )
    indices: list[int] = []
    for member_index, reference in enumerate(raw_references):
        direct_index = strict_int_or_none(reference)
        if direct_index is not None:
            indices.append(direct_index)
            continue
        if not isinstance(reference, dict):
            raise StatementIndexContractError(
                f"Statement references[{member_index}] must be a strict integer "
                f"or pointer dictionary; got {type(reference).__name__}."
            )
        if "resolved_index" not in reference:
            raise StatementIndexContractError(
                f"Statement references[{member_index}] pointer dictionary must "
                "contain resolved_index."
            )
        resolved_index = reference["resolved_index"]
        if strict_int_or_none(resolved_index) is None:
            raise StatementIndexContractError(
                f"Statement references[{member_index}].resolved_index must be a "
                f"strict integer; got {type(resolved_index).__name__}."
            )
        indices.append(resolved_index)
    return ordered_unique_ints(indices)


def _project_region_payloads(statement: dict[str, Any]) -> None:
    if "pdf_regions" in statement:
        statement["pdf_regions"] = pdf_regions_to_payload(
            normalize_pdf_regions_for_app(
                statement["pdf_regions"],
                field_name="pdf_regions",
            )
        )
    if "line_regions" in statement:
        statement["line_regions"] = line_regions_to_payload(
            normalize_line_regions_for_app(
                statement["line_regions"],
                field_name="line_regions",
            )
        )
    if "proof_pdf_regions" in statement:
        statement["proof_pdf_regions"] = pdf_regions_to_payload(
            normalize_pdf_regions_for_app(
                statement["proof_pdf_regions"],
                field_name="proof_pdf_regions",
            )
        )
    if "proof_line_regions" in statement:
        statement["proof_line_regions"] = line_regions_to_payload(
            normalize_line_regions_for_app(
                statement["proof_line_regions"],
                field_name="proof_line_regions",
            )
        )


def _required_statement_index(
    statement: dict[str, Any],
    *,
    statement_member_index: int,
) -> int:
    if "index" not in statement:
        raise StatementIndexContractError(
            f"Statement member {statement_member_index} is missing required index."
        )
    value = statement["index"]
    if strict_int_or_none(value) is None:
        raise StatementIndexContractError(
            f"Statement member {statement_member_index} index must be a strict "
            f"integer; got {type(value).__name__}."
        )
    return value


def _validate_display_metadata(
    statement: dict[str, Any],
    *,
    statement_index: int,
) -> None:
    for field_name in ("type", "author_label", "system_number"):
        value = statement.get(field_name)
        if value is not None and not isinstance(value, str):
            raise StatementIndexContractError(
                f"Statement payload display field {field_name} must be a string "
                f"or None for statement_index={statement_index}; "
                f"got {type(value).__name__}."
            )
    statement_type = statement.get("type")
    author_label = statement.get("author_label")
    system_number = statement.get("system_number")
    if (
        statement_display_name_from_parts(
            statement_type,
            author_label,
            system_number,
        )
        is None
    ):
        raise StatementIndexContractError(
            "Statement payload must include app-visible display metadata "
            f"for statement_index={statement_index}."
        )


def _validate_statement_text(
    statement: dict[str, Any],
    *,
    statement_index: int,
) -> None:
    if "statement" not in statement:
        raise StatementIndexContractError(
            f"Statement payload is missing required statement text for "
            f"statement_index={statement_index}."
        )
    value = statement["statement"]
    if not isinstance(value, str) or not value.strip():
        raise StatementIndexContractError(
            "Statement payload statement must be a non-empty string for "
            f"statement_index={statement_index}; got {type(value).__name__}."
        )


def _validate_optional_string_field(
    statement: dict[str, Any],
    field_name: str,
    *,
    statement_index: int,
) -> None:
    value = statement.get(field_name)
    if value is not None and not isinstance(value, str):
        raise StatementIndexContractError(
            f"Statement payload field {field_name} must be a string or None "
            f"for statement_index={statement_index}; got {type(value).__name__}."
        )


def _validate_optional_string_list_field(
    statement: dict[str, Any],
    field_name: str,
    *,
    statement_index: int,
) -> None:
    if field_name not in statement:
        return
    value = statement[field_name]
    if not isinstance(value, list):
        raise StatementIndexContractError(
            f"Statement payload field {field_name} must be a list when present "
            f"for statement_index={statement_index}; got {type(value).__name__}."
        )
    for member_index, item in enumerate(value):
        if not isinstance(item, str):
            raise StatementIndexContractError(
                f"Statement payload field {field_name}[{member_index}] must be "
                f"a string for statement_index={statement_index}; "
                f"got {type(item).__name__}."
            )


def _optional_int_field(
    statement: dict[str, Any],
    field_name: str,
    *,
    statement_index: int,
    allow_negative: bool = True,
    allow_none: bool = True,
) -> int | None:
    if field_name not in statement:
        return None
    value = statement[field_name]
    if value is None:
        if not allow_none:
            raise StatementIndexContractError(
                f"Statement payload offset span requires non-null {field_name} "
                f"for statement_index={statement_index}."
            )
        return None
    if strict_int_or_none(value) is None:
        raise StatementIndexContractError(
            f"Statement payload field {field_name} must be a strict integer "
            f"or None for statement_index={statement_index}; "
            f"got {type(value).__name__}."
        )
    if not allow_negative and value < 0:
        raise StatementIndexContractError(
            f"Statement payload field {field_name} must be non-negative "
            f"for statement_index={statement_index}; got {value}."
        )
    return value


def _optional_int_list_field(
    statement: dict[str, Any],
    field_name: str,
    *,
    statement_index: int,
) -> list[int]:
    if field_name not in statement or statement[field_name] is None:
        return []
    value = statement[field_name]
    if not isinstance(value, list):
        raise StatementIndexContractError(
            f"Statement payload field {field_name} must be a list when present "
            f"for statement_index={statement_index}; got {type(value).__name__}."
        )
    output: list[int] = []
    for member_index, item in enumerate(value):
        if strict_int_or_none(item) is None:
            raise StatementIndexContractError(
                f"Statement payload field {field_name}[{member_index}] must be "
                f"a strict integer for statement_index={statement_index}; "
                f"got {type(item).__name__}."
            )
        if item < 0:
            raise StatementIndexContractError(
                f"Statement payload field {field_name}[{member_index}] must be "
                f"non-negative for statement_index={statement_index}; got {item}."
            )
        output.append(item)
    return ordered_unique_ints(output)


def _validate_offset_span(
    statement: dict[str, Any],
    *,
    statement_index: int,
    start_field: str,
    end_field: str,
) -> None:
    start_present = start_field in statement
    end_present = end_field in statement
    if start_present != end_present:
        missing_field = end_field if start_present else start_field
        raise StatementIndexContractError(
            f"Statement payload offset span requires both {start_field} and "
            f"{end_field} for statement_index={statement_index}; "
            f"missing {missing_field}."
        )
    if not start_present and not end_present:
        return
    start = _optional_int_field(
        statement,
        start_field,
        statement_index=statement_index,
        allow_negative=False,
        allow_none=False,
    )
    end = _optional_int_field(
        statement,
        end_field,
        statement_index=statement_index,
        allow_negative=False,
        allow_none=False,
    )
    if start is None or end is None:
        raise StatementIndexContractError(
            f"Statement payload offset span requires non-null {start_field} and "
            f"{end_field} for statement_index={statement_index}."
        )
    if start > end:
        raise StatementIndexContractError(
            f"Statement payload offset span {start_field}/{end_field} must be "
            f"ordered for statement_index={statement_index}; "
            f"got start={start}, end={end}."
        )


def _validate_location_fields(
    statement: dict[str, Any],
    *,
    statement_index: int,
) -> None:
    for field_name in (
        "markdown_start_line",
        "markdown_end_line",
        "page_start_index",
        "page_end_index",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
        "proof_page_start_index",
        "proof_page_end_index",
    ):
        _optional_int_field(
            statement,
            field_name,
            statement_index=statement_index,
        )
    _validate_offset_span(
        statement,
        statement_index=statement_index,
        start_field="markdown_start_offset",
        end_field="markdown_end_offset",
    )
    _validate_offset_span(
        statement,
        statement_index=statement_index,
        start_field="proof_markdown_start_offset",
        end_field="proof_markdown_end_offset",
    )


def _validate_preserved_fields(
    statement: dict[str, Any],
    *,
    statement_index: int,
) -> None:
    _validate_optional_string_field(
        statement,
        "proof",
        statement_index=statement_index,
    )
    _validate_optional_string_list_field(
        statement,
        "equations",
        statement_index=statement_index,
    )
    for field_name in ("page_indices", "proof_page_indices"):
        if field_name in statement:
            statement[field_name] = _optional_int_list_field(
                statement,
                field_name,
                statement_index=statement_index,
            )


def _sanitize_statement(
    statement: dict[str, Any],
    *,
    statement_member_index: int,
) -> dict[str, Any]:
    sanitized_statement = {
        key: value for key, value in statement.items() if key in APP_STATEMENT_FIELDS
    }
    statement_index = _required_statement_index(
        sanitized_statement,
        statement_member_index=statement_member_index,
    )
    _validate_display_metadata(sanitized_statement, statement_index=statement_index)
    _validate_statement_text(sanitized_statement, statement_index=statement_index)
    _validate_location_fields(sanitized_statement, statement_index=statement_index)
    _validate_preserved_fields(sanitized_statement, statement_index=statement_index)
    _project_region_payloads(sanitized_statement)
    if "references" in sanitized_statement:
        sanitized_statement["references"] = _reference_pointer_indices(
            sanitized_statement["references"]
        )
    return sanitized_statement


def _sanitize_resolved_statements_for_app(payload: Any) -> dict[str, Any]:
    sanitized = strip_nul_chars(payload)
    if not isinstance(sanitized, dict):
        raise StatementIndexContractError(
            "Resolved statements JSON must be a dictionary."
        )

    payload_dict = cast(dict[str, Any], sanitized)
    if "statements" not in payload_dict:
        raise StatementIndexContractError(
            "Resolved statements JSON must include a statements list."
        )
    statements = payload_dict["statements"]
    if not isinstance(statements, list):
        raise StatementIndexContractError(
            f"Resolved statements JSON statements must be a list; "
            f"got {type(statements).__name__}."
        )

    sanitized_statements: list[dict[str, Any]] = []
    seen_indexes: set[int] = set()
    for member_index, statement in enumerate(statements):
        if not isinstance(statement, dict):
            raise StatementIndexContractError(
                f"Statement member {member_index} must be a dictionary; "
                f"got {type(statement).__name__}."
            )
        sanitized_statement = _sanitize_statement(
            statement,
            statement_member_index=member_index,
        )
        statement_index = cast(int, sanitized_statement["index"])
        if statement_index in seen_indexes:
            raise StatementIndexContractError(
                f"Duplicate statement index {statement_index} in resolved payload."
            )
        seen_indexes.add(statement_index)
        sanitized_statements.append(sanitized_statement)

    return {"statements": sanitized_statements}


def _frozen_json(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType(
            {key: _frozen_json(item) for key, item in value.items()}
        )
    if isinstance(value, list):
        return tuple(_frozen_json(item) for item in value)
    return value


def _mutable_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _mutable_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_mutable_json(item) for item in value]
    return deepcopy(value)


def _bbox_from_projected_payload(value: list[float]) -> BBox2D:
    return (
        float(value[0]),
        float(value[1]),
        float(value[2]),
        float(value[3]),
    )


def _pdf_region_rows_from_projected_payload(
    value: list[dict[str, Any]],
) -> tuple[AppPdfRegion, ...]:
    return tuple(
        AppPdfRegion(
            page_index=cast(int, item["page_index"]),
            bbox_2d=_bbox_from_projected_payload(cast(list[float], item["bbox_2d"])),
        )
        for item in value
    )


def _line_region_rows_from_projected_payload(
    value: list[dict[str, Any]],
) -> tuple[AppLineRegion, ...]:
    rows: list[AppLineRegion] = []
    for item in value:
        bbox = item.get("bbox_2d")
        rows.append(
            AppLineRegion(
                page_index=cast(int, item["page_index"]),
                bbox_2d=(
                    _bbox_from_projected_payload(cast(list[float], bbox))
                    if bbox is not None
                    else None
                ),
                global_line_index=cast(int | None, item.get("global_line_index")),
                block_index=cast(int | None, item.get("block_index")),
                line_index=cast(int | None, item.get("line_index")),
            )
        )
    return tuple(rows)


def _app_statement_row_from_payload(statement: dict[str, Any]) -> AppStatementRow:
    return AppStatementRow(
        statement_index=cast(int, statement["index"]),
        statement_type=cast(str | None, statement.get("type")),
        author_label=cast(str | None, statement.get("author_label")),
        system_number=cast(str | None, statement.get("system_number")),
        statement_text=cast(str, statement["statement"]),
        proof_text=cast(str | None, statement.get("proof")),
        markdown_start_offset=cast(int | None, statement.get("markdown_start_offset")),
        markdown_end_offset=cast(int | None, statement.get("markdown_end_offset")),
        markdown_start_line=cast(int | None, statement.get("markdown_start_line")),
        markdown_end_line=cast(int | None, statement.get("markdown_end_line")),
        page_start_index=cast(int | None, statement.get("page_start_index")),
        page_end_index=cast(int | None, statement.get("page_end_index")),
        page_indices=tuple(cast(list[int], statement.get("page_indices", []))),
        pdf_regions=_pdf_region_rows_from_projected_payload(
            cast(list[dict[str, Any]], statement.get("pdf_regions", []))
        ),
        line_regions=_line_region_rows_from_projected_payload(
            cast(list[dict[str, Any]], statement.get("line_regions", []))
        ),
        proof_markdown_start_offset=cast(
            int | None, statement.get("proof_markdown_start_offset")
        ),
        proof_markdown_end_offset=cast(
            int | None, statement.get("proof_markdown_end_offset")
        ),
        proof_markdown_start_line=cast(
            int | None, statement.get("proof_markdown_start_line")
        ),
        proof_markdown_end_line=cast(
            int | None, statement.get("proof_markdown_end_line")
        ),
        proof_page_start_index=cast(
            int | None, statement.get("proof_page_start_index")
        ),
        proof_page_end_index=cast(int | None, statement.get("proof_page_end_index")),
        proof_page_indices=tuple(
            cast(list[int], statement.get("proof_page_indices", []))
        ),
        proof_pdf_regions=_pdf_region_rows_from_projected_payload(
            cast(list[dict[str, Any]], statement.get("proof_pdf_regions", []))
        ),
        proof_line_regions=_line_region_rows_from_projected_payload(
            cast(list[dict[str, Any]], statement.get("proof_line_regions", []))
        ),
        equations=(
            tuple(cast(list[str], statement["equations"]))
            if "equations" in statement
            else None
        ),
        references=tuple(cast(list[int], statement.get("references", []))),
    )


@dataclass(frozen=True, slots=True, init=False)
class AppResolvedStatements:
    _payload: Mapping[str, Any]
    _statement_rows: tuple[AppStatementRow, ...]

    def __init__(self, *, _payload: dict[str, Any], _trusted: bool = False) -> None:
        if not _trusted:
            raise TypeError(
                "Use AppResolvedStatements.from_pipeline_payload to create app "
                "resolved statement payloads."
            )
        if not isinstance(_payload, dict):
            raise TypeError("AppResolvedStatements payload must be a dictionary.")
        payload = deepcopy(_payload)
        statements = payload.get("statements", [])
        if not isinstance(statements, list):
            raise TypeError("AppResolvedStatements payload statements must be a list.")
        rows = tuple(
            _app_statement_row_from_payload(cast(dict[str, Any], statement))
            for statement in statements
            if isinstance(statement, dict)
        )
        if len(rows) != len(statements):
            raise TypeError("AppResolvedStatements statements must be dictionaries.")
        object.__setattr__(
            self, "_payload", cast(Mapping[str, Any], _frozen_json(payload))
        )
        object.__setattr__(self, "_statement_rows", rows)

    @classmethod
    def from_pipeline_payload(cls, raw_payload: Any) -> AppResolvedStatements:
        return cls(
            _payload=_sanitize_resolved_statements_for_app(raw_payload),
            _trusted=True,
        )

    def as_dict(self) -> dict[str, Any]:
        return cast(dict[str, Any], _mutable_json(self._payload))

    def statement_rows(self) -> tuple[AppStatementRow, ...]:
        return self._statement_rows
