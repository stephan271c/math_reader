"""Validate app-owned selection metadata persisted with chat messages.

The selection shape is narrower than the live selection API response and keeps
only the context needed for replay, rendering, and message metadata.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any, Final, NotRequired, TypedDict, cast

from pydantic import ValidationError

from app.chat.context.metadata_coercion import (
    is_strict_int,
    number_from_metadata,
    strict_int_list_from_metadata,
    string_list_from_metadata,
)
from app.documents.schemas import SelectionOffsetRange as SelectionOffsetRangeModel
from app.selection.sentence_indices import validate_sentence_index_list
from app.selection.debug_metrics import (
    SelectionDebugMetrics,
    sanitize_selection_debug_metrics,
)
from app.selection.geometry import StrictSelectionRect
from app.statement_index.types import MARKDOWN_LOCATION_KEYS

_SELECTION_EXPANSION_KEYS = frozenset(
    (
        "original_offsets",
        "expanded_offsets",
        "threshold",
        "expanded_statement_indices",
        "expanded_statement_names",
    )
)

# A normal excerpt is small, but a user may intentionally attach context from
# several documents. These limits keep the generated prompt bounded without
# constraining ordinary multi-document use.
MAX_SELECTION_COUNT: Final = 32
MAX_SELECTION_TEXT_CHARS: Final = 50_000
MAX_SELECTION_PAGES_BODY_CHARS: Final = 500
MAX_SELECTION_STATEMENTS_BODY_CHARS: Final = 2_000


class RectInput(TypedDict):
    x0: float
    y0: float
    x1: float
    y1: float


class SelectionPageInput(TypedDict):
    """Persisted selection geometry grouped by zero-based PDF page index."""

    page_index: int
    rects: list[RectInput]


class SelectionOffsetRange(TypedDict):
    """Half-open markdown source span; both endpoints are present or both null."""

    start: int | None
    end: int | None


class SelectionMarkdownLocationInput(TypedDict):
    """One-indexed markdown lines plus zero-based source offsets."""

    start_line: int | None
    end_line: int | None
    start_offset: int | None
    end_offset: int | None


class SelectionStatementInput(TypedDict):
    statement_index: int
    name: str
    statement_type: NotRequired[str | None]
    author_label: NotRequired[str | None]
    system_number: NotRequired[str | None]
    labels: NotRequired[list[dict[str, Any]]]
    references: NotRequired[list[int]]
    used_by: NotRequired[list[int]]
    reference_names: NotRequired[list[str]]
    used_by_names: NotRequired[list[str]]
    matched_parts: NotRequired[list[str]]
    coverage: NotRequired[float | None]
    markdown_location: NotRequired[SelectionMarkdownLocationInput]
    proof_markdown_location: NotRequired[SelectionMarkdownLocationInput]


class SelectionExpansionInput(TypedDict):
    original_offsets: SelectionOffsetRange
    expanded_offsets: SelectionOffsetRange
    threshold: float
    expanded_statement_indices: list[int]
    expanded_statement_names: NotRequired[list[str]]


# SelectionInput is the app-owned persisted chat subset of
# documents.schemas.ResolvedSelectionResponse. Persisted metadata enters the app
# as untrusted JSON, so selection_input_from_metadata is the single boundary that
# validates and normalizes this subset before rendering, regeneration, edit, or replay.
class SelectionInput(TypedDict):
    document_id: str
    document_title: NotRequired[str | None]
    pages: list[SelectionPageInput]
    text: str
    raw_pdf_text: NotRequired[str | None]
    source_offsets: NotRequired[SelectionOffsetRange | None]
    sentence_indices: NotRequired[list[int] | None]
    statements: NotRequired[list[SelectionStatementInput]]
    selection_expansion: NotRequired[SelectionExpansionInput | None]
    debug_metrics: NotRequired[SelectionDebugMetrics | None]


type SelectionInputs = list[SelectionInput]


def selections_without_debug_metrics(selections: SelectionInputs) -> SelectionInputs:
    """Return the canonical persisted/model-visible collection shape."""

    clean_selections: list[dict[str, Any]] = []
    for selection in selections:
        clean = dict(selection)
        clean.pop("debug_metrics", None)
        clean_selections.append(clean)
    return cast(SelectionInputs, clean_selections)


def validate_selection_collection_limits(selection_texts: Sequence[str]) -> None:
    """Reject oversized ordered selection collections without truncating them."""

    if len(selection_texts) > MAX_SELECTION_COUNT:
        raise ValueError(f"selections must contain at most {MAX_SELECTION_COUNT} items")
    if any(len(text) > MAX_SELECTION_TEXT_CHARS for text in selection_texts):
        raise ValueError(
            "each selection text must contain at most "
            f"{MAX_SELECTION_TEXT_CHARS} characters"
        )


def selection_inputs_from_metadata(
    value: object,
    *,
    require_non_empty: bool = False,
) -> SelectionInputs | None:
    """Validate an untrusted ordered collection without accepting partial data."""

    if not isinstance(value, list) or (require_non_empty and not value):
        return None
    selections: SelectionInputs = []
    for raw_selection in value:
        selection = selection_input_from_metadata(raw_selection)
        if selection is None:
            return None
        selections.append(selection)
    try:
        validate_selection_collection_limits(
            [selection["text"] for selection in selections]
        )
    except ValueError:
        return None
    return selections_without_debug_metrics(selections)


def selection_input_from_metadata(value: object) -> SelectionInput | None:
    """Validate untrusted persisted selection JSON into the app-owned subset."""
    if not isinstance(value, Mapping):
        return None

    document_id = value.get("document_id")
    text = value.get("text")
    pages = value.get("pages")
    if not isinstance(document_id, str) or not document_id.strip():
        return None
    if not isinstance(text, str) or not text.strip():
        return None
    if not isinstance(pages, list) or not pages:
        return None

    clean: dict[str, Any] = {
        "document_id": document_id,
        "pages": [],
        "text": text,
    }
    for raw_page in pages:
        page = _selection_page_from_metadata(raw_page)
        if page is None:
            return None
        clean["pages"].append(page)

    for key in ("document_title", "raw_pdf_text"):
        if key not in value:
            continue
        optional_text = value.get(key)
        if optional_text is not None and not isinstance(optional_text, str):
            return None
        clean[key] = optional_text

    if "source_offsets" in value:
        source_offsets = _strict_selection_offset_range_from_metadata(
            value.get("source_offsets")
        )
        if source_offsets is None and value.get("source_offsets") is not None:
            return None
        clean["source_offsets"] = source_offsets

    if "sentence_indices" in value:
        sentence_indices = value.get("sentence_indices")
        if sentence_indices is None:
            clean["sentence_indices"] = None
        else:
            indices = _non_negative_strict_int_list_from_metadata(sentence_indices)
            if indices is None:
                return None
            clean["sentence_indices"] = indices

    if "statements" in value:
        statements = _selection_statements_from_metadata(value.get("statements"))
        if statements is None:
            return None
        clean["statements"] = statements

    if "selection_expansion" in value:
        expansion = _selection_expansion_from_metadata(value.get("selection_expansion"))
        if expansion is None and value.get("selection_expansion") is not None:
            return None
        clean["selection_expansion"] = expansion

    if "debug_metrics" in value:
        debug_metrics = value.get("debug_metrics")
        if debug_metrics is None:
            clean["debug_metrics"] = None
        else:
            # Debug metrics are best-effort telemetry. Invalid metric fields are
            # sanitized or dropped here, then logged and stripped from persisted
            # human-message selection metadata by app.chat.runs.message_metadata.
            sanitized_metrics = sanitize_selection_debug_metrics(debug_metrics)
            if sanitized_metrics is not None:
                clean["debug_metrics"] = sanitized_metrics

    return cast(SelectionInput, clean)


def _selection_page_from_metadata(value: object) -> SelectionPageInput | None:
    if not isinstance(value, Mapping):
        return None
    page_index = value.get("page_index")
    rects = value.get("rects")
    if (
        not is_strict_int(page_index)
        or page_index < 0
        or not isinstance(rects, list)
        or not rects
    ):
        return None
    clean_rects: list[RectInput] = []
    for raw_rect in rects:
        rect = _rect_from_metadata(raw_rect)
        if rect is None:
            return None
        clean_rects.append(rect)
    return {"page_index": page_index, "rects": clean_rects}


def _rect_from_metadata(value: object) -> RectInput | None:
    try:
        rect = StrictSelectionRect.model_validate(value)
    except ValidationError:
        return None
    return cast(RectInput, rect.model_dump(mode="json"))


def _selection_statements_from_metadata(
    value: object,
) -> list[SelectionStatementInput] | None:
    if not isinstance(value, list):
        return None
    statements: list[SelectionStatementInput] = []
    for raw_statement in value:
        statement = _selection_statement_from_metadata(raw_statement)
        if statement is None:
            return None
        statements.append(statement)
    return statements


def _selection_statement_from_metadata(
    value: object,
) -> SelectionStatementInput | None:
    if not isinstance(value, Mapping):
        return None
    statement_index = value.get("statement_index")
    name = value.get("name")
    if not is_strict_int(statement_index) or not isinstance(name, str):
        return None
    statement: dict[str, Any] = {
        "statement_index": statement_index,
        "name": name,
    }
    for key in ("statement_type", "author_label", "system_number"):
        if key in value:
            candidate = value.get(key)
            if candidate is not None and not isinstance(candidate, str):
                return None
            statement[key] = candidate
    if "labels" in value:
        labels = value.get("labels")
        if not isinstance(labels, list) or not all(
            isinstance(label, Mapping) for label in labels
        ):
            return None
        statement["labels"] = [dict(label) for label in labels]
    for key in ("references", "used_by"):
        if key in value:
            indices = strict_int_list_from_metadata(value.get(key))
            if indices is None:
                return None
            statement[key] = indices
    for key in ("reference_names", "used_by_names", "matched_parts"):
        if key in value:
            strings = string_list_from_metadata(value.get(key))
            if strings is None:
                return None
            statement[key] = strings
    if "coverage" in value:
        coverage = value.get("coverage")
        if coverage is not None:
            coverage = number_from_metadata(coverage)
            if coverage is None:
                return None
        statement["coverage"] = coverage
    for key in ("markdown_location", "proof_markdown_location"):
        if key in value:
            location = _selection_markdown_location_from_metadata(value.get(key))
            if location is None:
                return None
            statement[key] = location
    return cast(SelectionStatementInput, statement)


def _selection_markdown_location_from_metadata(
    value: object,
) -> SelectionMarkdownLocationInput | None:
    if not isinstance(value, Mapping):
        return None
    location: dict[str, int | None] = {}
    for key in MARKDOWN_LOCATION_KEYS:
        if key not in value:
            return None
        candidate = value.get(key)
        if candidate is not None and not is_strict_int(candidate):
            return None
        location[key] = candidate
    return cast(SelectionMarkdownLocationInput, location)


def _selection_expansion_from_metadata(
    value: object,
) -> SelectionExpansionInput | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        return None
    if not frozenset(value).issubset(_SELECTION_EXPANSION_KEYS):
        return None
    original_offsets = _strict_selection_offset_range_from_metadata(
        value.get("original_offsets")
    )
    expanded_offsets = _strict_selection_offset_range_from_metadata(
        value.get("expanded_offsets")
    )
    threshold = _finite_number_from_metadata(value.get("threshold"))
    expanded_indices = _non_negative_strict_int_list_from_metadata(
        value.get("expanded_statement_indices")
    )
    if (
        original_offsets is None
        or expanded_offsets is None
        or threshold is None
        or expanded_indices is None
    ):
        return None
    expansion: dict[str, Any] = {
        "original_offsets": original_offsets,
        "expanded_offsets": expanded_offsets,
        "threshold": threshold,
        "expanded_statement_indices": expanded_indices,
    }
    if "expanded_statement_names" in value:
        names = string_list_from_metadata(value.get("expanded_statement_names"))
        if names is None:
            return None
        expansion["expanded_statement_names"] = names
    return cast(SelectionExpansionInput, expansion)


def _strict_selection_offset_range_from_metadata(
    value: object,
) -> SelectionOffsetRange | None:
    if value is None:
        return None
    # Reuse the API model so persisted selections keep the same half-open source
    # offset contract as fresh selection-resolution results.
    try:
        offsets = SelectionOffsetRangeModel.model_validate(value)
    except ValidationError:
        return None
    return cast(SelectionOffsetRange, offsets.model_dump(mode="json"))


def _finite_number_from_metadata(value: object) -> float | None:
    number = number_from_metadata(value)
    if number is None or not math.isfinite(number):
        return None
    return number


def _non_negative_strict_int_list_from_metadata(value: object) -> list[int] | None:
    try:
        return validate_sentence_index_list(value)
    except ValidationError:
        return None
