"""Frozen dependency-free validators used only by revisions 0050 and 0056."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NoReturn, cast
from uuid import UUID


type JsonPath = tuple[str | int, ...]


class LegacyChatSelectionDecodeError(ValueError):
    def __init__(self, message: str, *, path: JsonPath = ()) -> None:
        super().__init__(message)
        self.path = path


class TurnContextSnapshotDecodeError(ValueError):
    """Raised when a historical V1 turn snapshot is invalid."""


@dataclass(frozen=True, slots=True)
class LegacyChatSelection:
    document_id: UUID
    document_title: str | None
    pages: tuple[dict[str, object], ...]
    text: str


def _fail(path: JsonPath, message: str) -> NoReturn:
    raise LegacyChatSelectionDecodeError(message, path=path)


def _object(
    value: object,
    *,
    required: set[str],
    optional: set[str] | frozenset[str] = frozenset(),
    path: JsonPath,
) -> dict[str, object]:
    if not isinstance(value, dict):
        _fail(path, "expected a JSON object")
    if not all(isinstance(key, str) for key in value):
        _fail(path, "JSON object keys must be strings")
    stored = cast(dict[str, object], value)
    keys = set(stored)
    missing = required - keys
    if missing:
        _fail((*path, sorted(missing)[0]), "missing required object key")
    if keys - required - optional:
        _fail(path, "unexpected object key")
    null_optional = {key for key in optional & keys if stored[key] is None}
    if null_optional:
        _fail((*path, sorted(null_optional)[0]), "optional fields must be omitted")
    return stored


def _array(value: object, *, path: JsonPath) -> list[object]:
    if not isinstance(value, list):
        _fail(path, "expected a JSON array")
    return cast(list[object], value)


def _string(value: object, *, path: JsonPath) -> str:
    if not isinstance(value, str):
        _fail(path, "expected a string")
    return cast(str, value)


def _integer(value: object, *, path: JsonPath, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(path, "expected an integer")
    result = cast(int, value)
    if nonnegative and result < 0:
        _fail(path, "expected a non-negative integer")
    return result


def _nullable_integer(value: object, *, path: JsonPath) -> int | None:
    return None if value is None else _integer(value, path=path)


def _number(value: object, *, path: JsonPath) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        _fail(path, "expected a number")
    try:
        result = float(cast(int | float, value))
    except OverflowError:
        _fail(path, "number is not representable")
    if not math.isfinite(result):
        _fail(path, "expected a finite number")
    return result


def _offsets(value: object, *, path: JsonPath) -> None:
    item = _object(value, required={"start", "end"}, path=path)
    start = _nullable_integer(item["start"], path=(*path, "start"))
    end = _nullable_integer(item["end"], path=(*path, "end"))
    if (start, end) == (None, None):
        return
    if start is None or end is None or start < 0 or end <= start:
        _fail(path, "expected null offsets or a non-negative half-open range")


def _rect(value: object, *, path: JsonPath) -> dict[str, object]:
    item = _object(value, required={"x0", "y0", "x1", "y1"}, path=path)
    x0 = _number(item["x0"], path=(*path, "x0"))
    y0 = _number(item["y0"], path=(*path, "y0"))
    x1 = _number(item["x1"], path=(*path, "x1"))
    y1 = _number(item["y1"], path=(*path, "y1"))
    width = x1 - x0
    height = y1 - y0
    if (
        not math.isfinite(width)
        or not math.isfinite(height)
        or width <= 0
        or height <= 0
    ):
        _fail(path, "expected a positive non-reversed rectangle")
    return dict(item)


def _page(value: object, *, path: JsonPath) -> dict[str, object]:
    item = _object(value, required={"page_index", "rects"}, path=path)
    _integer(item["page_index"], path=(*path, "page_index"), nonnegative=True)
    rects = _array(item["rects"], path=(*path, "rects"))
    if not rects:
        _fail((*path, "rects"), "page rects must not be empty")
    for index, rect in enumerate(rects):
        _rect(rect, path=(*path, "rects", index))
    return dict(item)


def _location(value: object, *, path: JsonPath) -> None:
    item = _object(
        value,
        required={"start_line", "end_line", "start_offset", "end_offset"},
        path=path,
    )
    for key in ("start_line", "end_line", "start_offset", "end_offset"):
        _nullable_integer(item[key], path=(*path, key))


def _statement(value: object, *, path: JsonPath) -> None:
    optional = {
        "statement_type",
        "author_label",
        "system_number",
        "labels",
        "references",
        "used_by",
        "reference_names",
        "used_by_names",
        "matched_parts",
        "coverage",
        "markdown_location",
        "proof_markdown_location",
    }
    item = _object(
        value,
        required={"statement_index", "name"},
        optional=optional,
        path=path,
    )
    _integer(item["statement_index"], path=(*path, "statement_index"), nonnegative=True)
    _string(item["name"], path=(*path, "name"))
    for key in ("statement_type", "author_label", "system_number"):
        if key in item:
            _string(item[key], path=(*path, key))
    if "coverage" in item:
        _number(item["coverage"], path=(*path, "coverage"))
    for key in ("references", "used_by"):
        if key in item:
            for index, entry in enumerate(_array(item[key], path=(*path, key))):
                _integer(entry, path=(*path, key, index), nonnegative=True)
    for key in ("reference_names", "used_by_names", "matched_parts"):
        if key in item:
            for index, entry in enumerate(_array(item[key], path=(*path, key))):
                _string(entry, path=(*path, key, index))
    if "labels" in item:
        for index, label in enumerate(_array(item["labels"], path=(*path, "labels"))):
            label_path = (*path, "labels", index)
            stored = _object(label, required={"kind", "type", "label"}, path=label_path)
            for key in ("kind", "type", "label"):
                _string(stored[key], path=(*label_path, key))
    for key in ("markdown_location", "proof_markdown_location"):
        if key in item:
            location = item[key]
            if isinstance(location, dict):
                location = {
                    **{
                        field: None
                        for field in (
                            "start_line",
                            "end_line",
                            "start_offset",
                            "end_offset",
                        )
                    },
                    **location,
                }
            _location(location, path=(*path, key))


def _expansion(value: object, *, path: JsonPath) -> None:
    item = _object(
        value,
        required={
            "original_offsets",
            "expanded_offsets",
            "threshold",
            "expanded_statement_indices",
        },
        optional={"expanded_statement_names"},
        path=path,
    )
    _offsets(item["original_offsets"], path=(*path, "original_offsets"))
    _offsets(item["expanded_offsets"], path=(*path, "expanded_offsets"))
    _number(item["threshold"], path=(*path, "threshold"))
    for index, entry in enumerate(
        _array(
            item["expanded_statement_indices"],
            path=(*path, "expanded_statement_indices"),
        )
    ):
        _integer(
            entry,
            path=(*path, "expanded_statement_indices", index),
            nonnegative=True,
        )
    if "expanded_statement_names" in item:
        for index, entry in enumerate(
            _array(
                item["expanded_statement_names"],
                path=(*path, "expanded_statement_names"),
            )
        ):
            _string(entry, path=(*path, "expanded_statement_names", index))


def chat_selections_from_storage_v1(
    value: object,
    *,
    require_non_empty: bool = False,
) -> list[LegacyChatSelection]:
    """Validate the bounded pre-0082 selection shape for revision 0056."""

    if not isinstance(value, list) or (require_non_empty and not value):
        raise LegacyChatSelectionDecodeError(
            "Stored chat selection collection must be a JSON array."
        )
    decoded: list[LegacyChatSelection] = []
    optional = {
        "document_title",
        "raw_pdf_text",
        "source_offsets",
        "sentence_indices",
        "statements",
        "selection_expansion",
    }
    for index, value_item in enumerate(value):
        path: JsonPath = ("selections", index)
        try:
            item = _object(
                value_item,
                required={"document_id", "pages", "text"},
                optional=optional,
                path=path,
            )
            raw_id = _string(item["document_id"], path=(*path, "document_id"))
            try:
                document_id = UUID(raw_id)
            except ValueError:
                _fail((*path, "document_id"), "expected a UUID string")
            pages = tuple(
                _page(page, path=(*path, "pages", page_index))
                for page_index, page in enumerate(
                    _array(item["pages"], path=(*path, "pages"))
                )
            )
            if not pages:
                _fail((*path, "pages"), "pages must not be empty")
            for key in ("document_title", "raw_pdf_text"):
                if key in item:
                    _string(item[key], path=(*path, key))
            if "source_offsets" in item:
                _offsets(item["source_offsets"], path=(*path, "source_offsets"))
            if "sentence_indices" in item:
                for item_index, entry in enumerate(
                    _array(item["sentence_indices"], path=(*path, "sentence_indices"))
                ):
                    _integer(
                        entry,
                        path=(*path, "sentence_indices", item_index),
                        nonnegative=True,
                    )
            if "statements" in item:
                for item_index, entry in enumerate(
                    _array(item["statements"], path=(*path, "statements"))
                ):
                    _statement(entry, path=(*path, "statements", item_index))
            if "selection_expansion" in item:
                _expansion(
                    item["selection_expansion"],
                    path=(*path, "selection_expansion"),
                )
            document_title = (
                _string(item["document_title"], path=(*path, "document_title"))
                if "document_title" in item
                else None
            )
            decoded.append(
                LegacyChatSelection(
                    document_id=document_id,
                    document_title=document_title,
                    pages=pages,
                    text=_string(item["text"], path=(*path, "text")),
                )
            )
        except LegacyChatSelectionDecodeError as exc:
            raise LegacyChatSelectionDecodeError(
                f"Stored chat selection member {index} is invalid.", path=exc.path
            ) from exc
    return decoded


class TurnContextSnapshotV1:
    """Validate-only compatibility contract imported by revision 0050."""

    @classmethod
    def from_metadata(cls, value: object) -> None:
        expected = {
            "version",
            "frozen_model_context",
            "selections",
            "project_documents_added",
            "project_documents_changed",
            "mentioned_statements",
            "emitted_reading_position",
            "last_announced_reading_position",
        }
        if (
            not isinstance(value, dict)
            or set(value) != expected
            or value.get("version") != 1
        ):
            raise TurnContextSnapshotDecodeError(
                "legacy V1 turn context snapshot has an unsupported shape"
            )
        if not isinstance(value["frozen_model_context"], str):
            raise TurnContextSnapshotDecodeError("frozen model context must be text")
        try:
            chat_selections_from_storage_v1(value["selections"])
            for field in ("project_documents_added", "project_documents_changed"):
                _validate_project_events(value[field])
            _validate_mentioned_statements(value["mentioned_statements"])
            for field in (
                "emitted_reading_position",
                "last_announced_reading_position",
            ):
                _validate_reading_position(value[field])
        except LegacyChatSelectionDecodeError as exc:
            raise TurnContextSnapshotDecodeError(
                "invalid historical turn facts"
            ) from exc


def _validate_project_events(value: object) -> None:
    if not isinstance(value, list):
        raise TurnContextSnapshotDecodeError("project events must be an array")
    snapshot_keys = {
        "id",
        "title",
        "status",
        "checksum_sha256",
        "source_pdf_sha256",
        "ocr_markdown_sha256",
        "ocr_blocks_sha256",
    }
    statuses = {
        "no_ocr_markdown",
        "ocr_markdown_no_rag_chunks",
        "fully_indexed",
    }
    for event in value:
        if not isinstance(event, dict) or set(event) != {"snapshot", "model_status"}:
            raise TurnContextSnapshotDecodeError("invalid project event")
        if event["model_status"] not in statuses:
            raise TurnContextSnapshotDecodeError("invalid project model status")
        snapshot = event["snapshot"]
        if not isinstance(snapshot, dict) or set(snapshot) != snapshot_keys:
            raise TurnContextSnapshotDecodeError("invalid project snapshot")
        if any(not isinstance(snapshot[key], str) for key in ("id", "title", "status")):
            raise TurnContextSnapshotDecodeError("invalid project identity")
        for key in snapshot_keys - {"id", "title", "status"}:
            if snapshot[key] is not None and not isinstance(snapshot[key], str):
                raise TurnContextSnapshotDecodeError("invalid project digest")


def _validate_mentioned_statements(value: object) -> None:
    if value is None:
        return
    keys = {"document_id", "document_title", "mentioned_statements"}
    if not isinstance(value, dict) or set(value) != keys:
        raise TurnContextSnapshotDecodeError("invalid mentioned statement context")
    if not isinstance(value["document_id"], str) or not isinstance(
        value["document_title"], str
    ):
        raise TurnContextSnapshotDecodeError("invalid mentioned statement identity")
    statements = value["mentioned_statements"]
    statement_keys = {
        "statement_index",
        "name",
        "reference_names",
        "used_by_names",
        "markdown_start_line",
        "markdown_end_line",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
    }
    if not isinstance(statements, list) or not statements:
        raise TurnContextSnapshotDecodeError("invalid mentioned statements")
    for statement in statements:
        if not isinstance(statement, dict) or set(statement) != statement_keys:
            raise TurnContextSnapshotDecodeError("invalid mentioned statement")
        if isinstance(statement["statement_index"], bool) or not isinstance(
            statement["statement_index"], int
        ):
            raise TurnContextSnapshotDecodeError("invalid mentioned statement index")
        if not isinstance(statement["name"], str):
            raise TurnContextSnapshotDecodeError("invalid mentioned statement name")
        for key in ("reference_names", "used_by_names"):
            if not isinstance(statement[key], list) or not all(
                isinstance(item, str) for item in statement[key]
            ):
                raise TurnContextSnapshotDecodeError(
                    "invalid mentioned statement names"
                )
        for key in statement_keys - {
            "statement_index",
            "name",
            "reference_names",
            "used_by_names",
        }:
            item = statement[key]
            if item is not None and (
                isinstance(item, bool) or not isinstance(item, int)
            ):
                raise TurnContextSnapshotDecodeError("invalid mentioned statement line")


def _validate_reading_position(value: object) -> None:
    if value is None:
        return
    if not isinstance(value, dict) or set(value) != {"name", "document_id", "page"}:
        raise TurnContextSnapshotDecodeError("invalid reading position")
    if value["name"] is not None and not isinstance(value["name"], str):
        raise TurnContextSnapshotDecodeError("invalid reading position name")
    if value["document_id"] is not None and not isinstance(value["document_id"], str):
        raise TurnContextSnapshotDecodeError("invalid reading position document")
    page = value["page"]
    if page is None:
        return
    if value["document_id"] is None:
        raise TurnContextSnapshotDecodeError(
            "reading position page requires a document"
        )
    if not isinstance(page, dict) or set(page) != {"page_index", "markdown_window"}:
        raise TurnContextSnapshotDecodeError("invalid reading position page")
    if (
        isinstance(page["page_index"], bool)
        or not isinstance(page["page_index"], int)
        or page["page_index"] < 0
    ):
        raise TurnContextSnapshotDecodeError("invalid reading position page index")
    window = page["markdown_window"]
    if window is not None and (
        not isinstance(window, dict)
        or set(window) != {"start_line", "end_line", "confidence"}
        or isinstance(window["start_line"], bool)
        or not isinstance(window["start_line"], int)
        or isinstance(window["end_line"], bool)
        or not isinstance(window["end_line"], int)
        or window["start_line"] < 1
        or window["end_line"] < window["start_line"]
        or window["confidence"] not in {"high", "medium"}
    ):
        raise TurnContextSnapshotDecodeError("invalid reading position window")


__all__ = [
    "LegacyChatSelection",
    "LegacyChatSelectionDecodeError",
    "TurnContextSnapshotDecodeError",
    "TurnContextSnapshotV1",
    "chat_selections_from_storage_v1",
]
