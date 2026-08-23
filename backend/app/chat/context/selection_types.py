"""Canonical immutable chat selections and their version-one JSON codec."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from typing import TYPE_CHECKING, Annotated, Final, TypeVar
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

from app.selection.contracts import (
    SelectionOffsetRange,
    SelectionStatementLabelInput,
)
from app.selection.geometry import StrictSelectionRect
from app.selection.sentence_indices import SentenceIndex

if TYPE_CHECKING:
    from app.chat.schemas import ActiveSelectionRequest


# Field ownership at the admission boundary:
# - document_title is attached only after backend project membership succeeds;
# - every field below is an immutable admitted fact used by rendering/storage;
# - model_fields_set preserves omitted versus explicitly empty nested values;
# - the V1 codec alone owns UUID/string and tuple/list transformations.
MAX_SELECTION_COUNT: Final = 32
MAX_SELECTION_TEXT_CHARS: Final = 50_000
MAX_SELECTION_PAGES_BODY_CHARS: Final = 500
MAX_SELECTION_STATEMENTS_BODY_CHARS: Final = 2_000

StrictStatementIndex = Annotated[int, Field(strict=True, ge=0)]
StrictString = Annotated[str, Field(strict=True)]

type ChatSelectionMetadataV1 = dict[str, object]
type CompactChatSelectionMetadata = dict[str, object]
_StoredValue = TypeVar("_StoredValue")


class ChatSelectionDecodeError(ValueError):
    """Raised when canonical stored selection metadata cannot be hydrated."""

    def __init__(
        self,
        message: str,
        *,
        path: tuple[str | int, ...] = (),
    ) -> None:
        super().__init__(message)
        self.path = path


class ChatSelectionRect(StrictSelectionRect):
    """Immutable positive-area PDF rectangle."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class ChatSelectionPage(BaseModel):
    """Immutable selection geometry grouped by zero-based PDF page index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_index: int = Field(strict=True, ge=0)
    rects: tuple[ChatSelectionRect, ...] = Field(min_length=1)


class ChatSelectionMarkdownLocation(BaseModel):
    """Immutable statement/proof markdown location."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start_line: int | None
    end_line: int | None
    start_offset: int | None
    end_offset: int | None

    @field_validator(
        "start_line",
        "end_line",
        "start_offset",
        "end_offset",
        mode="before",
    )
    @classmethod
    def reject_coerced_locations(cls, value: object) -> object:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise ValueError(
                "selection markdown locations must be strict integers or null"
            )
        return value


def _empty_chat_selection_markdown_location() -> ChatSelectionMarkdownLocation:
    return ChatSelectionMarkdownLocation(
        start_line=None,
        end_line=None,
        start_offset=None,
        end_offset=None,
    )


class ChatSelectionStatement(BaseModel):
    """Immutable historical presentation facts for one selected statement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    statement_index: StrictStatementIndex
    name: str
    statement_type: str | None = None
    author_label: str | None = None
    system_number: str | None = None
    labels: tuple[SelectionStatementLabelInput, ...] = ()
    references: tuple[StrictStatementIndex, ...] = ()
    used_by: tuple[StrictStatementIndex, ...] = ()
    reference_names: tuple[StrictString, ...] = ()
    used_by_names: tuple[StrictString, ...] = ()
    matched_parts: tuple[StrictString, ...] = ()
    coverage: float | None = None
    markdown_location: ChatSelectionMarkdownLocation = Field(
        default_factory=_empty_chat_selection_markdown_location
    )
    proof_markdown_location: ChatSelectionMarkdownLocation = Field(
        default_factory=_empty_chat_selection_markdown_location
    )

    @field_validator("coverage", mode="before")
    @classmethod
    def reject_coerced_coverage(cls, value: object) -> object:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int | float)
        ):
            raise ValueError("selection statement coverage must be a number or null")
        if value is not None and not math.isfinite(float(value)):
            raise ValueError("selection statement coverage must be finite")
        return value


class ChatSelectionExpansion(BaseModel):
    """Immutable statement-expansion facts for one selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_offsets: SelectionOffsetRange
    expanded_offsets: SelectionOffsetRange
    threshold: float
    expanded_statement_indices: tuple[SentenceIndex, ...]
    expanded_statement_names: tuple[StrictString, ...] = ()

    @field_validator("threshold", mode="before")
    @classmethod
    def reject_invalid_threshold(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("selection expansion threshold must be a finite number")
        if not math.isfinite(float(value)):
            raise ValueError("selection expansion threshold must be finite")
        return value


class ChatSelection(BaseModel):
    """Canonical immutable selection-time facts attached to a human message."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: UUID
    document_title: str | None = None
    pages: tuple[ChatSelectionPage, ...] = Field(min_length=1)
    text: str
    raw_pdf_text: str | None = None
    source_offsets: SelectionOffsetRange | None = None
    sentence_indices: tuple[SentenceIndex, ...] | None = None
    statements: tuple[ChatSelectionStatement, ...] | None = None
    selection_expansion: ChatSelectionExpansion | None = None

    @classmethod
    def from_admitted_request(
        cls,
        request: ActiveSelectionRequest,
        *,
        document_title: str,
    ) -> ChatSelection:
        """Attach backend facts and detach the remaining mutable outer lists."""

        return cls.model_construct(
            document_id=request.document_id,
            document_title=document_title,
            pages=tuple(request.pages),
            text=request.text,
            source_offsets=request.source_offsets,
            sentence_indices=(
                tuple(request.sentence_indices)
                if request.sentence_indices is not None
                else None
            ),
        )


def chat_selection_from_storage_v1(
    metadata: Mapping[str, object],
) -> ChatSelection:
    """Mechanically hydrate one canonical V1 stored selection mapping."""

    return _decode_chat_selection_from_storage_v1(metadata, path=())


def _decode_chat_selection_from_storage_v1(
    metadata: Mapping[str, object],
    *,
    path: tuple[str | int, ...],
) -> ChatSelection:
    try:
        return _chat_selection_from_storage_v1(
            _with_complete_historical_locations(metadata),
            path=path,
        )
    except _StoredSelectionStructureError as exc:
        raise ChatSelectionDecodeError(
            "Stored chat selection metadata is mechanically undecodable.",
            path=exc.path,
        ) from exc


class _StoredSelectionStructureError(ValueError):
    """Internal marker for a structurally invalid stored V1 selection."""

    def __init__(self, message: str, *, path: tuple[str | int, ...]) -> None:
        super().__init__(message)
        self.path = path


def _stored_object(
    value: object,
    *,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
    path: tuple[str | int, ...],
) -> tuple[Mapping[str, object], set[str]]:
    if not isinstance(value, Mapping):
        raise _StoredSelectionStructureError("expected a JSON object", path=path)
    if not all(isinstance(key, str) for key in value):
        raise _StoredSelectionStructureError(
            "JSON object keys must be strings",
            path=path,
        )
    keys = set(value)
    missing = required - keys
    unexpected = keys - required - optional
    if missing:
        raise _StoredSelectionStructureError(
            "missing required object key",
            path=(*path, sorted(missing)[0]),
        )
    if unexpected:
        # Unknown keys can contain private spellings, so report only the safe
        # enclosing structural path.
        raise _StoredSelectionStructureError(
            "unexpected object key",
            path=path,
        )
    explicit_nulls = {key for key in optional & keys if value[key] is None}
    if explicit_nulls:
        raise _StoredSelectionStructureError(
            "canonical optional fields must be omitted instead of null",
            path=(*path, sorted(explicit_nulls)[0]),
        )
    return value, keys


def _stored_int(value: object, *, path: tuple[str | int, ...]) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _StoredSelectionStructureError("expected an integer", path=path)
    return value


def _stored_nonnegative_int(value: object, *, path: tuple[str | int, ...]) -> int:
    stored = _stored_int(value, path=path)
    if stored < 0:
        raise _StoredSelectionStructureError(
            "expected a non-negative integer",
            path=path,
        )
    return stored


def _stored_number(value: object, *, path: tuple[str | int, ...]) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _StoredSelectionStructureError("expected a number", path=path)
    try:
        stored = float(value)
    except OverflowError as exc:
        raise _StoredSelectionStructureError(
            "number is not representable",
            path=path,
        ) from exc
    if not math.isfinite(stored):
        raise _StoredSelectionStructureError("expected a finite number", path=path)
    return stored


def _stored_string(value: object, *, path: tuple[str | int, ...]) -> str:
    if not isinstance(value, str):
        raise _StoredSelectionStructureError("expected a string", path=path)
    return value


def _stored_nullable_int(
    value: object,
    *,
    path: tuple[str | int, ...],
) -> int | None:
    if value is None:
        return None
    return _stored_int(value, path=path)


def _stored_array(value: object, *, path: tuple[str | int, ...]) -> list[object]:
    if not isinstance(value, list):
        raise _StoredSelectionStructureError("expected a JSON array", path=path)
    return value


def _stored_tuple(
    value: object,
    decode: Callable[..., _StoredValue],
    *,
    path: tuple[str | int, ...],
) -> tuple[_StoredValue, ...]:
    return tuple(
        decode(item, path=(*path, index))
        for index, item in enumerate(_stored_array(value, path=path))
    )


def _stored_optional_tuple(
    stored: Mapping[str, object],
    key: str,
    decode: Callable[..., _StoredValue],
    *,
    path: tuple[str | int, ...],
) -> tuple[_StoredValue, ...]:
    return (
        _stored_tuple(stored[key], decode, path=(*path, key)) if key in stored else ()
    )


def _stored_offset_range(
    value: object,
    *,
    path: tuple[str | int, ...],
) -> SelectionOffsetRange:
    stored, keys = _stored_object(
        value,
        required=frozenset({"start", "end"}),
        path=path,
    )
    start = _stored_nullable_int(stored["start"], path=(*path, "start"))
    end = _stored_nullable_int(stored["end"], path=(*path, "end"))
    if start is None and end is None:
        pass
    elif start is None or end is None or start < 0 or end < 0 or end <= start:
        raise _StoredSelectionStructureError(
            "expected null offsets or a non-negative half-open range",
            path=path,
        )
    return SelectionOffsetRange.model_construct(
        _fields_set=keys,
        start=start,
        end=end,
    )


def _stored_rect(
    value: object,
    *,
    path: tuple[str | int, ...],
) -> ChatSelectionRect:
    stored, keys = _stored_object(
        value,
        required=frozenset({"x0", "y0", "x1", "y1"}),
        path=path,
    )
    x0 = _stored_number(stored["x0"], path=(*path, "x0"))
    y0 = _stored_number(stored["y0"], path=(*path, "y0"))
    x1 = _stored_number(stored["x1"], path=(*path, "x1"))
    y1 = _stored_number(stored["y1"], path=(*path, "y1"))
    width = x1 - x0
    height = y1 - y0
    if (
        not math.isfinite(width)
        or not math.isfinite(height)
        or width <= 0
        or height <= 0
    ):
        raise _StoredSelectionStructureError(
            "expected a positive non-reversed rectangle",
            path=path,
        )
    return ChatSelectionRect.model_construct(
        _fields_set=keys,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
    )


def _stored_page(
    value: object,
    *,
    path: tuple[str | int, ...],
) -> ChatSelectionPage:
    stored, keys = _stored_object(
        value,
        required=frozenset({"page_index", "rects"}),
        path=path,
    )
    rects = _stored_tuple(stored["rects"], _stored_rect, path=(*path, "rects"))
    if not rects:
        raise _StoredSelectionStructureError(
            "page rects must not be empty",
            path=(*path, "rects"),
        )
    return ChatSelectionPage.model_construct(
        _fields_set=keys,
        page_index=_stored_nonnegative_int(
            stored["page_index"], path=(*path, "page_index")
        ),
        rects=rects,
    )


def _stored_location(
    value: object,
    *,
    path: tuple[str | int, ...],
) -> ChatSelectionMarkdownLocation:
    stored, keys = _stored_object(
        value,
        required=frozenset({"start_line", "end_line", "start_offset", "end_offset"}),
        path=path,
    )
    return ChatSelectionMarkdownLocation.model_construct(
        _fields_set=keys,
        start_line=_stored_nullable_int(
            stored["start_line"], path=(*path, "start_line")
        ),
        end_line=_stored_nullable_int(stored["end_line"], path=(*path, "end_line")),
        start_offset=_stored_nullable_int(
            stored["start_offset"], path=(*path, "start_offset")
        ),
        end_offset=_stored_nullable_int(
            stored["end_offset"], path=(*path, "end_offset")
        ),
    )


def _stored_label(
    value: object,
    *,
    path: tuple[str | int, ...],
) -> SelectionStatementLabelInput:
    stored, keys = _stored_object(
        value,
        required=frozenset({"kind", "type", "label"}),
        path=path,
    )
    return SelectionStatementLabelInput.model_construct(
        _fields_set=keys,
        kind=_stored_string(stored["kind"], path=(*path, "kind")),
        type=_stored_string(stored["type"], path=(*path, "type")),
        label=_stored_string(stored["label"], path=(*path, "label")),
    )


_STATEMENT_OPTIONAL_STORAGE_FIELDS: Final = frozenset(
    {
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
)


def _stored_statement(
    value: object,
    *,
    path: tuple[str | int, ...],
) -> ChatSelectionStatement:
    stored, keys = _stored_object(
        value,
        required=frozenset({"statement_index", "name"}),
        optional=_STATEMENT_OPTIONAL_STORAGE_FIELDS,
        path=path,
    )
    coverage = (
        _stored_number(stored["coverage"], path=(*path, "coverage"))
        if "coverage" in stored
        else None
    )
    empty_location = ChatSelectionMarkdownLocation.model_construct(
        _fields_set=set(),
        start_line=None,
        end_line=None,
        start_offset=None,
        end_offset=None,
    )
    return ChatSelectionStatement.model_construct(
        _fields_set=keys,
        statement_index=_stored_nonnegative_int(
            stored["statement_index"], path=(*path, "statement_index")
        ),
        name=_stored_string(stored["name"], path=(*path, "name")),
        statement_type=(
            _stored_string(stored["statement_type"], path=(*path, "statement_type"))
            if "statement_type" in stored
            else None
        ),
        author_label=(
            _stored_string(stored["author_label"], path=(*path, "author_label"))
            if "author_label" in stored
            else None
        ),
        system_number=(
            _stored_string(stored["system_number"], path=(*path, "system_number"))
            if "system_number" in stored
            else None
        ),
        labels=_stored_optional_tuple(stored, "labels", _stored_label, path=path),
        references=_stored_optional_tuple(
            stored, "references", _stored_nonnegative_int, path=path
        ),
        used_by=_stored_optional_tuple(
            stored, "used_by", _stored_nonnegative_int, path=path
        ),
        reference_names=_stored_optional_tuple(
            stored, "reference_names", _stored_string, path=path
        ),
        used_by_names=_stored_optional_tuple(
            stored, "used_by_names", _stored_string, path=path
        ),
        matched_parts=_stored_optional_tuple(
            stored, "matched_parts", _stored_string, path=path
        ),
        coverage=coverage,
        markdown_location=(
            _stored_location(
                stored["markdown_location"], path=(*path, "markdown_location")
            )
            if "markdown_location" in stored
            else empty_location
        ),
        proof_markdown_location=(
            _stored_location(
                stored["proof_markdown_location"],
                path=(*path, "proof_markdown_location"),
            )
            if "proof_markdown_location" in stored
            else empty_location
        ),
    )


def _stored_expansion(
    value: object,
    *,
    path: tuple[str | int, ...],
) -> ChatSelectionExpansion:
    stored, keys = _stored_object(
        value,
        required=frozenset(
            {
                "original_offsets",
                "expanded_offsets",
                "threshold",
                "expanded_statement_indices",
            }
        ),
        optional=frozenset({"expanded_statement_names"}),
        path=path,
    )
    return ChatSelectionExpansion.model_construct(
        _fields_set=keys,
        original_offsets=_stored_offset_range(
            stored["original_offsets"], path=(*path, "original_offsets")
        ),
        expanded_offsets=_stored_offset_range(
            stored["expanded_offsets"], path=(*path, "expanded_offsets")
        ),
        threshold=_stored_number(stored["threshold"], path=(*path, "threshold")),
        expanded_statement_indices=_stored_tuple(
            stored["expanded_statement_indices"],
            _stored_nonnegative_int,
            path=(*path, "expanded_statement_indices"),
        ),
        expanded_statement_names=_stored_optional_tuple(
            stored, "expanded_statement_names", _stored_string, path=path
        ),
    )


_SELECTION_OPTIONAL_STORAGE_FIELDS: Final = frozenset(
    {
        "document_title",
        "raw_pdf_text",
        "source_offsets",
        "sentence_indices",
        "statements",
        "selection_expansion",
    }
)


def _chat_selection_from_storage_v1(
    value: object,
    *,
    path: tuple[str | int, ...],
) -> ChatSelection:
    stored, keys = _stored_object(
        value,
        required=frozenset({"document_id", "pages", "text"}),
        optional=_SELECTION_OPTIONAL_STORAGE_FIELDS,
        path=path,
    )
    document_id_path = (*path, "document_id")
    raw_document_id = _stored_string(stored["document_id"], path=document_id_path)
    try:
        document_id = UUID(raw_document_id)
    except ValueError as exc:
        raise _StoredSelectionStructureError(
            "document_id must be a valid UUID string",
            path=document_id_path,
        ) from exc

    pages = _stored_tuple(stored["pages"], _stored_page, path=(*path, "pages"))
    if not pages:
        raise _StoredSelectionStructureError(
            "pages must not be empty",
            path=(*path, "pages"),
        )
    return ChatSelection.model_construct(
        _fields_set=keys,
        document_id=document_id,
        document_title=(
            _stored_string(stored["document_title"], path=(*path, "document_title"))
            if "document_title" in stored
            else None
        ),
        pages=pages,
        text=_stored_string(stored["text"], path=(*path, "text")),
        raw_pdf_text=(
            _stored_string(stored["raw_pdf_text"], path=(*path, "raw_pdf_text"))
            if "raw_pdf_text" in stored
            else None
        ),
        source_offsets=(
            _stored_offset_range(
                stored["source_offsets"], path=(*path, "source_offsets")
            )
            if "source_offsets" in stored
            else None
        ),
        sentence_indices=(
            _stored_tuple(
                stored["sentence_indices"],
                _stored_nonnegative_int,
                path=(*path, "sentence_indices"),
            )
            if "sentence_indices" in stored
            else None
        ),
        statements=(
            _stored_tuple(
                stored["statements"],
                _stored_statement,
                path=(*path, "statements"),
            )
            if "statements" in stored
            else None
        ),
        selection_expansion=(
            _stored_expansion(
                stored["selection_expansion"], path=(*path, "selection_expansion")
            )
            if "selection_expansion" in stored
            else None
        ),
    )


def _with_complete_historical_locations(
    metadata: Mapping[str, object],
) -> dict[str, object]:
    """Materialize nullable keys omitted by the supported pre-V1 writer."""

    complete = dict(metadata)
    statements = complete.get("statements")
    if not isinstance(statements, list):
        return complete
    complete_statements: list[object] = []
    for statement_value in statements:
        if not isinstance(statement_value, Mapping):
            complete_statements.append(statement_value)
            continue
        statement = dict(statement_value)
        for field in ("markdown_location", "proof_markdown_location"):
            location_value = statement.get(field)
            if not isinstance(location_value, Mapping):
                continue
            location = dict(location_value)
            for location_field in (
                "start_line",
                "end_line",
                "start_offset",
                "end_offset",
            ):
                location.setdefault(location_field, None)
            statement[field] = location
        complete_statements.append(statement)
    complete["statements"] = complete_statements
    return complete


def _location_to_storage(
    location: ChatSelectionMarkdownLocation,
) -> dict[str, int | None]:
    return {
        "start_line": location.start_line,
        "end_line": location.end_line,
        "start_offset": location.start_offset,
        "end_offset": location.end_offset,
    }


def _statement_to_storage(statement: ChatSelectionStatement) -> dict[str, object]:
    metadata: dict[str, object] = {
        "statement_index": statement.statement_index,
        "name": statement.name,
    }
    for field in ("statement_type", "author_label", "system_number", "coverage"):
        value = getattr(statement, field)
        if value is not None:
            metadata[field] = value
    for field in (
        "labels",
        "references",
        "used_by",
        "reference_names",
        "used_by_names",
        "matched_parts",
    ):
        if field not in statement.model_fields_set:
            continue
        values = getattr(statement, field)
        metadata[field] = (
            [label.model_dump(mode="json") for label in values]
            if field == "labels"
            else list(values)
        )
    for field in ("markdown_location", "proof_markdown_location"):
        if field in statement.model_fields_set:
            metadata[field] = _location_to_storage(getattr(statement, field))
    return metadata


def _expansion_to_storage(expansion: ChatSelectionExpansion) -> dict[str, object]:
    metadata: dict[str, object] = {
        "original_offsets": {
            "start": expansion.original_offsets.start,
            "end": expansion.original_offsets.end,
        },
        "expanded_offsets": {
            "start": expansion.expanded_offsets.start,
            "end": expansion.expanded_offsets.end,
        },
        "threshold": expansion.threshold,
        "expanded_statement_indices": list(expansion.expanded_statement_indices),
    }
    if "expanded_statement_names" in expansion.model_fields_set:
        metadata["expanded_statement_names"] = list(expansion.expanded_statement_names)
    return metadata


def chat_selection_to_storage_v1(selection: ChatSelection) -> ChatSelectionMetadataV1:
    """Serialize one canonical selection into its stable V1 SQL JSON spelling."""

    metadata: ChatSelectionMetadataV1 = {
        "document_id": str(selection.document_id),
        "pages": [
            {
                "page_index": page.page_index,
                "rects": [
                    {"x0": rect.x0, "y0": rect.y0, "x1": rect.x1, "y1": rect.y1}
                    for rect in page.rects
                ],
            }
            for page in selection.pages
        ],
        "text": selection.text,
    }
    if selection.document_title is not None:
        metadata["document_title"] = selection.document_title
    if selection.raw_pdf_text is not None:
        metadata["raw_pdf_text"] = selection.raw_pdf_text
    if selection.source_offsets is not None:
        metadata["source_offsets"] = {
            "start": selection.source_offsets.start,
            "end": selection.source_offsets.end,
        }
    if selection.sentence_indices is not None:
        metadata["sentence_indices"] = list(selection.sentence_indices)
    if selection.statements is not None:
        metadata["statements"] = [
            _statement_to_storage(statement) for statement in selection.statements
        ]
    if selection.selection_expansion is not None:
        metadata["selection_expansion"] = _expansion_to_storage(
            selection.selection_expansion
        )
    return metadata


def chat_selections_from_storage_v1(
    value: object,
    *,
    require_non_empty: bool = False,
) -> list[ChatSelection]:
    """Hydrate one complete ordered canonical V1 selection collection."""

    if not isinstance(value, list) or (require_non_empty and not value):
        raise ChatSelectionDecodeError(
            "Stored chat selection collection must be a"
            f"{' non-empty' if require_non_empty else ''} JSON array."
        )
    selections: list[ChatSelection] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ChatSelectionDecodeError(
                f"Stored chat selection member {index} must be a JSON object.",
                path=("selections", index),
            )
        try:
            selections.append(
                _decode_chat_selection_from_storage_v1(
                    item,
                    path=("selections", index),
                )
            )
        except ChatSelectionDecodeError as exc:
            raise ChatSelectionDecodeError(
                f"Stored chat selection member {index} is mechanically undecodable.",
                path=exc.path,
            ) from exc
    return selections


def chat_selections_to_storage_v1(
    selections: Sequence[ChatSelection],
) -> list[ChatSelectionMetadataV1]:
    """Serialize an ordered canonical selection collection at a JSON boundary."""

    return [chat_selection_to_storage_v1(selection) for selection in selections]


def compact_chat_selection_from_storage(
    value: object,
    *,
    path: tuple[str | int, ...] = (),
) -> ChatSelection:
    """Hydrate the one compact product attachment owned by a human message.

    This is intentionally separate from the decode-only V1 helpers retained for
    historical Alembic revisions.  Steady-state reads accept no construction or
    replay fields.
    """

    try:
        stored, keys = _stored_object(
            value,
            required=frozenset(
                {"document_id", "document_title", "selected_text", "pages"}
            ),
            path=path,
        )
        document_id_path = (*path, "document_id")
        raw_document_id = _stored_string(stored["document_id"], path=document_id_path)
        try:
            document_id = UUID(raw_document_id)
        except ValueError as exc:
            raise _StoredSelectionStructureError(
                "document_id must be a valid UUID string",
                path=document_id_path,
            ) from exc
        pages = _stored_tuple(stored["pages"], _stored_page, path=(*path, "pages"))
        if not pages:
            raise _StoredSelectionStructureError(
                "pages must not be empty", path=(*path, "pages")
            )
        title_value = stored["document_title"]
        if title_value is not None and not isinstance(title_value, str):
            raise _StoredSelectionStructureError(
                "document_title must be a string or null",
                path=(*path, "document_title"),
            )
        return ChatSelection.model_construct(
            _fields_set=keys,
            document_id=document_id,
            document_title=title_value,
            pages=pages,
            text=_stored_string(stored["selected_text"], path=(*path, "selected_text")),
            raw_pdf_text=None,
            source_offsets=None,
            sentence_indices=None,
            statements=None,
            selection_expansion=None,
        )
    except _StoredSelectionStructureError as exc:
        raise ChatSelectionDecodeError(
            "Stored compact chat selection is mechanically undecodable.",
            path=exc.path,
        ) from exc


def compact_chat_selections_from_storage(
    value: object,
    *,
    require_non_empty: bool = False,
) -> list[ChatSelection]:
    if not isinstance(value, list) or (require_non_empty and not value):
        raise ChatSelectionDecodeError(
            "Stored compact chat selections must be a"
            f"{' non-empty' if require_non_empty else ''} JSON array."
        )
    return [
        compact_chat_selection_from_storage(
            item,
            path=("selections", index),
        )
        for index, item in enumerate(value)
    ]


def compact_chat_selection_to_storage(
    selection: ChatSelection,
) -> CompactChatSelectionMetadata:
    """Project runtime selection facts to the four product-owned fields."""

    return {
        "document_id": str(selection.document_id),
        "document_title": selection.document_title,
        "selected_text": selection.text,
        "pages": [
            {
                "page_index": page.page_index,
                "rects": [
                    {"x0": rect.x0, "y0": rect.y0, "x1": rect.x1, "y1": rect.y1}
                    for rect in page.rects
                ],
            }
            for page in selection.pages
        ],
    }


def compact_chat_selections_to_storage(
    selections: Sequence[ChatSelection],
) -> list[CompactChatSelectionMetadata]:
    return [compact_chat_selection_to_storage(selection) for selection in selections]


def validate_selection_collection_limits(selection_texts: Sequence[str]) -> None:
    """Reject oversized ordered fresh selection collections without truncation."""

    if len(selection_texts) > MAX_SELECTION_COUNT:
        raise ValueError(f"selections must contain at most {MAX_SELECTION_COUNT} items")
    if any(len(text) > MAX_SELECTION_TEXT_CHARS for text in selection_texts):
        raise ValueError(
            "each selection text must contain at most "
            f"{MAX_SELECTION_TEXT_CHARS} characters"
        )
