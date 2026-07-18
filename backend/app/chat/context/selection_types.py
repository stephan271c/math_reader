"""Canonical immutable chat selection snapshots and their JSON codec."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import TYPE_CHECKING, Annotated, Final, NotRequired, TypedDict
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from app.documents.schemas import SelectionMarkdownLocation, SelectionOffsetRange
from app.selection.geometry import StrictSelectionRect
from app.selection.sentence_indices import SentenceIndex

if TYPE_CHECKING:
    from app.chat.schemas import ActiveSelectionRequest


# A normal excerpt is small, but a user may intentionally attach context from
# several documents. These limits keep the generated prompt bounded without
# constraining ordinary multi-document use.
MAX_SELECTION_COUNT: Final = 32
MAX_SELECTION_TEXT_CHARS: Final = 50_000
MAX_SELECTION_PAGES_BODY_CHARS: Final = 500
MAX_SELECTION_STATEMENTS_BODY_CHARS: Final = 2_000

StrictStatementIndex = Annotated[int, Field(strict=True)]
_STORED_METADATA_CONTEXT_KEY = "stored_chat_selection_metadata"


class ChatSelectionRectSnapshotMetadata(TypedDict):
    x0: float
    y0: float
    x1: float
    y1: float


class ChatSelectionPageSnapshotMetadata(TypedDict):
    page_index: int
    rects: list[ChatSelectionRectSnapshotMetadata]


class ChatSelectionOffsetSnapshotMetadata(TypedDict):
    start: int | None
    end: int | None


class ChatSelectionMarkdownLocationSnapshotMetadata(TypedDict):
    start_line: int | None
    end_line: int | None
    start_offset: int | None
    end_offset: int | None


class ChatSelectionStatementLabelSnapshotMetadata(TypedDict):
    kind: str
    type: str
    label: str


class ChatSelectionStatementSnapshotMetadata(TypedDict):
    statement_index: int
    name: str
    statement_type: NotRequired[str]
    author_label: NotRequired[str]
    system_number: NotRequired[str]
    labels: NotRequired[list[ChatSelectionStatementLabelSnapshotMetadata]]
    references: NotRequired[list[int]]
    used_by: NotRequired[list[int]]
    reference_names: NotRequired[list[str]]
    used_by_names: NotRequired[list[str]]
    matched_parts: NotRequired[list[str]]
    coverage: NotRequired[float]
    markdown_location: NotRequired[ChatSelectionMarkdownLocationSnapshotMetadata]
    proof_markdown_location: NotRequired[ChatSelectionMarkdownLocationSnapshotMetadata]


class ChatSelectionExpansionSnapshotMetadata(TypedDict):
    original_offsets: ChatSelectionOffsetSnapshotMetadata
    expanded_offsets: ChatSelectionOffsetSnapshotMetadata
    threshold: float
    expanded_statement_indices: list[SentenceIndex]
    expanded_statement_names: NotRequired[list[str]]


class ChatSelectionSnapshotMetadata(TypedDict):
    document_id: str
    pages: list[ChatSelectionPageSnapshotMetadata]
    text: str
    document_title: NotRequired[str]
    raw_pdf_text: NotRequired[str]
    source_offsets: NotRequired[ChatSelectionOffsetSnapshotMetadata]
    sentence_indices: NotRequired[list[SentenceIndex]]
    statements: NotRequired[list[ChatSelectionStatementSnapshotMetadata]]
    selection_expansion: NotRequired[ChatSelectionExpansionSnapshotMetadata]


class ChatSelectionSnapshotDecodeError(ValueError):
    """Raised when canonical stored selection metadata cannot be hydrated."""


class ChatSelectionRectSnapshot(StrictSelectionRect):
    """Immutable positive-area PDF rectangle in a selection snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    def to_metadata(self) -> ChatSelectionRectSnapshotMetadata:
        return {
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
        }


class ChatSelectionPageSnapshot(BaseModel):
    """Immutable selection geometry grouped by zero-based PDF page index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    page_index: int = Field(strict=True, ge=0)
    rects: tuple[ChatSelectionRectSnapshot, ...] = Field(min_length=1)

    def to_metadata(self) -> ChatSelectionPageSnapshotMetadata:
        return {
            "page_index": self.page_index,
            "rects": [rect.to_metadata() for rect in self.rects],
        }


class ChatSelectionOffsetSnapshot(SelectionOffsetRange):
    """Immutable nullable pair of source offsets."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    def to_metadata(self) -> ChatSelectionOffsetSnapshotMetadata:
        return {"start": self.start, "end": self.end}


class ChatSelectionMarkdownLocationSnapshot(SelectionMarkdownLocation):
    """Immutable statement/proof markdown location snapshot."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # The pre-snapshot canonical writer recursively excluded null values, so
    # historical nullable locations may be stored as partial objects or `{}`.
    start_line: int | None = None
    end_line: int | None = None
    start_offset: int | None = None
    end_offset: int | None = None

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

    def to_metadata(self) -> ChatSelectionMarkdownLocationSnapshotMetadata:
        return {
            "start_line": self.start_line,
            "end_line": self.end_line,
            "start_offset": self.start_offset,
            "end_offset": self.end_offset,
        }


class ChatSelectionStatementLabelSnapshot(BaseModel):
    """Immutable canonical lookup label copied into statement history."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: str
    type: str
    label: str

    def to_metadata(self) -> ChatSelectionStatementLabelSnapshotMetadata:
        return {"kind": self.kind, "type": self.type, "label": self.label}


def _reject_present_null_stored_fields(
    value: object,
    info: ValidationInfo,
    *,
    optional_fields: frozenset[str],
) -> object:
    if not info.context or not info.context.get(_STORED_METADATA_CONTEXT_KEY):
        return value
    if not isinstance(value, Mapping):
        return value
    null_fields = sorted(
        field for field in optional_fields if field in value and value[field] is None
    )
    if null_fields:
        raise ValueError(
            "canonical stored optional fields must be omitted instead of null: "
            + ", ".join(null_fields)
        )
    return value


class ChatSelectionStatementSnapshot(BaseModel):
    """Historical presentation snapshot for one selected statement."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    statement_index: StrictStatementIndex
    name: str
    statement_type: str | None = None
    author_label: str | None = None
    system_number: str | None = None
    labels: tuple[ChatSelectionStatementLabelSnapshot, ...] | None = None
    references: tuple[StrictStatementIndex, ...] | None = None
    used_by: tuple[StrictStatementIndex, ...] | None = None
    reference_names: tuple[str, ...] | None = None
    used_by_names: tuple[str, ...] | None = None
    matched_parts: tuple[str, ...] | None = None
    coverage: float | None = None
    markdown_location: ChatSelectionMarkdownLocationSnapshot | None = None
    proof_markdown_location: ChatSelectionMarkdownLocationSnapshot | None = None

    @field_validator("coverage", mode="before")
    @classmethod
    def reject_coerced_coverage(cls, value: object) -> object:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int | float)
        ):
            raise ValueError("selection statement coverage must be a number or null")
        return value

    @model_validator(mode="before")
    @classmethod
    def reject_present_null_stored_fields(
        cls,
        value: object,
        info: ValidationInfo,
    ) -> object:
        return _reject_present_null_stored_fields(
            value,
            info,
            optional_fields=frozenset(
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
            ),
        )

    def to_metadata(self) -> ChatSelectionStatementSnapshotMetadata:
        metadata: ChatSelectionStatementSnapshotMetadata = {
            "statement_index": self.statement_index,
            "name": self.name,
        }
        if self.statement_type is not None:
            metadata["statement_type"] = self.statement_type
        if self.author_label is not None:
            metadata["author_label"] = self.author_label
        if self.system_number is not None:
            metadata["system_number"] = self.system_number
        if self.labels is not None:
            metadata["labels"] = [label.to_metadata() for label in self.labels]
        if self.references is not None:
            metadata["references"] = list(self.references)
        if self.used_by is not None:
            metadata["used_by"] = list(self.used_by)
        if self.reference_names is not None:
            metadata["reference_names"] = list(self.reference_names)
        if self.used_by_names is not None:
            metadata["used_by_names"] = list(self.used_by_names)
        if self.matched_parts is not None:
            metadata["matched_parts"] = list(self.matched_parts)
        if self.coverage is not None:
            metadata["coverage"] = self.coverage
        if self.markdown_location is not None:
            metadata["markdown_location"] = self.markdown_location.to_metadata()
        if self.proof_markdown_location is not None:
            metadata["proof_markdown_location"] = (
                self.proof_markdown_location.to_metadata()
            )
        return metadata


class ChatSelectionExpansionSnapshot(BaseModel):
    """Immutable statement-expansion metadata for one selection."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_offsets: ChatSelectionOffsetSnapshot
    expanded_offsets: ChatSelectionOffsetSnapshot
    threshold: float
    expanded_statement_indices: tuple[SentenceIndex, ...]
    expanded_statement_names: tuple[str, ...] | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_present_null_stored_fields(
        cls,
        value: object,
        info: ValidationInfo,
    ) -> object:
        return _reject_present_null_stored_fields(
            value,
            info,
            optional_fields=frozenset({"expanded_statement_names"}),
        )

    @field_validator("threshold", mode="before")
    @classmethod
    def reject_invalid_threshold(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("selection expansion threshold must be a finite number")
        if not math.isfinite(float(value)):
            raise ValueError("selection expansion threshold must be finite")
        return value

    def to_metadata(self) -> ChatSelectionExpansionSnapshotMetadata:
        metadata: ChatSelectionExpansionSnapshotMetadata = {
            "original_offsets": self.original_offsets.to_metadata(),
            "expanded_offsets": self.expanded_offsets.to_metadata(),
            "threshold": self.threshold,
            "expanded_statement_indices": list(self.expanded_statement_indices),
        }
        if self.expanded_statement_names is not None:
            metadata["expanded_statement_names"] = list(self.expanded_statement_names)
        return metadata


class ChatSelectionSnapshot(BaseModel):
    """Canonical immutable selection-time context attached to a human message."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: UUID
    document_title: str | None = None
    pages: tuple[ChatSelectionPageSnapshot, ...] = Field(min_length=1)
    text: str
    raw_pdf_text: str | None = None
    source_offsets: ChatSelectionOffsetSnapshot | None = None
    sentence_indices: tuple[SentenceIndex, ...] | None = None
    statements: tuple[ChatSelectionStatementSnapshot, ...] | None = None
    selection_expansion: ChatSelectionExpansionSnapshot | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_present_null_stored_fields(
        cls,
        value: object,
        info: ValidationInfo,
    ) -> object:
        return _reject_present_null_stored_fields(
            value,
            info,
            optional_fields=frozenset(
                {
                    "document_title",
                    "raw_pdf_text",
                    "source_offsets",
                    "sentence_indices",
                    "statements",
                    "selection_expansion",
                }
            ),
        )

    @classmethod
    def from_active_selection_request(
        cls,
        request: ActiveSelectionRequest,
    ) -> ChatSelectionSnapshot:
        """Freeze one already validated HTTP selection request."""

        return cls(
            document_id=request.document_id,
            document_title=request.document_title,
            pages=tuple(
                ChatSelectionPageSnapshot(
                    page_index=page.page_index,
                    rects=tuple(
                        ChatSelectionRectSnapshot(
                            x0=rect.x0,
                            y0=rect.y0,
                            x1=rect.x1,
                            y1=rect.y1,
                        )
                        for rect in page.rects
                    ),
                )
                for page in request.pages
            ),
            text=request.text,
            raw_pdf_text=request.raw_pdf_text,
            source_offsets=(
                ChatSelectionOffsetSnapshot(
                    start=request.source_offsets.start,
                    end=request.source_offsets.end,
                )
                if request.source_offsets is not None
                else None
            ),
            sentence_indices=(
                tuple(request.sentence_indices)
                if request.sentence_indices is not None
                else None
            ),
            statements=(
                tuple(
                    ChatSelectionStatementSnapshot(
                        statement_index=statement.statement_index,
                        name=statement.name,
                        statement_type=statement.statement_type,
                        author_label=statement.author_label,
                        system_number=statement.system_number,
                        labels=(
                            tuple(
                                ChatSelectionStatementLabelSnapshot(
                                    kind=label.kind,
                                    type=label.type,
                                    label=label.label,
                                )
                                for label in statement.labels
                            )
                            if "labels" in statement.model_fields_set
                            else None
                        ),
                        references=(
                            tuple(statement.references)
                            if "references" in statement.model_fields_set
                            else None
                        ),
                        used_by=(
                            tuple(statement.used_by)
                            if "used_by" in statement.model_fields_set
                            else None
                        ),
                        reference_names=(
                            tuple(statement.reference_names)
                            if "reference_names" in statement.model_fields_set
                            else None
                        ),
                        used_by_names=(
                            tuple(statement.used_by_names)
                            if "used_by_names" in statement.model_fields_set
                            else None
                        ),
                        matched_parts=(
                            tuple(statement.matched_parts)
                            if "matched_parts" in statement.model_fields_set
                            else None
                        ),
                        coverage=statement.coverage,
                        markdown_location=(
                            ChatSelectionMarkdownLocationSnapshot(
                                start_line=statement.markdown_location.start_line,
                                end_line=statement.markdown_location.end_line,
                                start_offset=statement.markdown_location.start_offset,
                                end_offset=statement.markdown_location.end_offset,
                            )
                            if "markdown_location" in statement.model_fields_set
                            else None
                        ),
                        proof_markdown_location=(
                            ChatSelectionMarkdownLocationSnapshot(
                                start_line=(
                                    statement.proof_markdown_location.start_line
                                ),
                                end_line=statement.proof_markdown_location.end_line,
                                start_offset=(
                                    statement.proof_markdown_location.start_offset
                                ),
                                end_offset=(
                                    statement.proof_markdown_location.end_offset
                                ),
                            )
                            if "proof_markdown_location" in statement.model_fields_set
                            else None
                        ),
                    )
                    for statement in request.statements
                )
                if request.statements is not None
                else None
            ),
            selection_expansion=(
                ChatSelectionExpansionSnapshot(
                    original_offsets=ChatSelectionOffsetSnapshot(
                        start=request.selection_expansion.original_offsets.start,
                        end=request.selection_expansion.original_offsets.end,
                    ),
                    expanded_offsets=ChatSelectionOffsetSnapshot(
                        start=request.selection_expansion.expanded_offsets.start,
                        end=request.selection_expansion.expanded_offsets.end,
                    ),
                    threshold=request.selection_expansion.threshold,
                    expanded_statement_indices=tuple(
                        request.selection_expansion.expanded_statement_indices
                    ),
                    expanded_statement_names=(
                        tuple(request.selection_expansion.expanded_statement_names)
                        if "expanded_statement_names"
                        in request.selection_expansion.model_fields_set
                        else None
                    ),
                )
                if request.selection_expansion is not None
                else None
            ),
        )

    @classmethod
    def from_metadata(
        cls,
        metadata: Mapping[str, object],
    ) -> ChatSelectionSnapshot:
        """Mechanically hydrate one canonical stored selection mapping."""

        try:
            return cls.model_validate(
                dict(metadata),
                context={_STORED_METADATA_CONTEXT_KEY: True},
            )
        except ValidationError as exc:
            raise ChatSelectionSnapshotDecodeError(
                "Stored chat selection metadata is mechanically undecodable."
            ) from exc

    def with_document_title(self, document_title: str | None) -> ChatSelectionSnapshot:
        """Return the same immutable snapshot with a trusted title projection."""

        return self.model_copy(update={"document_title": document_title})

    def to_metadata(self) -> ChatSelectionSnapshotMetadata:
        """Serialize the canonical persisted/model-visible JSON representation."""

        metadata: ChatSelectionSnapshotMetadata = {
            "document_id": str(self.document_id),
            "pages": [page.to_metadata() for page in self.pages],
            "text": self.text,
        }
        if self.document_title is not None:
            metadata["document_title"] = self.document_title
        if self.raw_pdf_text is not None:
            metadata["raw_pdf_text"] = self.raw_pdf_text
        if self.source_offsets is not None:
            metadata["source_offsets"] = self.source_offsets.to_metadata()
        if self.sentence_indices is not None:
            metadata["sentence_indices"] = list(self.sentence_indices)
        if self.statements is not None:
            metadata["statements"] = [
                statement.to_metadata() for statement in self.statements
            ]
        if self.selection_expansion is not None:
            metadata["selection_expansion"] = self.selection_expansion.to_metadata()
        return metadata


def hydrate_chat_selection_snapshots(
    value: object,
    *,
    require_non_empty: bool = False,
) -> list[ChatSelectionSnapshot]:
    """Hydrate one complete canonical stored selection collection."""

    if not isinstance(value, list) or (require_non_empty and not value):
        raise ChatSelectionSnapshotDecodeError(
            "Stored chat selection collection must be a"
            f"{' non-empty' if require_non_empty else ''} JSON array."
        )
    snapshots: list[ChatSelectionSnapshot] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ChatSelectionSnapshotDecodeError(
                f"Stored chat selection member {index} must be a JSON object."
            )
        try:
            snapshots.append(ChatSelectionSnapshot.from_metadata(item))
        except ChatSelectionSnapshotDecodeError as exc:
            raise ChatSelectionSnapshotDecodeError(
                f"Stored chat selection member {index} is mechanically undecodable."
            ) from exc
    return snapshots


def chat_selection_snapshots_to_metadata(
    selections: Sequence[ChatSelectionSnapshot],
) -> list[ChatSelectionSnapshotMetadata]:
    """Serialize an ordered snapshot collection at a JSON boundary."""

    return [selection.to_metadata() for selection in selections]


def validate_selection_collection_limits(selection_texts: Sequence[str]) -> None:
    """Reject oversized ordered fresh selection collections without truncation."""

    if len(selection_texts) > MAX_SELECTION_COUNT:
        raise ValueError(f"selections must contain at most {MAX_SELECTION_COUNT} items")
    if any(len(text) > MAX_SELECTION_TEXT_CHARS for text in selection_texts):
        raise ValueError(
            "each selection text must contain at most "
            f"{MAX_SELECTION_TEXT_CHARS} characters"
        )
