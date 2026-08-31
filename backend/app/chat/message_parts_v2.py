"""Frozen DTOs for durable chat message-parts schema version 2.

Version 2 is the first layout that separates bounded application part identity
from opaque provider tool-call correlation and stores that correlation explicitly
on structured data artifacts.  Common immutable shapes are reused from the frozen
v1 module; no DTO imports or inherits from mutable live ``Assistant*`` models.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, StrictStr, TypeAdapter, model_validator

from app.chat.message_parts_v1 import (
    PartId,
    StoredExternalSourceToolDisplayDataV1,
    StoredProjectDocumentsDisplayDataV1,
    StoredRagSourcesDataV1,
    StoredReadFileDisplayDataV1,
    StoredReasoningPart,
    StoredStatementMentionAnnotationsPart,
    StoredStatementSearchSourceDataV1,
    StoredTextPart,
    StoredToolInputSummaryV1,
    StoredToolPartType,
    StoredValueV1,
)


class StoredValueV2(StoredValueV1):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=False)


class StoredPartV2(StoredValueV2):
    id: PartId

    @model_validator(mode="after")
    def require_stripped_id(self) -> StoredPartV2:
        if self.id != self.id.strip():
            raise ValueError("message part IDs must be stripped")
        return self


class StoredToolPartV2(StoredPartV2):
    type: StoredToolPartType
    # Provider correlation is opaque in v2: preserve it byte-for-byte and never
    # reuse it as the bounded application-owned ``id`` above.
    tool_call_id: Annotated[StrictStr, Field(min_length=1)]
    title: StrictStr
    input: StoredToolInputSummaryV1


class StoredToolOutputPartV2(StoredToolPartV2):
    state: Literal["completed"]


class StoredToolErrorPartV2(StoredToolPartV2):
    state: Literal["failed"]
    error_text: Annotated[StrictStr, Field(min_length=1, max_length=200)]


class StoredProjectDocumentsDisplayDataV2(StoredProjectDocumentsDisplayDataV1):
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="toolCallId",
    )


class StoredReadFileDisplayDataV2(StoredReadFileDisplayDataV1):
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="toolCallId",
    )


class StoredStatementSearchSourceDataV2(StoredStatementSearchSourceDataV1):
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="toolCallId",
    )


class StoredRagSourcesDataV2(StoredRagSourcesDataV1):
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="toolCallId",
    )


class StoredExternalSourceToolDisplayDataV2(StoredExternalSourceToolDisplayDataV1):
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="toolCallId",
    )


class StoredStatementSearchSourcePartV2(StoredPartV2):
    type: Literal["data-statement-search-source"]
    data: StoredStatementSearchSourceDataV2


class StoredRagSourcesPartV2(StoredPartV2):
    type: Literal["data-rag-sources"]
    data: StoredRagSourcesDataV2


class StoredReadFileResultPartV2(StoredPartV2):
    type: Literal["data-read-file-result"]
    data: StoredReadFileDisplayDataV2


class StoredProjectDocumentsResultPartV2(StoredPartV2):
    type: Literal["data-project-documents-result"]
    data: StoredProjectDocumentsDisplayDataV2


class StoredExternalSourceToolResultPartV2(StoredPartV2):
    type: Literal["data-external-source-tool-result"]
    data: StoredExternalSourceToolDisplayDataV2


StoredToolPartUnionV2 = Annotated[
    StoredToolOutputPartV2 | StoredToolErrorPartV2,
    Field(discriminator="state"),
]

MessagePartV2 = Annotated[
    StoredTextPart
    | StoredReasoningPart
    | StoredToolPartUnionV2
    | StoredStatementSearchSourcePartV2
    | StoredRagSourcesPartV2
    | StoredReadFileResultPartV2
    | StoredProjectDocumentsResultPartV2
    | StoredExternalSourceToolResultPartV2
    | StoredStatementMentionAnnotationsPart,
    Field(union_mode="left_to_right"),
]


class MessagePartsDocumentV2(StoredValueV2):
    """Current durable product transcript representation."""

    schema_version: Literal[2]
    parts: tuple[MessagePartV2, ...] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def require_exact_integer_version(cls, value: object) -> object:
        if isinstance(value, Mapping):
            version = value.get("schema_version")
            if isinstance(version, bool) or not isinstance(version, int):
                raise TypeError("message parts schema version must be an integer")
        return value

    @model_validator(mode="after")
    def validate_owned_references(self) -> MessagePartsDocumentV2:
        ids = [part.id for part in self.parts]
        if len(ids) != len(set(ids)):
            raise ValueError("message part IDs must be unique within their message")
        text_lengths = {
            part.id: len(part.text.encode("utf-16-le")) // 2
            for part in self.parts
            if isinstance(part, StoredTextPart)
        }
        annotations = [
            part
            for part in self.parts
            if isinstance(part, StoredStatementMentionAnnotationsPart)
        ]
        if len(annotations) > 1 or (
            annotations and self.parts[-1] is not annotations[0]
        ):
            raise ValueError("statement annotations must be the final unique part")
        for annotation in annotations:
            for occurrence in annotation.data.occurrences:
                length = text_lengths.get(occurrence.text_part_id)
                if length is None:
                    raise ValueError(
                        "statement mention references an unknown text part"
                    )
                if occurrence.end_utf16 > length:
                    raise ValueError("statement mention interval exceeds its text part")
        return self


MESSAGE_PART_V2_ADAPTER = TypeAdapter(MessagePartV2)
