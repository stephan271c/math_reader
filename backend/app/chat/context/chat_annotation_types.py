"""Immutable, user-owned quotations from assistant responses or Markdown artifacts.

Locators index a completed text part, then UTF-16 offsets in its selectable
rendered text (artifacts have one body). The browser owns Markdown-to-rendered-text
mapping; admission authorizes the source without treating offsets as Markdown.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, cast
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    TypeAdapter,
    ConfigDict,
    Field,
    StrictStr,
    field_validator,
    model_validator,
)

MAX_CHAT_ANNOTATION_COUNT = 32
MAX_CHAT_ANNOTATION_TEXT_CHARS = 50_000
MAX_ATTACHMENT_COMMENT_CHARS = 20_000


class ChatAnnotationLocator(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    body_index: int = Field(strict=True, ge=0)
    start: int = Field(strict=True, ge=0)
    end: int = Field(strict=True, ge=1)

    @model_validator(mode="after")
    def require_nonempty_range(self) -> ChatAnnotationLocator:
        if self.end <= self.start:
            raise ValueError("chat annotation locator must have positive length")
        return self


class TextQuotation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: StrictStr = Field(min_length=1, max_length=128)
    selected_text: StrictStr = Field(
        min_length=1, max_length=MAX_CHAT_ANNOTATION_TEXT_CHARS
    )
    comment: StrictStr | None = Field(
        default=None, max_length=MAX_ATTACHMENT_COMMENT_CHARS
    )
    locator: ChatAnnotationLocator

    @field_validator("id", "selected_text")
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("chat annotation identity and quotation must not be blank")
        return value


class ChatAnnotation(TextQuotation):
    source_message_id: UUID
    source_role: Literal["assistant"]


class ArtifactAnnotation(TextQuotation):
    source_artifact_id: UUID
    source_role: Literal["artifact"]
    source_filename: StrictStr = Field(min_length=4, max_length=255)
    source_updated_at: AwareDatetime

    @model_validator(mode="after")
    def require_artifact_body(self) -> ArtifactAnnotation:
        if self.locator.body_index != 0:
            raise ValueError(
                "Artifact annotations must address the single Markdown body"
            )
        return self


TextAnnotation = Annotated[
    ChatAnnotation | ArtifactAnnotation, Field(discriminator="source_role")
]
_annotation_adapter = TypeAdapter(TextAnnotation)


def chat_annotations_from_storage(value: object) -> tuple[TextAnnotation, ...]:
    if (
        not isinstance(value, list)
        or not value
        or len(value) > MAX_CHAT_ANNOTATION_COUNT
    ):
        raise ValueError("Stored chat annotations must be a nonempty bounded array.")
    if any(
        not isinstance(item, dict)
        or set(item)
        != set(
            ArtifactAnnotation.model_fields
            if item.get("source_role") == "artifact"
            else ChatAnnotation.model_fields
        )
        for item in value
    ):
        raise ValueError(
            "Stored chat annotations must contain the exact snapshot fields."
        )
    annotations = tuple(_annotation_adapter.validate_python(item) for item in value)
    if len({item.id for item in annotations}) != len(annotations):
        raise ValueError("Stored chat annotation IDs must be unique.")
    return annotations


def chat_annotations_to_storage(
    annotations: Sequence[TextAnnotation],
) -> list[dict[str, object]]:
    return [
        cast(dict[str, object], item.model_dump(mode="json")) for item in annotations
    ]


def remap_chat_annotation_sources(
    annotations: Sequence[TextAnnotation], message_id_map: Mapping[UUID, UUID]
) -> tuple[TextAnnotation, ...]:
    return tuple(
        item.model_copy(
            update={
                "source_message_id": message_id_map.get(
                    item.source_message_id, item.source_message_id
                )
            }
        )
        if isinstance(item, ChatAnnotation)
        else item
        for item in annotations
    )
