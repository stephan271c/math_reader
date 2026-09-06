"""Immutable, user-owned quotations from a previous assistant response.

Locators index a completed text part, then UTF-16 offsets in its selectable
rendered text. The browser owns Markdown-to-rendered-text mapping; admission
authorizes the source part, without mistaking rendered offsets for Markdown.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal, cast
from uuid import UUID

from pydantic import (
    BaseModel,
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


class ChatAnnotation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: StrictStr = Field(min_length=1, max_length=128)
    source_message_id: UUID
    source_role: Literal["assistant"]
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


def chat_annotations_from_storage(value: object) -> tuple[ChatAnnotation, ...]:
    if (
        not isinstance(value, list)
        or not value
        or len(value) > MAX_CHAT_ANNOTATION_COUNT
    ):
        raise ValueError("Stored chat annotations must be a nonempty bounded array.")
    if any(
        not isinstance(item, dict) or set(item) != set(ChatAnnotation.model_fields)
        for item in value
    ):
        raise ValueError(
            "Stored chat annotations must contain the exact snapshot fields."
        )
    annotations = tuple(ChatAnnotation.model_validate(item) for item in value)
    if len({item.id for item in annotations}) != len(annotations):
        raise ValueError("Stored chat annotation IDs must be unique.")
    return annotations


def chat_annotations_to_storage(
    annotations: Sequence[ChatAnnotation],
) -> list[dict[str, object]]:
    return [
        cast(dict[str, object], item.model_dump(mode="json")) for item in annotations
    ]


def remap_chat_annotation_sources(
    annotations: Sequence[ChatAnnotation], message_id_map: Mapping[UUID, UUID]
) -> tuple[ChatAnnotation, ...]:
    return tuple(
        item.model_copy(
            update={
                "source_message_id": message_id_map.get(
                    item.source_message_id, item.source_message_id
                )
            }
        )
        for item in annotations
    )
