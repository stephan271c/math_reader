"""Human chat-message metadata and ephemeral stream metadata."""

from __future__ import annotations

from typing import Annotated, NotRequired, TypedDict, cast

from pydantic import BaseModel, ConfigDict, Field, StrictInt

from app.chat.context.assistant_metadata import MAX_ASSISTANT_ACTIVITY_DURATION_MS
from app.chat.context.snapshot import ChatContextSnapshot
from app.chat.context.chat_annotation_types import (
    TextAnnotation,
    chat_annotations_from_storage,
    chat_annotations_to_storage,
)

from app.chat.context.selection_types import (
    ChatSelection,
    ChatSelectionDecodeError,
    CompactChatSelectionMetadata,
    compact_chat_selections_from_storage,
    compact_chat_selections_to_storage,
)


class CitationContextMetadata(TypedDict):
    current_pdf_document_id: str | None


class StreamMessageMetadata(TypedDict, total=False):
    """Ephemeral presentation context that is not owned by stream identity."""

    citation_context: NotRequired[CitationContextMetadata]
    activity_segment_durations_ms: NotRequired[
        Annotated[
            list[
                Annotated[
                    StrictInt,
                    Field(ge=0, le=MAX_ASSISTANT_ACTIVITY_DURATION_MS),
                ]
            ],
            Field(min_length=1),
        ]
    ]
    context_snapshot: NotRequired[ChatContextSnapshot]


class HumanChatMessageMetadata(BaseModel):
    """Canonical metadata written only for a human chat message."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    selections: tuple[ChatSelection, ...] = ()
    chat_annotations: tuple[TextAnnotation, ...] = ()


class HumanChatMessageMetadataDecodeError(ValueError):
    """Raised when one current human SQL metadata value is noncanonical."""


def human_metadata_from_storage(
    value: object,
) -> HumanChatMessageMetadata | None:
    """Decode the sole nullable current human-message metadata representation."""

    if value is None:
        return None
    if (
        not isinstance(value, dict)
        or not value
        or not set(value) <= {"selections", "chat_annotations"}
    ):
        raise HumanChatMessageMetadataDecodeError(
            "Current human metadata must be null or contain only attachment collections."
        )
    try:
        selections = (
            compact_chat_selections_from_storage(
                value["selections"],
                require_non_empty=True,
            )
            if "selections" in value
            else []
        )
        annotations = (
            chat_annotations_from_storage(value["chat_annotations"])
            if "chat_annotations" in value
            else ()
        )
    except (ChatSelectionDecodeError, ValueError) as exc:
        raise HumanChatMessageMetadataDecodeError(
            "Current human attachments are mechanically undecodable."
        ) from exc
    return HumanChatMessageMetadata.model_construct(
        selections=tuple(selections), chat_annotations=annotations
    )


def human_metadata_to_storage(
    metadata: HumanChatMessageMetadata,
) -> dict[str, object]:
    value: dict[str, object] = {}
    if metadata.selections:
        value["selections"] = cast(
            list[CompactChatSelectionMetadata],
            compact_chat_selections_to_storage(metadata.selections),
        )
    if metadata.chat_annotations:
        value["chat_annotations"] = chat_annotations_to_storage(
            metadata.chat_annotations
        )
    if not value:
        raise ValueError("Empty human metadata must be stored as null.")
    return value


__all__ = [
    "CitationContextMetadata",
    "HumanChatMessageMetadata",
    "HumanChatMessageMetadataDecodeError",
    "StreamMessageMetadata",
    "human_metadata_from_storage",
    "human_metadata_to_storage",
]
