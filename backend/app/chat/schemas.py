"""Request and response schemas for the chat HTTP boundary.

These models preserve the client payload shape while projecting selection data
into app-owned context contracts used by chat runs.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    field_validator,
    model_validator,
)
from pydantic.experimental.missing_sentinel import MISSING

from app.chat.context.selection_types import (
    MAX_SELECTION_TEXT_CHARS,
    ChatSelectionPage,
    ChatSelectionRect,
    validate_selection_collection_limits,
)
from app.chat.context.chat_annotation_types import (
    TextAnnotation,
    MAX_CHAT_ANNOTATION_COUNT,
    MAX_ATTACHMENT_COMMENT_CHARS,
)
from app.chat.enums import ChatMessageRole
from app.chat.context.snapshot import (
    ChatContextRead,
    ChatContextSnapshot,
    ChatContextUnavailable,
)
from app.chat.public_metadata import (
    BoundedAssistantDurationMs,
    PublicChatSelection,
    PublicCitationContext,
    PublicTextPart,
    PublicUiPart,
)
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.search import CHAT_THREAD_SEARCH_EXCERPT_MAX_CHARS
from app.llm_registry.contracts import ProviderModelRef
from app.llm_registry.schemas import ProviderModelRefSchema
from app.core.schemas import ORMModel
from doc_processing.llm_io.reasoning import ReasoningEffort

ThreadTitle = Annotated[str, Field(min_length=1, max_length=255)]
PositivePageNumber = Annotated[int, Field(strict=True, ge=1)]
MAX_HUMAN_MESSAGE_CHARS = 20_000
HumanMessageText = Annotated[
    str,
    Field(max_length=MAX_HUMAN_MESSAGE_CHARS),
]


class ChatThreadUpdate(BaseModel):
    title: ThreadTitle

    @field_validator("title", mode="before")
    @classmethod
    def normalize_title(cls, value: object) -> object:
        if isinstance(value, str):
            return " ".join(value.strip().split())
        return value


class _ChatThreadWorkspaceStateCore(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    open_document_ids: list[UUID] = Field(alias="openDocumentIds")
    active_document_id: UUID | None = Field(alias="activeDocumentId")
    page_by_document_id: dict[UUID, PositivePageNumber] = Field(
        alias="pageByDocumentId"
    )


class ChatThreadWorkspaceStateUpdate(_ChatThreadWorkspaceStateCore):
    pass


class ChatThreadWorkspaceStateRead(_ChatThreadWorkspaceStateCore):
    pass


class ChatThreadSummaryRead(ORMModel):
    id: UUID
    project_id: UUID
    title: str
    updated_at: datetime


class ChatThreadSearchResultRead(BaseModel):
    """Closed command-modal projection for one distinct conversation."""

    model_config = ConfigDict(extra="forbid")

    thread_id: UUID
    project_id: UUID
    project_name: str
    title: str
    updated_at: datetime
    winning_message_id: UUID | None
    winning_message_role: ChatMessageRole | None
    winning_message_index: Annotated[int, Field(ge=0)] | None
    excerpt: (
        Annotated[
            str,
            Field(max_length=CHAT_THREAD_SEARCH_EXCERPT_MAX_CHARS),
        ]
        | None
    )


class ChatThreadDetailRead(ORMModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    project_id: UUID
    title: str
    workspace_state: ChatThreadWorkspaceStateRead = Field(alias="workspaceState")
    updated_at: datetime


class ChatThreadRenameRead(ORMModel):
    id: UUID
    title: str
    updated_at: datetime


class ChatHumanHistoryMessageRead(BaseModel):
    """Consumer-shaped human history row with ordered application parts."""

    model_config = ConfigDict(extra="forbid")

    id: UUID
    role: Literal["human"]
    checkpoint_actions: Literal["none"] | MISSING = Field(
        default=MISSING,
        description="Omitted for owned turns; none disables edit and retry.",
    )
    parts: Annotated[list[PublicTextPart], Field(min_length=1, max_length=1)]
    selections: list[PublicChatSelection] | MISSING = MISSING
    chat_annotations: list[TextAnnotation] | MISSING = MISSING


class ChatAssistantHistoryMessageRead(BaseModel):
    """Consumer-shaped assistant history row with ordered UI parts only."""

    model_config = ConfigDict(extra="forbid")

    id: UUID
    role: Literal["ai"]
    checkpoint_actions: Literal["none", "fork"] | MISSING = Field(
        default=MISSING,
        description=(
            "Omitted for owned turns; fork allows only another fork; "
            "none disables checkpoint actions."
        ),
    )
    parts: list[PublicUiPart] = Field(min_length=1)
    citation_context: PublicCitationContext | MISSING = MISSING
    activity_segment_durations_ms: list[BoundedAssistantDurationMs] | MISSING = Field(
        default=MISSING,
        min_length=1,
    )
    context_snapshot: ChatContextSnapshot | MISSING = MISSING


class ChatContextReadRoot(RootModel[ChatContextRead]):
    root: Annotated[
        ChatContextSnapshot | ChatContextUnavailable,
        Field(discriminator="status"),
    ]


ChatHistoryMessageRead = Annotated[
    ChatHumanHistoryMessageRead | ChatAssistantHistoryMessageRead,
    Field(discriminator="role"),
]


class ChatHistoryPageRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_revision: int = Field(ge=0)
    messages: list[ChatHistoryMessageRead]
    has_more: bool
    next_cursor: str | None


class ChatThreadObservation(BaseModel):
    """Complete current canonical and process-local state for one thread."""

    model_config = ConfigDict(extra="forbid")

    canonical_revision: int = Field(ge=0)
    activity: Literal["idle", "running"]


class ActiveSelectionRectRequest(ChatSelectionRect):
    pass


class ActiveSelectionPageRequest(ChatSelectionPage):
    """Selection rectangles grouped by zero-based PDF page index."""

    rects: tuple[ActiveSelectionRectRequest, ...] = Field(min_length=1)


class ActiveSelectionRequest(BaseModel):
    """Compact resolved selection carried into chat context generation."""

    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    pages: list[ActiveSelectionPageRequest] = Field(min_length=1)
    text: str = Field(min_length=1, max_length=MAX_SELECTION_TEXT_CHARS)
    selected_text: str | None = Field(
        default=None, min_length=1, max_length=MAX_SELECTION_TEXT_CHARS
    )
    comment: str | None = Field(default=None, max_length=MAX_ATTACHMENT_COMMENT_CHARS)

    @field_validator("text", "selected_text")
    @classmethod
    def reject_blank_required_text(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("selection text fields must not be blank")
        return value


class ChatThreadCreate(BaseModel):
    """Create an empty thread with its initial workspace state."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    title: ThreadTitle
    workspace_state: ChatThreadWorkspaceStateUpdate | None = Field(
        default=None,
        alias="workspaceState",
    )

    @field_validator("title", mode="before")
    @classmethod
    def normalize_title(cls, value: object) -> object:
        if isinstance(value, str):
            return " ".join(value.strip().split())
        return value


class _AgentRuntimeOverrideRequest(BaseModel):
    """Secret-free registry route requested for one admitted action."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    model_route: ProviderModelRefSchema | None = Field(default=None, alias="modelRoute")
    reasoning_effort: ReasoningEffort | None = Field(
        default=None, alias="reasoningEffort"
    )

    @property
    def agent_runtime_override(self) -> AgentRuntimeOverride:
        """Return runtime settings admitted with this request."""

        route = self.model_route
        return AgentRuntimeOverride(
            route_ref=(
                None
                if route is None
                else ProviderModelRef(
                    provider_slug=route.provider_slug,
                    remote_model_id=route.remote_model_id,
                )
            ),
            reasoning_effort=self.reasoning_effort,
        )


class _SelectionChatRuntimeContextRequest(_AgentRuntimeOverrideRequest):
    """Runtime context for operations carrying ordered human selections."""

    selections: list[ActiveSelectionRequest]

    @field_validator("selections")
    @classmethod
    def validate_selection_limits(
        cls, value: list[ActiveSelectionRequest]
    ) -> list[ActiveSelectionRequest]:
        validate_selection_collection_limits([selection.text for selection in value])
        return value


class ChatStreamSubmitRequest(_SelectionChatRuntimeContextRequest):
    """Minimal command for one new human turn."""

    selections: list[ActiveSelectionRequest] = Field(default_factory=list)
    chat_annotations: list[TextAnnotation] = Field(
        default_factory=list, max_length=MAX_CHAT_ANNOTATION_COUNT
    )
    command: Literal["submit"]
    text: HumanMessageText
    workspace_state: ChatThreadWorkspaceStateUpdate = Field(alias="workspaceState")

    @model_validator(mode="after")
    def require_nonempty_submission(self) -> ChatStreamSubmitRequest:
        if not self.text.strip() and not self.selections and not self.chat_annotations:
            raise ValueError("submitted message must contain text or attachments")
        if len({item.id for item in self.chat_annotations}) != len(
            self.chat_annotations
        ):
            raise ValueError("chat annotation IDs must be unique")
        return self


class ChatStreamEditRequest(_AgentRuntimeOverrideRequest):
    """Minimal command for replacing the latest canonical human turn."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    command: Literal["edit"]
    target_message_id: UUID = Field(alias="targetMessageId")
    text: HumanMessageText
    workspace_state: ChatThreadWorkspaceStateUpdate = Field(alias="workspaceState")

    # Empty edits are admitted only if the target's canonical attachment
    # snapshots make the resulting turn nonempty. The service owns those facts.


class ChatStreamRegenerateRequest(_AgentRuntimeOverrideRequest):
    """Reload or Retry request targeting one stable application message."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    command: Literal["regenerate"]
    target_message_id: UUID = Field(alias="targetMessageId")


class ChatStreamRequest(
    RootModel[
        Annotated[
            ChatStreamSubmitRequest
            | ChatStreamEditRequest
            | ChatStreamRegenerateRequest,
            Field(discriminator="command"),
        ]
    ]
):
    """Closed command union for one process-owned chat stream."""


class ChatForkRequest(BaseModel):
    """Current reader snapshot installed on a conversation fork."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    workspace_state: ChatThreadWorkspaceStateUpdate = Field(alias="workspaceState")
