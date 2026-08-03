"""Request and response schemas for the chat HTTP boundary.

These models preserve the client payload shape while projecting selection data
into app-owned context contracts used by chat runs.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    RootModel,
    ValidationInfo,
    field_validator,
)
from pydantic.experimental.missing_sentinel import MISSING

from app.chat.context.selection_types import (
    MAX_SELECTION_TEXT_CHARS,
    ChatSelectionPage,
    ChatSelectionRect,
    validate_selection_collection_limits,
)
from app.chat.public_metadata import (
    PublicChatSelection,
    PublicCitationContext,
    PublicUiPart,
)
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.core.schemas import ORMModel
from app.selection.contracts import SelectionOffsetRange
from app.selection.sentence_indices import SentenceIndex

ThreadTitle = Annotated[str, Field(min_length=1, max_length=255)]
PositivePageNumber = Annotated[int, Field(strict=True, ge=1)]
MAX_HUMAN_MESSAGE_CHARS = 20_000
HumanMessageText = Annotated[
    str,
    Field(min_length=1, max_length=MAX_HUMAN_MESSAGE_CHARS),
]
NonBlankAgentRuntimeString = Annotated[str, Field(min_length=1)]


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
    """Consumer-shaped human history row with one prose representation."""

    model_config = ConfigDict(extra="forbid")

    id: UUID
    role: Literal["human"]
    text: str
    selections: list[PublicChatSelection] | MISSING = MISSING


class ChatAssistantHistoryMessageRead(BaseModel):
    """Consumer-shaped assistant history row with ordered UI parts only."""

    model_config = ConfigDict(extra="forbid")

    id: UUID
    role: Literal["ai"]
    parts: list[PublicUiPart]
    citation_context: PublicCitationContext | MISSING = MISSING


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


class ChatHistorySyncRead(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canonical_revision: int = Field(ge=0)
    prefix_last_message_id: UUID | None
    messages: list[ChatHistoryMessageRead]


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
    source_offsets: SelectionOffsetRange | None = None
    sentence_indices: list[SentenceIndex] | None = None

    @field_validator("text")
    @classmethod
    def reject_blank_required_text(cls, value: str) -> str:
        if not value.strip():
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
    """Process-local model settings accepted by chat run commands."""

    model_config = ConfigDict(extra="forbid")

    _agent_runtime_override: AgentRuntimeOverride = PrivateAttr()

    agentModel: NonBlankAgentRuntimeString | MISSING = MISSING
    agentApiKey: NonBlankAgentRuntimeString | MISSING = Field(
        default=MISSING,
        repr=False,
    )
    agentProvider: NonBlankAgentRuntimeString | MISSING = MISSING
    agentBaseUrl: NonBlankAgentRuntimeString | MISSING = Field(
        default=MISSING,
        validate_default=True,
    )
    agentReasoningEffort: NonBlankAgentRuntimeString | MISSING = MISSING

    @field_validator(
        "agentModel",
        "agentApiKey",
        "agentProvider",
        "agentReasoningEffort",
        mode="before",
    )
    @classmethod
    def normalize_agent_runtime_string(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("agentBaseUrl", mode="before")
    @classmethod
    def admit_agent_route(
        cls,
        value: object,
        info: ValidationInfo,
    ) -> object:
        """Attach route failures to one secret-free request field."""

        base_url = value.strip() if isinstance(value, str) else value
        route_values = (
            info.data.get("agentModel", MISSING),
            info.data.get("agentProvider", MISSING),
            base_url,
        )
        if any(route_value is not MISSING for route_value in route_values) and any(
            route_value is MISSING for route_value in route_values
        ):
            raise ValueError(
                "agentModel, agentProvider, and agentBaseUrl must be provided together"
            )
        return base_url

    def model_post_init(self, _context: Any, /) -> None:
        self._agent_runtime_override = AgentRuntimeOverride.from_admitted_payload(self)

    @property
    def agent_runtime_override(self) -> AgentRuntimeOverride:
        """Return runtime settings admitted with this request."""

        return self._agent_runtime_override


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
    command: Literal["submit"]
    text: HumanMessageText
    workspace_state: ChatThreadWorkspaceStateUpdate = Field(alias="workspaceState")

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("submitted message text must not be blank")
        return value


class ChatStreamEditRequest(_AgentRuntimeOverrideRequest):
    """Minimal command for replacing the latest canonical human turn."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    command: Literal["edit"]
    target_message_id: UUID = Field(alias="targetMessageId")
    text: HumanMessageText
    workspace_state: ChatThreadWorkspaceStateUpdate = Field(alias="workspaceState")

    @field_validator("text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("submitted message text must not be blank")
        return value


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
