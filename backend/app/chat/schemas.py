"""Request and response schemas for the chat HTTP boundary.

These models preserve the client payload shape while projecting selection data
into app-owned context contracts used by chat runs.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationInfo,
    field_validator,
)

from app.chat.context.selection_types import (
    MAX_SELECTION_TEXT_CHARS,
    validate_selection_collection_limits,
)
from app.chat.enums import ChatMessageRole
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.streaming.protocol import StreamChunk
from app.core.schemas import ORMModel
from app.documents.schemas import SelectionOffsetRange, SelectionStatementLabelInput
from app.selection.debug_metrics import (
    SelectionDebugMetrics,
    sanitize_selection_debug_metrics,
)
from app.selection.geometry import StrictSelectionRect
from app.selection.sentence_indices import SentenceIndex

ThreadTitle = Annotated[str, Field(min_length=1, max_length=255)]
StrictString = Annotated[str, Field(strict=True)]
StrictStatementIndex = Annotated[int, Field(strict=True)]
PositivePageNumber = Annotated[int, Field(strict=True, ge=1)]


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
    schema_version: Literal[1] = Field(alias="schemaVersion")


class ChatThreadRead(ORMModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: UUID
    project_id: UUID
    title: str
    preview: str | None = None
    workspace_state: ChatThreadWorkspaceStateRead = Field(alias="workspaceState")
    created_at: datetime
    updated_at: datetime


class ChatMessageRead(ORMModel):
    """Public message shape; generated context rows are filtered by routes."""

    id: UUID
    thread_id: UUID
    role: ChatMessageRole
    content: str
    # Chat metadata is intentionally extensible persisted JSON. Known keys are
    # validated at the runtime decoding boundary in app.chat.context before use.
    metadata_json: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime


def _selection_with_sanitized_debug_metrics(value: object) -> object:
    if not isinstance(value, dict):
        return value
    clean = dict(value)
    if "debug_metrics" in clean:
        metrics = sanitize_selection_debug_metrics(clean.get("debug_metrics"))
        if metrics is None:
            clean.pop("debug_metrics", None)
        else:
            clean["debug_metrics"] = metrics
    return clean


def _selections_with_sanitized_debug_metrics(value: object) -> object:
    if not isinstance(value, list):
        return value
    return [_selection_with_sanitized_debug_metrics(item) for item in value]


class ActiveSelectionRectRequest(StrictSelectionRect):
    pass


class ActiveSelectionPageRequest(BaseModel):
    """Selection rectangles grouped by zero-based PDF page index."""

    page_index: int = Field(strict=True, ge=0)
    rects: list[ActiveSelectionRectRequest] = Field(min_length=1)


class SelectionMarkdownLocationInput(BaseModel):
    """One-indexed markdown lines plus zero-based source offsets."""

    model_config = ConfigDict(extra="forbid")

    start_line: int | None
    end_line: int | None
    start_offset: int | None
    end_offset: int | None


def _empty_selection_markdown_location_input() -> SelectionMarkdownLocationInput:
    return SelectionMarkdownLocationInput(
        start_line=None,
        end_line=None,
        start_offset=None,
        end_offset=None,
    )


class SelectionStatementInput(BaseModel):
    """Transport-owned selected-statement context echoed by the client."""

    model_config = ConfigDict(extra="forbid")

    statement_index: StrictStatementIndex
    name: str
    statement_type: str | None = None
    author_label: str | None = None
    system_number: str | None = None
    labels: list[SelectionStatementLabelInput] = Field(default_factory=list)
    references: list[StrictStatementIndex] = Field(default_factory=list)
    used_by: list[StrictStatementIndex] = Field(default_factory=list)
    reference_names: list[StrictString] = Field(default_factory=list)
    used_by_names: list[StrictString] = Field(default_factory=list)
    matched_parts: list[StrictString] = Field(default_factory=list)
    coverage: float | None = None
    markdown_location: SelectionMarkdownLocationInput = Field(
        default_factory=_empty_selection_markdown_location_input
    )
    proof_markdown_location: SelectionMarkdownLocationInput = Field(
        default_factory=_empty_selection_markdown_location_input
    )


class ActiveSelectionExpansionRequest(BaseModel):
    """Statement-expansion metadata attached to a user text selection."""

    model_config = ConfigDict(extra="forbid")

    original_offsets: SelectionOffsetRange
    expanded_offsets: SelectionOffsetRange
    threshold: float = Field(allow_inf_nan=False)
    expanded_statement_indices: list[SentenceIndex]
    expanded_statement_names: list[StrictString] = Field(default_factory=list)

    @field_validator("threshold", mode="before")
    @classmethod
    def reject_invalid_threshold(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError("selection expansion threshold must be a finite number")
        if not math.isfinite(float(value)):
            raise ValueError("selection expansion threshold must be finite")
        return value


class ActiveSelectionRequest(BaseModel):
    """Client selection payload carried into chat context generation."""

    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    pages: list[ActiveSelectionPageRequest] = Field(min_length=1)
    text: str = Field(min_length=1, max_length=MAX_SELECTION_TEXT_CHARS)
    raw_pdf_text: str | None = None
    source_offsets: SelectionOffsetRange | None = None
    sentence_indices: list[SentenceIndex] | None = None
    statements: list[SelectionStatementInput] | None = None
    selection_expansion: ActiveSelectionExpansionRequest | None = None
    debug_metrics: SelectionDebugMetrics | None = None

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


def _normalize_optional_agent_runtime_string(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    return normalized or None


class _AgentRuntimeOverrideRequest(BaseModel):
    """Process-local model settings accepted by chat run commands."""

    model_config = ConfigDict(extra="forbid")

    _agent_runtime_override: AgentRuntimeOverride = PrivateAttr()

    agentModel: str | None = None
    agentApiKey: str | None = Field(default=None, repr=False)
    agentProvider: str | None = None
    agentBaseUrl: str | None = Field(default=None, validate_default=True)
    agentReasoningEffort: str | None = None

    @field_validator(
        "agentModel",
        "agentApiKey",
        "agentProvider",
        "agentReasoningEffort",
    )
    @classmethod
    def normalize_agent_runtime_string(cls, value: str | None) -> str | None:
        return _normalize_optional_agent_runtime_string(value)

    @field_validator("agentBaseUrl")
    @classmethod
    def admit_agent_route(
        cls,
        value: str | None,
        info: ValidationInfo,
    ) -> str | None:
        """Attach route failures to one secret-free request field."""

        base_url = _normalize_optional_agent_runtime_string(value)
        route_values = (
            info.data.get("agentModel"),
            info.data.get("agentProvider"),
            base_url,
        )
        if any(route_value is not None for route_value in route_values) and any(
            route_value is None for route_value in route_values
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

    @field_validator("selections", mode="before")
    @classmethod
    def sanitize_selection_debug_metrics(cls, value: object) -> object:
        return _selections_with_sanitized_debug_metrics(value)

    @field_validator("selections")
    @classmethod
    def validate_selection_limits(
        cls, value: list[ActiveSelectionRequest]
    ) -> list[ActiveSelectionRequest]:
        validate_selection_collection_limits([selection.text for selection in value])
        return value


class ChatRunRequest(_SelectionChatRuntimeContextRequest):
    message: str
    message_id: UUID
    workspace_state: ChatThreadWorkspaceStateUpdate = Field(alias="workspaceState")


class ChatRegenerateRequest(_AgentRuntimeOverrideRequest):
    """Regenerate the latest human turn with an optimistic answer guard."""

    expected_assistant_message_id: UUID | None = None


class ChatEditRequest(_SelectionChatRuntimeContextRequest):
    selections: list[ActiveSelectionRequest] = Field(default_factory=list)
    message: str
    workspace_state: ChatThreadWorkspaceStateUpdate = Field(alias="workspaceState")


class ChatForkRequest(BaseModel):
    """Current reader snapshot installed on a conversation fork."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    workspace_state: ChatThreadWorkspaceStateUpdate = Field(alias="workspaceState")


class ChatRunAdmissionRead(BaseModel):
    """Stable canonical identity for a newly admitted or replayed human turn."""

    model_config = ConfigDict(populate_by_name=True)

    thread_id: UUID = Field(alias="threadId")
    human_message_id: UUID = Field(alias="humanMessageId")


class ChatRegenerateResponseTargetRead(BaseModel):
    """Latest canonical human turn that may regenerate once quiescent."""

    model_config = ConfigDict(populate_by_name=True)

    human_message_id: UUID = Field(alias="humanMessageId")
    expected_assistant_message_id: UUID | None = Field(
        default=None,
        alias="expectedAssistantMessageId",
    )


class ChatRegenerationEligibleRead(BaseModel):
    availability: Literal["eligible"] = "eligible"
    target: ChatRegenerateResponseTargetRead


class ChatRegenerationIneligibleRead(BaseModel):
    availability: Literal["ineligible"] = "ineligible"


class ChatRegenerationUnavailableRead(BaseModel):
    availability: Literal["unavailable"] = "unavailable"


ChatRegenerationAvailabilityRead = Annotated[
    ChatRegenerationEligibleRead
    | ChatRegenerationIneligibleRead
    | ChatRegenerationUnavailableRead,
    Field(discriminator="availability"),
]


class ChatThreadRunStatusRead(BaseModel):
    """Current backend-owned lifecycle state without partial assistant data."""

    model_config = ConfigDict(populate_by_name=True)

    thread_id: UUID = Field(alias="threadId")
    activity: Literal["idle", "running"]
    active_run_id: UUID | None = Field(default=None, alias="activeRunId")
    error: str | None = None
    regeneration: ChatRegenerationAvailabilityRead


class _ChatThreadRunEventBase(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    thread_id: UUID = Field(alias="threadId")


class ChatThreadRunStatusEventRead(ChatThreadRunStatusRead):
    type: Literal["thread.run.status"] = "thread.run.status"


class ChatThreadRunStartedEventRead(_ChatThreadRunEventBase):
    type: Literal["thread.run.started"] = "thread.run.started"
    run_id: UUID = Field(alias="runId")
    assistant_id: UUID = Field(alias="assistantId")


class ChatThreadRunChunkEventRead(_ChatThreadRunEventBase):
    type: Literal["thread.run.chunk"] = "thread.run.chunk"
    run_id: UUID = Field(alias="runId")
    chunk: StreamChunk


class ChatThreadMessagesChangedEventRead(_ChatThreadRunEventBase):
    type: Literal["thread.messages.changed"] = "thread.messages.changed"
    run_id: UUID | None = Field(default=None, alias="runId")


class ChatThreadRunFailedEventRead(_ChatThreadRunEventBase):
    type: Literal["thread.run.failed"] = "thread.run.failed"
    run_id: UUID = Field(alias="runId")
    error: str


class ChatThreadRunCancelledEventRead(_ChatThreadRunEventBase):
    type: Literal["thread.run.cancelled"] = "thread.run.cancelled"
    run_id: UUID = Field(alias="runId")


class ChatThreadRunIdleEventRead(_ChatThreadRunEventBase):
    type: Literal["thread.run.idle"] = "thread.run.idle"
    run_id: UUID | None = Field(default=None, alias="runId")
    error: str | None = None
    regeneration: ChatRegenerationAvailabilityRead


ChatThreadRunEventRead = Annotated[
    ChatThreadRunStatusEventRead
    | ChatThreadRunStartedEventRead
    | ChatThreadRunChunkEventRead
    | ChatThreadMessagesChangedEventRead
    | ChatThreadRunFailedEventRead
    | ChatThreadRunCancelledEventRead
    | ChatThreadRunIdleEventRead,
    Field(discriminator="type"),
]
