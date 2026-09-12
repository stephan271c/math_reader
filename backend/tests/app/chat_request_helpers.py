from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypedDict
from uuid import UUID

from langchain_core.messages import BaseMessage
from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.context.checkpoint_context import CheckpointContextResult
from app.core.config import Settings
from app.chat.models import ChatMessage
from app.chat.runs.service import ChatCheckpointHistory
from app.chat.runs.commands import (
    ChatEditCommand,
    ChatRegenerateCommand,
    ChatSubmitCommand,
)
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.schemas import ActiveSelectionRequest


def chat_run_settings(**overrides: object) -> Settings:
    """Use the canonical environment route boundary in chat-run service tests."""

    defaults: dict[str, object] = {
        "_env_file": None,
        "llm_api_key": "test-chat-api-key",
        "llm_model": "test-chat-model",
        "llm_provider": "openai",
        "llm_base_url": "https://api.openai.com/v1",
    }
    return Settings(**(defaults | overrides))  # type: ignore[arg-type]


def empty_workspace_state_payload() -> dict[str, object]:
    return {
        "openDocumentIds": [],
        "activeDocumentId": None,
        "pageByDocumentId": {},
    }


class NoopChatCheckpointHistory:
    """Typed test dependency that rejects unexpected checkpoint reads."""

    async def resolve_canonical_head(
        self,
        *,
        thread_id: UUID,
        assistant_message: ChatMessage,
    ) -> CanonicalCheckpointRef:
        del thread_id, assistant_message
        raise AssertionError("This test did not configure checkpoint history reads.")

    async def context_facts_for_checkpoint(
        self,
        *,
        thread_id: UUID,
        ref: CanonicalCheckpointRef,
    ) -> CheckpointContextResult:
        raise AssertionError("This test did not configure checkpoint history reads.")

    async def replay_turn_input(
        self,
        *,
        thread_id: UUID,
        canonical_final_assistant: ChatMessage,
        human_message_id: UUID,
        expected_base: CanonicalCheckpointRef | None,
        replacement_human_content: str | None = None,
    ) -> tuple[BaseMessage, ...]:
        raise AssertionError("This test did not configure checkpoint history reads.")

    async def replay_turn_input_checkpoint(
        self,
        *,
        thread_id: UUID,
        human_message: ChatMessage,
        expected_base: CanonicalCheckpointRef | None,
        replacement_human_content: str | None = None,
    ) -> tuple[BaseMessage, ...]:
        raise AssertionError("This test did not configure checkpoint history reads.")


def checkpoint_history_dependency(
    *, checkpoint_history: ChatCheckpointHistory | None = None
) -> ChatCheckpointHistory:
    """Return the explicit process-local dependency used by service tests."""

    if checkpoint_history is not None:
        return checkpoint_history
    return NoopChatCheckpointHistory()


class WorkspaceCommandFields(TypedDict):
    workspace_open_document_ids: tuple[UUID, ...]
    workspace_active_document_id: UUID | None
    workspace_page_by_document_id: Mapping[UUID, int]


def workspace_command_fields(
    *,
    open_document_ids: Sequence[UUID] = (),
    active_document_id: UUID | None = None,
    page_by_document_id: Mapping[UUID, int] | None = None,
) -> WorkspaceCommandFields:
    """Build direct immutable-workspace command arguments for service tests."""

    return {
        "workspace_open_document_ids": tuple(open_document_ids),
        "workspace_active_document_id": active_document_id,
        "workspace_page_by_document_id": page_by_document_id or {},
    }


def selection_requests(
    *payloads: ActiveSelectionRequest | Mapping[str, object],
) -> tuple[ActiveSelectionRequest, ...]:
    """Admit explicit selection fixtures into their command-carried type."""

    return tuple(
        payload
        if isinstance(payload, ActiveSelectionRequest)
        else ActiveSelectionRequest.model_validate(payload)
        for payload in payloads
    )


def chat_submit_command(
    *,
    message: str,
    selections: Sequence[ActiveSelectionRequest] = (),
    workspace_open_document_ids: Sequence[UUID] = (),
    workspace_active_document_id: UUID | None = None,
    workspace_page_by_document_id: Mapping[UUID, int] | None = None,
    agent_runtime_override: AgentRuntimeOverride | None = None,
) -> ChatSubmitCommand:
    """Build the actual command consumed by submit service methods."""

    return ChatSubmitCommand(
        message=message,
        selections=tuple(selections),
        workspace_open_document_ids=tuple(workspace_open_document_ids),
        workspace_active_document_id=workspace_active_document_id,
        workspace_page_by_document_id=workspace_page_by_document_id or {},
        agent_runtime_override=agent_runtime_override or AgentRuntimeOverride(),
    )


def chat_edit_command(
    *,
    message: str,
    workspace_open_document_ids: Sequence[UUID] = (),
    workspace_active_document_id: UUID | None = None,
    workspace_page_by_document_id: Mapping[UUID, int] | None = None,
    agent_runtime_override: AgentRuntimeOverride | None = None,
) -> ChatEditCommand:
    """Build the actual command consumed by Edit service methods."""

    return ChatEditCommand(
        message=message,
        workspace_open_document_ids=tuple(workspace_open_document_ids),
        workspace_active_document_id=workspace_active_document_id,
        workspace_page_by_document_id=workspace_page_by_document_id or {},
        agent_runtime_override=agent_runtime_override or AgentRuntimeOverride(),
    )


def chat_regenerate_command(
    *,
    agent_runtime_override: AgentRuntimeOverride | None = None,
) -> ChatRegenerateCommand:
    """Build the actual command consumed by regeneration service methods."""

    return ChatRegenerateCommand(
        agent_runtime_override=agent_runtime_override or AgentRuntimeOverride(),
    )
