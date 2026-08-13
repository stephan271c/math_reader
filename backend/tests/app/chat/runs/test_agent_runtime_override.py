from __future__ import annotations

from collections.abc import Mapping
from typing import Literal
from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from app.chat.routes import (
    _project_edit_stream_command,
    _project_submit_stream_command,
)
from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.runs.commands import (
    ChatEditCommand,
    ChatRegenerateCommand,
    ChatSubmitCommand,
)
from app.chat.schemas import (
    ChatStreamEditRequest,
    ChatStreamRegenerateRequest,
    ChatStreamRequest,
    ChatStreamSubmitRequest,
)
from app.llm_registry.task_routing import LlmRouteRef


RequestVariant = Literal["submit", "edit", "regenerate"]
Command = ChatSubmitCommand | ChatEditCommand | ChatRegenerateCommand
_REQUEST_VARIANTS: tuple[RequestVariant, ...] = ("submit", "edit", "regenerate")
_CHAT_STREAM_REQUEST_ADAPTER = TypeAdapter(ChatStreamRequest)


def _request_body(
    variant: RequestVariant,
    runtime_fields: Mapping[str, object],
) -> dict[str, object]:
    if variant == "regenerate":
        return {
            "command": "regenerate",
            "targetMessageId": str(uuid4()),
            **runtime_fields,
        }
    body: dict[str, object] = {
        "command": variant,
        "text": "Explain this",
        "workspaceState": {
            "openDocumentIds": [],
            "activeDocumentId": None,
            "pageByDocumentId": {},
        },
        **runtime_fields,
    }
    if variant == "submit":
        body["selections"] = []
    else:
        body["targetMessageId"] = str(uuid4())
    return body


def _command(variant: RequestVariant, runtime_fields: Mapping[str, object]) -> Command:
    request = _CHAT_STREAM_REQUEST_ADAPTER.validate_python(
        _request_body(variant, runtime_fields)
    ).root
    if isinstance(request, ChatStreamRegenerateRequest):
        return ChatRegenerateCommand(
            agent_runtime_override=request.agent_runtime_override
        )
    if isinstance(request, ChatStreamEditRequest):
        return _project_edit_stream_command(request)
    assert isinstance(request, ChatStreamSubmitRequest)
    return _project_submit_stream_command(request)


@pytest.mark.parametrize("variant", _REQUEST_VARIANTS)
def test_secret_free_model_route_reaches_every_command(variant: RequestVariant) -> None:
    provider_id = uuid4()
    credential_id = uuid4()
    model_id = uuid4()
    command = _command(
        variant,
        {
            "modelRoute": {
                "providerId": str(provider_id),
                "credentialId": str(credential_id),
                "modelId": str(model_id),
            }
        },
    )

    assert command.agent_runtime_override == AgentRuntimeOverride(
        route_ref=LlmRouteRef(provider_id, credential_id, model_id)
    )


@pytest.mark.parametrize("variant", _REQUEST_VARIANTS)
@pytest.mark.parametrize(
    "legacy_field",
    [
        "agentModel",
        "agentApiKey",
        "agentProvider",
        "agentBaseUrl",
        "agentReasoningEffort",
    ],
)
def test_legacy_route_and_secret_fields_are_rejected(
    variant: RequestVariant,
    legacy_field: str,
) -> None:
    with pytest.raises(ValidationError):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(
            _request_body(variant, {legacy_field: "must-not-be-admitted"})
        )


@pytest.mark.parametrize("variant", _REQUEST_VARIANTS)
def test_cross_provider_model_route_is_structurally_explicit(
    variant: RequestVariant,
) -> None:
    with pytest.raises(ValidationError):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(
            _request_body(
                variant,
                {
                    "modelRoute": {
                        "providerId": str(uuid4()),
                        "credentialId": str(uuid4()),
                    }
                },
            )
        )
