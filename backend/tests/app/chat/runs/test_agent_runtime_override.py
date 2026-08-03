from __future__ import annotations

from collections.abc import Mapping
from dataclasses import FrozenInstanceError
from typing import Literal
from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError
from pydantic.experimental.missing_sentinel import MISSING

from app.chat.routes import (
    _project_edit_stream_command,
    _project_submit_stream_command,
)
from app.chat.runs.agent_runtime import AgentRouteOverride, AgentRuntimeOverride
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


RequestVariant = Literal["submit", "edit", "regenerate"]
Command = ChatSubmitCommand | ChatEditCommand | ChatRegenerateCommand
_REQUEST_VARIANTS: tuple[RequestVariant, ...] = ("submit", "edit", "regenerate")
_CHAT_STREAM_REQUEST_ADAPTER = TypeAdapter(ChatStreamRequest)


def _workspace_payload() -> dict[str, object]:
    return {
        "openDocumentIds": [],
        "activeDocumentId": None,
        "pageByDocumentId": {},
    }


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
        "workspaceState": _workspace_payload(),
        **runtime_fields,
    }
    if variant == "submit":
        body["selections"] = []
    else:
        body["targetMessageId"] = str(uuid4())
    return body


def _command(
    variant: RequestVariant,
    runtime_fields: Mapping[str, object],
) -> Command:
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
@pytest.mark.parametrize(
    ("blank_field", "blank_value"),
    [
        ("agentModel", " "),
        ("agentApiKey", "\t"),
        ("agentProvider", "\n"),
        ("agentBaseUrl", "  "),
        ("agentReasoningEffort", ""),
    ],
)
def test_agent_runtime_override_rejects_every_blank_field(
    variant: RequestVariant,
    blank_field: str,
    blank_value: str,
) -> None:
    runtime_fields = {
        "agentModel": "model",
        "agentApiKey": "key",
        "agentProvider": "provider",
        "agentBaseUrl": "https://api.example.test/v1",
        "agentReasoningEffort": "high",
    }
    runtime_fields[blank_field] = blank_value

    with pytest.raises(ValidationError):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(
            _request_body(variant, runtime_fields)
        )


@pytest.mark.parametrize("variant", _REQUEST_VARIANTS)
@pytest.mark.parametrize(
    "null_field",
    [
        "agentModel",
        "agentApiKey",
        "agentProvider",
        "agentBaseUrl",
        "agentReasoningEffort",
    ],
)
def test_agent_runtime_override_rejects_explicit_null_fields(
    variant: RequestVariant,
    null_field: str,
) -> None:
    with pytest.raises(ValidationError):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(
            _request_body(variant, {null_field: None})
        )


_PARTIAL_ROUTE_FIELDS = [
    {"agentModel": "model"},
    {"agentProvider": "openai"},
    {"agentBaseUrl": "https://api.example.test/v1"},
    {"agentModel": "model", "agentProvider": "openai"},
    {"agentModel": "model", "agentBaseUrl": "https://api.example.test/v1"},
    {
        "agentProvider": "openai",
        "agentBaseUrl": "https://api.example.test/v1",
    },
]


@pytest.mark.parametrize("variant", _REQUEST_VARIANTS)
@pytest.mark.parametrize("runtime_fields", _PARTIAL_ROUTE_FIELDS)
def test_http_boundary_rejects_every_partial_agent_route(
    variant: RequestVariant,
    runtime_fields: dict[str, str],
) -> None:
    with pytest.raises(ValidationError, match="must be provided together"):
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(
            _request_body(variant, runtime_fields)
        )


@pytest.mark.parametrize("variant", _REQUEST_VARIANTS)
def test_partial_agent_route_validation_does_not_disclose_api_key(
    variant: RequestVariant,
) -> None:
    secret = "sk-agent-route-validation-sentinel"

    with pytest.raises(ValidationError) as exc_info:
        _CHAT_STREAM_REQUEST_ADAPTER.validate_python(
            _request_body(
                variant,
                {"agentModel": "partial-model", "agentApiKey": secret},
            )
        )

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"][-1] == "agentBaseUrl"
    assert errors[0]["input"] is MISSING
    assert "must be provided together" in errors[0]["msg"]
    assert secret not in str(exc_info.value)
    assert secret not in exc_info.value.json()
    assert secret not in repr(errors[0].get("input"))
    assert secret not in repr(errors[0].get("ctx"))
    assert secret not in repr(errors)


@pytest.mark.parametrize("variant", _REQUEST_VARIANTS)
def test_http_override_reaches_every_command_unchanged(
    variant: RequestVariant,
) -> None:
    command = _command(
        variant,
        {
            "agentModel": "  gpt-5-mini ",
            "agentApiKey": " secret-key ",
            "agentProvider": " openai ",
            "agentBaseUrl": " https://api.openai.com/v1 ",
            "agentReasoningEffort": " low ",
        },
    )

    assert command.agent_runtime_override == AgentRuntimeOverride(
        route=AgentRouteOverride(
            model="gpt-5-mini",
            provider="openai",
            base_url="https://api.openai.com/v1",
        ),
        api_key="secret-key",
        reasoning_effort="low",
    )


@pytest.mark.parametrize(
    ("runtime_fields", "expected"),
    [
        ({"agentApiKey": "frontend-key"}, AgentRuntimeOverride(api_key="frontend-key")),
        (
            {"agentReasoningEffort": "high"},
            AgentRuntimeOverride(reasoning_effort="high"),
        ),
    ],
)
def test_independent_runtime_overrides_keep_backend_routing(
    runtime_fields: dict[str, str],
    expected: AgentRuntimeOverride,
) -> None:
    command = _command("submit", runtime_fields)

    assert command.agent_runtime_override == expected
    assert command.agent_runtime_override.route is None


def test_agent_runtime_override_is_deeply_immutable_and_secret_safe() -> None:
    command = _command(
        "submit",
        {
            "agentModel": "gpt-5-mini",
            "agentApiKey": "secret-key",
            "agentProvider": "openai",
            "agentBaseUrl": "https://api.openai.com/v1",
        },
    )
    override = command.agent_runtime_override

    assert override.route is not None
    with pytest.raises(FrozenInstanceError):
        override.route.model = "mutated"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        override.route = None  # type: ignore[misc]
    assert "secret-key" not in repr(override)
    assert "secret-key" not in repr(command)
