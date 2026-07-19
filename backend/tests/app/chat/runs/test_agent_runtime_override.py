from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import pytest
from pydantic import ValidationError

from app.chat.runs.agent_runtime import AgentRouteOverride, AgentRuntimeOverride
from app.chat.schemas import ChatEditRequest, ChatRegenerateRequest, ChatRunRequest
from tests.app.chat_request_helpers import chat_edit_request, chat_run_request


RequestType = type[ChatRunRequest] | type[ChatRegenerateRequest] | type[ChatEditRequest]


def _request(
    request_type: RequestType,
    **runtime_fields: Any,
) -> ChatRunRequest | ChatRegenerateRequest | ChatEditRequest:
    if request_type is ChatRunRequest:
        return chat_run_request(message="Explain this", **runtime_fields)
    if request_type is ChatEditRequest:
        return chat_edit_request(message="Revise this", **runtime_fields)
    return ChatRegenerateRequest(**runtime_fields)


@pytest.mark.parametrize(
    "request_type",
    [ChatRunRequest, ChatEditRequest, ChatRegenerateRequest],
)
def test_agent_runtime_override_normalizes_all_blank_fields_to_absence(
    request_type: RequestType,
) -> None:
    payload = _request(
        request_type,
        agentModel=" ",
        agentApiKey="\t",
        agentProvider="\n",
        agentBaseUrl="  ",
        agentReasoningEffort="",
    )

    assert payload.agent_runtime_override == AgentRuntimeOverride()


_PARTIAL_ROUTE_FIELDS = [
    {"agentModel": "model"},
    {"agentProvider": "openai"},
    {"agentBaseUrl": "https://api.example.test/v1"},
    {"agentModel": "model", "agentProvider": "openai"},
    {
        "agentModel": "model",
        "agentBaseUrl": "https://api.example.test/v1",
    },
    {
        "agentProvider": "openai",
        "agentBaseUrl": "https://api.example.test/v1",
    },
]


@pytest.mark.parametrize(
    "request_type",
    [ChatRunRequest, ChatEditRequest, ChatRegenerateRequest],
)
@pytest.mark.parametrize("runtime_fields", _PARTIAL_ROUTE_FIELDS)
def test_chat_commands_reject_every_partial_agent_route_at_request_admission(
    request_type: RequestType,
    runtime_fields: dict[str, str],
) -> None:
    with pytest.raises(ValidationError, match="must be provided together"):
        _request(request_type, **runtime_fields)


@pytest.mark.parametrize(
    "request_type",
    [ChatRunRequest, ChatEditRequest, ChatRegenerateRequest],
)
def test_partial_agent_route_validation_does_not_disclose_api_key(
    request_type: RequestType,
) -> None:
    secret = "sk-agent-route-validation-sentinel"

    with pytest.raises(ValidationError) as exc_info:
        _request(
            request_type,
            agentModel="partial-model",
            agentApiKey=secret,
        )

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ("agentBaseUrl",)
    assert errors[0]["input"] is None
    assert "must be provided together" in errors[0]["msg"]
    assert secret not in str(exc_info.value)
    assert secret not in exc_info.value.json()
    assert secret not in repr(errors[0].get("input"))
    assert secret not in repr(errors[0].get("ctx"))
    assert secret not in repr(errors)


@pytest.mark.parametrize(
    "request_type",
    [ChatRunRequest, ChatEditRequest, ChatRegenerateRequest],
)
def test_chat_commands_admit_the_same_normalized_complete_runtime_override(
    request_type: RequestType,
) -> None:
    payload = _request(
        request_type,
        agentModel="  gpt-5-mini ",
        agentApiKey=" secret-key ",
        agentProvider=" openai ",
        agentBaseUrl=" https://api.openai.com/v1 ",
        agentReasoningEffort=" low ",
    )

    assert payload.agent_runtime_override == AgentRuntimeOverride(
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
        (
            {"agentApiKey": "frontend-key"},
            AgentRuntimeOverride(api_key="frontend-key"),
        ),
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
    payload = chat_run_request(message="Explain this", **runtime_fields)

    assert payload.agent_runtime_override == expected
    assert payload.agent_runtime_override.route is None


def test_agent_runtime_override_is_deeply_immutable_and_secret_safe() -> None:
    payload = chat_run_request(
        message="Explain this",
        agentModel="gpt-5-mini",
        agentApiKey="secret-key",
        agentProvider="openai",
        agentBaseUrl="https://api.openai.com/v1",
    )
    override = payload.agent_runtime_override

    assert override.route is not None
    with pytest.raises(FrozenInstanceError):
        override.route.model = "mutated"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        override.route = None  # type: ignore[misc]
    assert "secret-key" not in repr(override)
    assert "secret-key" not in repr(payload)
