from __future__ import annotations

import pytest

from app.chat.runs.agent_runtime import AgentRuntimeOverride
from app.chat.schemas import ChatEditRequest, ChatRegenerateRequest, ChatRunRequest
from tests.app.chat_request_helpers import chat_edit_request, chat_run_request


@pytest.mark.parametrize(
    "payload",
    [
        chat_run_request(message="Explain this"),
        ChatRegenerateRequest(),
        chat_edit_request(message="Revise this"),
    ],
)
def test_agent_runtime_override_absent_fields_produce_context_none_values(
    payload: ChatRunRequest | ChatRegenerateRequest | ChatEditRequest,
) -> None:
    override = AgentRuntimeOverride.from_payload(payload)

    assert override.to_chat_context_fields() == {
        "agentModel": None,
        "agentApiKey": None,
        "agentProvider": None,
        "agentBaseUrl": None,
        "agentReasoningEffort": None,
    }


def test_agent_runtime_override_converts_supplied_fields_to_context_keys() -> None:
    override = AgentRuntimeOverride.from_payload(
        chat_run_request(
            message="Explain this",
            agentModel="gpt-5-mini",
            agentApiKey="secret-key",
            agentProvider="openai",
            agentBaseUrl="https://api.openai.com/v1",
            agentReasoningEffort="low",
        )
    )

    assert override.to_chat_context_fields() == {
        "agentModel": "gpt-5-mini",
        "agentApiKey": "secret-key",
        "agentProvider": "openai",
        "agentBaseUrl": "https://api.openai.com/v1",
        "agentReasoningEffort": "low",
    }


def test_agent_runtime_override_normalizes_blank_optional_strings() -> None:
    override = AgentRuntimeOverride.from_payload(
        chat_run_request(
            message="Explain this",
            agentModel="",
            agentApiKey="   ",
            agentProvider="\t",
            agentBaseUrl="\n",
            agentReasoningEffort="",
        )
    )

    assert override.to_chat_context_fields() == {
        "agentModel": None,
        "agentApiKey": None,
        "agentProvider": None,
        "agentBaseUrl": None,
        "agentReasoningEffort": None,
    }


def test_agent_runtime_override_repr_excludes_api_key() -> None:
    override = AgentRuntimeOverride.from_payload(
        chat_run_request(message="Explain this", agentApiKey="secret-key")
    )

    assert "secret-key" not in repr(override)
