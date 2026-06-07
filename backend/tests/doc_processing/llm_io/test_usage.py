from __future__ import annotations

from decimal import Decimal
import sys
from types import SimpleNamespace
from uuid import uuid4

from doc_processing.llm_io.usage import (
    NormalizedLlmUsage,
    dict_or_none,
    json_safe,
    langchain_usage_metadata_from_raw_usage,
    litellm_completion_cost,
    normalize_llm_usage,
    response_metadata_cost,
    safe_chat_response_metadata,
    safe_litellm_response_metadata,
    safe_zai_response_metadata,
)


def test_normalize_llm_usage_handles_cached_and_reasoning_tokens() -> None:
    assert normalize_llm_usage(
        {
            "prompt_tokens": 10,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens": 6,
            "completion_tokens_details": {"reasoning_tokens": 2},
            "total_tokens": 16,
        }
    ) == NormalizedLlmUsage(
        input_tokens=10,
        cached_input_tokens=4,
        output_tokens=6,
        reasoning_tokens=2,
        total_tokens=16,
    )


def test_normalize_llm_usage_handles_object_shaped_usage() -> None:
    usage = SimpleNamespace(
        prompt_tokens=10,
        prompt_tokens_details=SimpleNamespace(cached_tokens=4),
        completion_tokens=6,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=2),
        total_tokens=16,
    )

    assert normalize_llm_usage(usage).as_record_kwargs() == {
        "input_tokens": 10,
        "cached_input_tokens": 4,
        "output_tokens": 6,
        "reasoning_tokens": 2,
        "total_tokens": 16,
    }


def test_normalize_llm_usage_handles_mixed_and_langchain_token_details() -> None:
    assert normalize_llm_usage(
        {
            "input_tokens": 12,
            "input_tokens_details": SimpleNamespace(cached_tokens=5),
            "output_tokens": 8,
            "output_tokens_details": SimpleNamespace(reasoning_tokens=3),
        }
    ).as_record_kwargs() == {
        "input_tokens": 12,
        "cached_input_tokens": 5,
        "output_tokens": 8,
        "reasoning_tokens": 3,
        "total_tokens": 20,
    }
    assert normalize_llm_usage(
        {
            "input_tokens": 11,
            "output_tokens": 5,
            "total_tokens": 16,
            "input_token_details": {"cache_read": 4},
            "output_token_details": {"reasoning": 3},
        }
    ).as_record_kwargs() == {
        "input_tokens": 11,
        "cached_input_tokens": 4,
        "output_tokens": 5,
        "reasoning_tokens": 3,
        "total_tokens": 16,
    }


def test_normalize_llm_usage_tolerates_missing_and_partial_usage() -> None:
    assert normalize_llm_usage(None).as_record_kwargs() == {
        "input_tokens": None,
        "cached_input_tokens": None,
        "output_tokens": None,
        "reasoning_tokens": None,
        "total_tokens": None,
    }
    assert normalize_llm_usage({"prompt_tokens": 3}).as_record_kwargs() == {
        "input_tokens": 3,
        "cached_input_tokens": None,
        "output_tokens": None,
        "reasoning_tokens": None,
        "total_tokens": None,
    }


def test_dict_or_none_and_json_safe_preserve_public_safe_payloads() -> None:
    identifier = uuid4()
    value = SimpleNamespace(
        prompt_tokens=3,
        cost=Decimal("0.12"),
        uuid=identifier,
        _private="hidden",
    )

    assert dict_or_none(value) == {
        "prompt_tokens": 3,
        "cost": "0.12",
        "uuid": str(identifier),
    }
    assert json_safe({"items": (Decimal("1.2"), identifier)}) == {
        "items": ["1.2", str(identifier)]
    }


def test_safe_litellm_response_metadata_excludes_choices_content() -> None:
    metadata = safe_litellm_response_metadata(
        {
            "id": "completion-id",
            "model": "provider/model",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": "do not persist"},
                }
            ],
            "_hidden_params": {
                "response_cost": Decimal("0.0012"),
                "api_key": "secret",
            },
        }
    )

    assert metadata == {
        "id": "completion-id",
        "model": "provider/model",
        "finish_reasons": ["stop"],
        "hidden_params": {"response_cost": "0.0012"},
    }
    assert "choices" not in metadata


def test_safe_chat_response_metadata_uses_chat_allowlist() -> None:
    metadata = safe_chat_response_metadata(
        {
            "model_name": "usage-model",
            "token_usage": {"prompt_tokens": 10},
            "hidden_params": {"custom_llm_provider": "zai", "api_key": "secret"},
            "messages": ["do not persist"],
        }
    )

    assert metadata == {
        "model_name": "usage-model",
        "token_usage": {"prompt_tokens": 10},
        "hidden_params": {"custom_llm_provider": "zai"},
    }


def test_safe_zai_response_metadata_uses_zai_allowlist() -> None:
    response = SimpleNamespace(
        id="response-id",
        model="glm-5.1",
        usage={"prompt_tokens": 10},
        _hidden_params={"response_cost": "0.0025", "api_key": "secret"},
    )

    assert safe_zai_response_metadata(response, usage=response.usage) == {
        "id": "response-id",
        "model": "glm-5.1",
        "token_usage": {"prompt_tokens": 10},
        "hidden_params": {"response_cost": "0.0025"},
    }


def test_litellm_completion_cost_sources(monkeypatch) -> None:
    assert litellm_completion_cost(
        {"choices": []},
        {"_hidden_params": {"response_cost": 0.0012}},
    ) == (Decimal("0.0012"), "litellm_response")
    assert litellm_completion_cost(
        {"id": "completion-id", "model": "gpt-4o-mini", "choices": []},
        {"choices": [], "usage": None},
    ) == (None, "unavailable")

    monkeypatch.setitem(
        sys.modules,
        "litellm",
        SimpleNamespace(completion_cost=lambda completion_response: "0.0042"),
    )
    normalized = NormalizedLlmUsage(
        input_tokens=10,
        cached_input_tokens=None,
        output_tokens=5,
        reasoning_tokens=None,
        total_tokens=15,
    )

    assert litellm_completion_cost(
        {"id": "completion-id"},
        {"usage": {"prompt_tokens": 10, "completion_tokens": 5}},
        normalized_usage=normalized,
    ) == (Decimal("0.0042"), "litellm_calculated")


def test_response_metadata_cost_sources() -> None:
    assert response_metadata_cost({"hidden_params": {"response_cost": "0.0012"}}) == (
        Decimal("0.0012"),
        "response_metadata",
    )
    assert response_metadata_cost(None) == (None, "unavailable")


def test_langchain_usage_metadata_from_raw_usage_requires_core_counts() -> None:
    assert langchain_usage_metadata_from_raw_usage(
        {
            "prompt_tokens": 9,
            "completion_tokens": 4,
            "total_tokens": 13,
            "prompt_tokens_details": {"cached_tokens": 3},
            "completion_tokens_details": {"reasoning_tokens": 2},
        }
    ) == {
        "input_tokens": 9,
        "output_tokens": 4,
        "total_tokens": 13,
        "input_token_details": {"cache_read": 3},
        "output_token_details": {"reasoning": 2},
    }
    assert langchain_usage_metadata_from_raw_usage({"prompt_tokens": 9}) is None
