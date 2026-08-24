from __future__ import annotations

from decimal import Decimal
import sys
from types import SimpleNamespace

from doc_processing.llm_io.usage import (
    NormalizedLlmUsage,
    langchain_usage_metadata_from_raw_usage,
    litellm_completion_cost,
    normalize_llm_usage,
    response_cost_metadata,
    response_metadata_cost,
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


def test_response_cost_metadata_excludes_wide_provider_payload() -> None:
    response = SimpleNamespace(
        id="response-id",
        model="glm-5.1",
        usage={"prompt_tokens": 10},
        _hidden_params={"response_cost": "0.0025", "api_key": "secret"},
    )

    assert response_cost_metadata(response) == {
        "hidden_params": {"response_cost": "0.0025"},
    }


def test_litellm_completion_cost_sources(monkeypatch) -> None:
    assert litellm_completion_cost(
        {"choices": []},
        {"_hidden_params": {"response_cost": 0.0012}},
    ) == Decimal("0.0012")
    assert (
        litellm_completion_cost(
            {"id": "completion-id", "model": "gpt-4o-mini", "choices": []},
            {"choices": [], "usage": None},
        )
        is None
    )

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
    ) == Decimal("0.0042")


def test_response_metadata_cost_sources() -> None:
    assert response_metadata_cost(
        {"hidden_params": {"response_cost": "0.0012"}}
    ) == Decimal("0.0012")
    assert response_metadata_cost(None) is None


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
    assert langchain_usage_metadata_from_raw_usage({"prompt_tokens": "invalid"}) is None
