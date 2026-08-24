from __future__ import annotations

import pytest

from app.llm_registry import reasoning_capabilities
from app.llm_registry.reasoning_capabilities import (
    freeze_model_execution_facts,
    reasoning_control_for_model,
    reasoning_control_from_execution_facts,
)


def _stub_litellm_metadata(
    monkeypatch: pytest.MonkeyPatch,
    *,
    provider: str,
    model: str,
    supported_parameters: list[str],
    metadata: dict[str, object],
) -> None:
    monkeypatch.setattr(
        reasoning_capabilities.litellm,
        "model_cost",
        {f"{provider}/{model}": metadata},
    )
    monkeypatch.setattr(
        reasoning_capabilities.litellm,
        "get_supported_openai_params",
        lambda **_kwargs: supported_parameters,
    )
    monkeypatch.setattr(
        reasoning_capabilities.litellm,
        "supports_reasoning",
        lambda **_kwargs: metadata.get("supports_reasoning") is True,
    )


@pytest.mark.parametrize(
    ("model", "expected_kind", "expected_options", "expected_default"),
    [
        ("glm-5.3", "effort", ("low", "high", "max"), "max"),
        ("glm-5-turbo", "toggle", ("none", "default"), "default"),
    ],
)
def test_zai_catalog_models_expose_model_dependent_reasoning_controls(
    model: str,
    expected_kind: str,
    expected_options: tuple[str, ...],
    expected_default: str,
) -> None:
    control = reasoning_control_for_model(
        provider_slug="zai",
        remote_model_id=model,
        capability_hints={},
    )

    assert control is not None
    assert control.kind == expected_kind
    assert control.options == expected_options
    assert control.default == expected_default


def test_provider_reasoning_metadata_takes_precedence_over_model_fallback() -> None:
    control = reasoning_control_for_model(
        provider_slug="zai",
        remote_model_id="glm-5.3",
        capability_hints={
            "reasoning_control": {
                "kind": "toggle",
                "options": ["none", "default"],
                "default": "none",
            }
        },
    )

    assert control is not None
    assert control.kind == "toggle"
    assert control.options == ("none", "default")
    assert control.default == "none"


def test_litellm_metadata_exposes_only_supported_reasoning_efforts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_litellm_metadata(
        monkeypatch,
        provider="openai",
        model="gpt-example",
        supported_parameters=["reasoning_effort"],
        metadata={
            "supports_reasoning": True,
            "supports_none_reasoning_effort": True,
            "supports_minimal_reasoning_effort": True,
            "supports_low_reasoning_effort": False,
            "supports_xhigh_reasoning_effort": False,
            "supports_max_reasoning_effort": False,
        },
    )

    control = reasoning_control_for_model(
        provider_slug="openai",
        remote_model_id="gpt-example",
        capability_hints={},
    )

    assert control is not None
    assert control.kind == "effort"
    assert control.options == ("none", "minimal", "medium", "high")
    assert control.default == "medium"


def test_litellm_gpt5_baseline_and_opt_in_efforts_are_combined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_litellm_metadata(
        monkeypatch,
        provider="openai",
        model="gpt-5.2",
        supported_parameters=["reasoning_effort"],
        metadata={
            "supports_reasoning": True,
            "supports_none_reasoning_effort": True,
            "supports_minimal_reasoning_effort": True,
            "supports_xhigh_reasoning_effort": True,
        },
    )

    control = reasoning_control_for_model(
        provider_slug="openai",
        remote_model_id="gpt-5.2",
        capability_hints={},
    )

    assert control is not None
    assert control.options == ("none", "minimal", "low", "medium", "high", "xhigh")


def test_litellm_thinking_only_model_uses_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_litellm_metadata(
        monkeypatch,
        provider="openrouter",
        model="vendor/thinking-model",
        supported_parameters=["thinking"],
        metadata={"supports_reasoning": True},
    )

    control = reasoning_control_for_model(
        provider_slug="openrouter",
        remote_model_id="vendor/thinking-model",
        capability_hints={},
    )

    assert control is not None
    assert control.kind == "toggle"
    assert control.options == ("none", "default")


def test_litellm_provider_wide_parameters_do_not_enable_non_reasoning_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_litellm_metadata(
        monkeypatch,
        provider="openrouter",
        model="vendor/plain-model",
        supported_parameters=["reasoning_effort", "thinking"],
        metadata={"supports_reasoning": False},
    )

    control = reasoning_control_for_model(
        provider_slug="openrouter",
        remote_model_id="vendor/plain-model",
        capability_hints={},
    )

    assert control is None


def test_execution_facts_freeze_only_typed_reasoning_control() -> None:
    facts = freeze_model_execution_facts(
        provider_slug="zai",
        remote_model_id="glm-5.3",
        provider_hints={"vision": True, "mutable_provider_note": {"x": 1}},
    )

    assert facts == {
        "schema_version": 1,
        "reasoning_control": {
            "kind": "effort",
            "options": ["low", "high", "max"],
            "default": "max",
        },
    }
    assert reasoning_control_from_execution_facts(facts) == (
        reasoning_control_for_model(
            provider_slug="zai", remote_model_id="glm-5.3", capability_hints={}
        )
    )


@pytest.mark.parametrize(
    "facts",
    [
        {},
        {"schema_version": True, "reasoning_control": None},
        {"schema_version": 1, "reasoning_control": None, "unknown": True},
        {
            "schema_version": 1,
            "reasoning_control": {
                "kind": "effort",
                "options": ["low", 1],
                "default": "low",
            },
        },
    ],
)
def test_execution_facts_reject_noncanonical_storage(facts: object) -> None:
    with pytest.raises(ValueError):
        reasoning_control_from_execution_facts(facts)
