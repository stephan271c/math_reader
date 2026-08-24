from __future__ import annotations

import json
import sys
from importlib.metadata import version
from pathlib import Path
from types import ModuleType

import pytest

from tests.app.db.migration_test_support import load_migration_module


def test_0090_preserves_already_canonical_null_facts_without_runtime_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_migration_module("0090_exact_production_schema.py")
    canonical = {"schema_version": 1, "reasoning_control": None}
    source = Path(module.__file__).read_text(encoding="utf-8")

    assert "from app." not in source
    assert "import app." not in source
    assert "litellm" not in source

    first = module._canonical_execution_facts(
        provider_slug="openai",
        remote_model_id="gpt-5",
        raw_hints=canonical,
    )
    poison = ModuleType("app.llm_registry.reasoning_capabilities")
    poison.freeze_model_execution_facts = lambda **_kwargs: (_ for _ in ()).throw(  # type: ignore[attr-defined]
        AssertionError("0090 must not consult runtime model metadata")
    )
    monkeypatch.setitem(
        sys.modules,
        "app.llm_registry.reasoning_capabilities",
        poison,
    )
    second = module._canonical_execution_facts(
        provider_slug="openai",
        remote_model_id="gpt-5",
        raw_hints=canonical,
    )

    assert first == second == canonical


def test_0090_exact_snapshot_matches_complete_pinned_runtime_catalog() -> None:
    module = load_migration_module("0090_exact_production_schema.py")
    rows = json.loads(
        (
            Path(__file__).parents[2] / "fixtures/litellm_1_83_reasoning_controls.json"
        ).read_text(encoding="utf-8")
    )
    expected = {
        (row["provider_slug"], row["remote_model_id"]): (
            row["kind"],
            tuple(row["options"]),
            row["default"],
        )
        for row in rows
    }

    assert version("litellm") == "1.83.0"
    assert len(expected) == len(rows)
    assert sum(
        len(identities)
        for _control, identities in module._PINNED_1_83_MODEL_CONTROL_GROUPS
    ) == len(module._PINNED_1_83_MODEL_CONTROLS)
    assert len(module._PINNED_1_83_MODEL_CONTROLS) == 148
    assert module._PINNED_1_83_MODEL_CONTROLS == expected
    for (
        provider_slug,
        remote_model_id,
    ), expected in module._PINNED_1_83_MODEL_CONTROLS.items():
        raw = module._release_pinned_reasoning_control(
            provider_slug=provider_slug,
            remote_model_id=remote_model_id,
        )
        assert raw is not None
        assert (raw["kind"], tuple(raw["options"]), raw["default"]) == expected


@pytest.mark.parametrize(
    ("provider_slug", "remote_model_id", "expected"),
    [
        (
            "openai",
            "gpt-5.2-chat-latest",
            ("effort", ("minimal", "low", "medium", "high"), "medium"),
        ),
        (
            "openai",
            "gpt-5.2-pro",
            (
                "effort",
                ("minimal", "low", "medium", "high", "xhigh"),
                "medium",
            ),
        ),
        (
            "openai",
            "gpt-5.4",
            (
                "effort",
                ("none", "minimal", "low", "medium", "high", "xhigh"),
                "medium",
            ),
        ),
        (
            "openai",
            "gpt-5.3-codex",
            ("effort", ("minimal", "low", "medium", "high"), "medium"),
        ),
        ("openai", "gpt-5-chat-latest", None),
        ("openai", "o1-mini", None),
        ("anthropic", "claude-3-7-sonnet", None),
        (
            "anthropic",
            "claude-haiku-4-5",
            (
                "effort",
                ("none", "minimal", "low", "medium", "high"),
                "medium",
            ),
        ),
        ("anthropic", "claude-opus-4", None),
        (
            "anthropic",
            "claude-opus-4-1",
            (
                "effort",
                ("none", "minimal", "low", "medium", "high"),
                "medium",
            ),
        ),
        (
            "anthropic",
            "claude-opus-4-6",
            (
                "effort",
                ("none", "minimal", "low", "medium", "high", "max"),
                "medium",
            ),
        ),
        (
            "anthropic",
            "claude-sonnet-4-6",
            (
                "effort",
                ("none", "minimal", "low", "medium", "high", "max"),
                "medium",
            ),
        ),
        (
            "openrouter",
            "openai/gpt-5.2-pro",
            ("effort", ("low", "medium", "high"), "medium"),
        ),
        (
            "openrouter",
            "anthropic/claude-opus-4.6",
            ("effort", ("low", "medium", "high", "max"), "medium"),
        ),
        ("openrouter", "anthropic/claude-opus-4-1", None),
        ("openai", "gpt-5.2-not-in-pinned-release", None),
        ("zai", "glm-4.7-not-in-pinned-release", None),
    ],
)
def test_0090_exact_snapshot_preserves_variant_specific_decisions(
    provider_slug: str,
    remote_model_id: str,
    expected: tuple[str, tuple[str, ...], str] | None,
) -> None:
    module = load_migration_module("0090_exact_production_schema.py")

    raw = module._release_pinned_reasoning_control(
        provider_slug=provider_slug,
        remote_model_id=remote_model_id,
    )
    actual = (
        None if raw is None else (raw["kind"], tuple(raw["options"]), raw["default"])
    )

    assert actual == expected


def test_0090_uses_only_frozen_local_legacy_reasoning_rules() -> None:
    module = load_migration_module("0090_exact_production_schema.py")

    assert module._canonical_execution_facts(
        provider_slug="zai",
        remote_model_id="GLM-5.3",
        raw_hints={"mutable_provider_note": {"ignored": True}},
    ) == {
        "schema_version": 1,
        "reasoning_control": {
            "kind": "effort",
            "options": ["low", "high", "max"],
            "default": "max",
        },
    }


@pytest.mark.parametrize(
    (
        "provider_slug",
        "remote_model_id",
        "raw_hints",
        "expected_options",
        "expected_fingerprint",
    ),
    [
        (
            "openai",
            "gpt-5",
            {},
            ["minimal", "low", "medium", "high"],
            "247c385136ae54eaec9cacc8bc3fdb9c42e92138acd498818c7b13c1ee4e993b",
        ),
        (
            "openai",
            "o3",
            {"supported_parameters": ["temperature"]},
            ["low", "medium", "high"],
            "b07c46cdea3edfbe508a39c0dc1b7e3935fceb4ccfae729bd139fff01f1e197a",
        ),
        (
            "anthropic",
            "claude-sonnet-4-5",
            {},
            ["none", "minimal", "low", "medium", "high"],
            "05d909e9a5139a1bb4c280209914e49af5083d7f5d0f77698ca9587df3e02cce",
        ),
    ],
)
def test_0090_vendors_release_pinned_reasoning_for_incomplete_legacy_hints(
    provider_slug: str,
    remote_model_id: str,
    raw_hints: dict[str, object],
    expected_options: list[str],
    expected_fingerprint: str,
) -> None:
    module = load_migration_module("0090_exact_production_schema.py")

    facts = module._canonical_execution_facts(
        provider_slug=provider_slug,
        remote_model_id=remote_model_id,
        raw_hints=raw_hints,
    )

    assert facts == {
        "schema_version": 1,
        "reasoning_control": {
            "kind": "effort",
            "options": expected_options,
            "default": "medium",
        },
    }
    fingerprint = module._route_fingerprint(
        {
            "provider_slug": provider_slug,
            "adapter_family": provider_slug,
            "base_url": f"https://{provider_slug}.example/v1",
            "remote_model_id": remote_model_id,
            "context_limit": None,
            "output_limit": None,
        },
        facts,
    )
    assert fingerprint == expected_fingerprint
    assert module._canonical_execution_facts(
        provider_slug="unknown",
        remote_model_id="model",
        raw_hints={"supported_parameters": ["thinking"]},
    ) == {
        "schema_version": 1,
        "reasoning_control": {
            "kind": "toggle",
            "options": ["none", "default"],
            "default": "default",
        },
    }


@pytest.mark.parametrize(
    "raw_hints",
    [
        {"schema_version": 1, "reasoning_control": None, "extra": True},
        {"schema_version": 1, "reasoning_control": {"kind": 1}},
        {"supported_parameters": ["thinking", 7]},
    ],
)
def test_0090_rejects_ambiguous_or_malformed_execution_facts(
    raw_hints: dict[str, object],
) -> None:
    module = load_migration_module("0090_exact_production_schema.py")

    with pytest.raises((TypeError, ValueError)):
        module._canonical_execution_facts(
            provider_slug="openai",
            remote_model_id="gpt-5",
            raw_hints=raw_hints,
        )
