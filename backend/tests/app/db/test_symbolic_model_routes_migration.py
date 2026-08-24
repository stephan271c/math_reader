from __future__ import annotations

from uuid import uuid4

import pytest

from tests.app.db.migration_test_support import load_migration_module


def _compatibility() -> dict[str, object]:
    return {
        "adapter_family": "openai_compatible",
        "adapter_version": 2,
        "reasoning_effort": "medium",
        "thinking_mode": None,
        "preserve_thinking": False,
    }


def test_0089_rewrites_legacy_uuid_ref_to_symbolic_identity() -> None:
    module = load_migration_module("0089_symbolic_model_routes.py")
    rewritten = module._symbolic_ref(
        {
            "schema_version": 2,
            "provider_id": str(uuid4()),
            "model_id": str(uuid4()),
            "remote_model_id": "private/model",
            "adapter_family": "openai_compatible",
            "compatibility_version": None,
            "reasoning_mode": None,
            "compatibility": _compatibility(),
        },
        "fixture",
    )

    assert rewritten == {
        "schema_version": 3,
        "provider_slug": "openai-compatible",
        "remote_model_id": "private/model",
        "compatibility": _compatibility(),
    }
    assert "provider_id" not in rewritten
    assert "model_id" not in rewritten
    assert "base_url" not in rewritten


def test_0089_rejects_malformed_present_legacy_ref() -> None:
    module = load_migration_module("0089_symbolic_model_routes.py")
    with pytest.raises(RuntimeError, match="unsupported model identity"):
        module._symbolic_ref({"schema_version": 2}, "fixture")


def test_0089_rejects_malformed_legacy_uuid_identity() -> None:
    module = load_migration_module("0089_symbolic_model_routes.py")
    with pytest.raises(RuntimeError, match="invalid model identity"):
        module._symbolic_ref(
            {
                "schema_version": 2,
                "provider_id": "not-a-uuid",
                "model_id": str(uuid4()),
                "remote_model_id": "private/model",
                "adapter_family": "openai_compatible",
                "compatibility_version": None,
                "reasoning_mode": None,
                "compatibility": _compatibility(),
            },
            "fixture",
        )


def test_0089_preserves_only_compatibility_for_version_one_history() -> None:
    module = load_migration_module("0089_symbolic_model_routes.py")
    rewritten = module._symbolic_ref(
        {
            "schema_version": 1,
            "provider_id": str(uuid4()),
            "model_id": str(uuid4()),
            "remote_model_id": "legacy-model",
            "adapter_family": "anthropic",
            "compatibility_version": 1,
            "reasoning_mode": "historical-detail-is-not-retained",
            "compatibility": None,
        },
        "fixture",
    )

    assert rewritten["provider_slug"] == "anthropic"
    assert rewritten["remote_model_id"] == "legacy-model"
    assert rewritten["compatibility"] == {
        "adapter_family": "legacy_anthropic",
        "adapter_version": 1,
        "reasoning_effort": None,
        "thinking_mode": None,
        "preserve_thinking": False,
    }
