from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

from app.core.config import get_settings
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
    ExtractionConfigResolver,
)
from app.llm_registry.contracts import ProviderModelRef
from app.llm_registry.task_routing import LlmTaskKind


async def test_worker_resolves_symbolic_pair_against_current_provider_state(
    session_factory,
    monkeypatch,
) -> None:
    provider_state = {
        "api_key": "first-secret",
        "base_url": "https://first.example.test/v1",
    }
    calls: list[tuple[ProviderModelRef, LlmTaskKind, str | None]] = []

    class _Registry:
        def __init__(self, session) -> None:
            del session

        async def resolve_captured_reference(
            self,
            model_ref,
            *,
            task_kind,
            settings,
            reasoning_effort,
            captured_api_protocol,
            captured_reasoning_control_kind,
        ):
            del settings
            calls.append((model_ref, task_kind, reasoning_effort))
            assert captured_api_protocol == "chat_completions"
            assert captured_reasoning_control_kind == "effort"
            return SimpleNamespace(
                api_key=provider_state["api_key"],
                remote_model_id=model_ref.remote_model_id,
                provider_slug=model_ref.provider_slug,
                adapter_family="openai",
                base_url=provider_state["base_url"],
                reasoning_effort=reasoning_effort,
                reasoning_control_kind=captured_reasoning_control_kind,
                api_protocol="chat_completions",
            )

    monkeypatch.setattr(
        "app.ingestion.extraction_config_handoff.LlmTaskRouter",
        _Registry,
    )
    reference = ExtractionConfigReference(
        model_ref=ProviderModelRef(
            provider_slug="openai",
            remote_model_id="stable-model",
        ),
        chunk_limit=12_000,
        api_protocol="chat_completions",
        reasoning_effort="high",
        reasoning_control_kind="effort",
    ).to_task_arg()
    resolver = ExtractionConfigResolver(session_factory, settings=get_settings())

    first = await resolver.resolve_task_reference(reference, document_id=uuid4())
    provider_state.update(
        api_key="rotated-secret",
        base_url="https://rotated.example.test/v1",
    )
    second = await resolver.resolve_task_reference(reference, document_id=uuid4())

    assert first.api_key == "first-secret"
    assert first.base_url == "https://first.example.test/v1"
    assert first.api_key not in repr(first)
    assert second.api_key == "rotated-secret"
    assert second.base_url == "https://rotated.example.test/v1"
    assert second.api_key not in repr(second)
    assert second.model == "stable-model"
    assert second.chunk_limit == 12_000
    assert calls == [
        (
            ProviderModelRef("openai", "stable-model"),
            LlmTaskKind.STATEMENT_EXTRACTION,
            "high",
        ),
        (
            ProviderModelRef("openai", "stable-model"),
            LlmTaskKind.STATEMENT_EXTRACTION,
            "high",
        ),
    ]
    assert "secret" not in repr(reference)
