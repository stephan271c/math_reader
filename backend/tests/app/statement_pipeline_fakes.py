from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import json
from typing import Any

from doc_processing.extraction.contracts import ExtractionConfig
from doc_processing.extraction.statement_pipeline import StatementPipelineResult
from doc_processing.reconciliation.contracts import RECONCILIATION_POLICY_VERSION
from doc_processing.reconciliation.observability import (
    ProofDecisionCounts,
    ReconciliationObservabilitySummary,
    StatementLinkCounts,
)


def _empty_reconciliation_summary() -> ReconciliationObservabilitySummary:
    return ReconciliationObservabilitySummary(
        policy_version=RECONCILIATION_POLICY_VERSION,
        link_counts=StatementLinkCounts(),
        proof_counts=ProofDecisionCounts(0, 0, 0, 0, 0, 0, 0, 0),
    )


def build_statement_pipeline_result(
    payload: Mapping[str, Any],
    *,
    reconciliation_summary: ReconciliationObservabilitySummary | None = None,
) -> StatementPipelineResult:
    """Build app test doubles through the production result boundary."""

    return StatementPipelineResult.from_pipeline_data(
        chunking=payload["chunking"],
        extraction=payload["extraction"],
        enrichment=payload["enrichment"],
        resolved_statements=payload["resolved_statements"],
        reconciliation_summary=(
            reconciliation_summary or _empty_reconciliation_summary()
        ),
    )


def deterministic_extraction_config(
    *,
    model: str = "provider/test-model",
) -> ExtractionConfig:
    """Build an extraction config that is inert except at the transport boundary."""

    return ExtractionConfig(
        api_key="test-transport-api-key",
        base_url="https://provider.example.test/v1",
        custom_llm_provider="openai",
        model=model,
        concurrency=1,
        delay_seconds=0,
        delay_after_request=0,
    )


def install_statement_litellm_transport(
    monkeypatch: Any,
    *,
    statements: Sequence[Mapping[str, Any]] | None = None,
    model: str = "provider/test-model",
    usage: Mapping[str, object] | None = None,
) -> list[dict[str, Any]]:
    """Install a deterministic fake at the real LiteLLM transport boundary."""

    calls: list[dict[str, Any]] = []
    response_statements = deepcopy([dict(statement) for statement in statements or ()])
    response_usage = dict(
        usage
        or {
            "prompt_tokens": 10,
            "completion_tokens": 6,
            "total_tokens": 16,
        }
    )

    class _Completion:
        def model_dump(self) -> dict[str, Any]:
            return {
                "id": "test-completion-id",
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {"response": response_statements},
                                ensure_ascii=False,
                            ),
                        },
                    }
                ],
                "usage": response_usage,
            }

    async def fake_acompletion(**kwargs: Any) -> _Completion:
        calls.append(deepcopy(kwargs))
        return _Completion()

    monkeypatch.setattr(
        "doc_processing.llm_io.litellm_client._load_litellm_runtime",
        lambda: (
            fake_acompletion,
            RuntimeError,
            RuntimeError,
            RuntimeError,
        ),
    )
    return calls


__all__ = [
    "build_statement_pipeline_result",
    "deterministic_extraction_config",
    "install_statement_litellm_transport",
]
