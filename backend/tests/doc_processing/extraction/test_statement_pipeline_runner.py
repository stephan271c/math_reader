from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Mapping
from dataclasses import replace
from types import SimpleNamespace

import pytest

import doc_processing.extraction.extraction_runner as extraction_runner_module
import doc_processing.extraction.statement_location as statement_location_module
from doc_processing.extraction.chunks import MarkdownChunk
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    ExtractionStageResult,
    StatementPipelineConfig,
)
from doc_processing.extraction.extraction_runner import (
    ExtractionCacheContext,
    _run_llm_extraction,
    build_extraction_run_key,
    run_live_extraction_async,
)
from doc_processing.extraction.normalization import ExtractionOutputContractError
from doc_processing.extraction.parts import (
    ExtractionPartPayloadError,
    FlattenedStatement,
)
from doc_processing.extraction.region_enrichment import _pre_reconciliation_locations
from doc_processing.extraction.statement_pipeline import (
    StatementPipelineResult,
    run_post_extraction_pipeline_async,
    run_statement_pipeline,
    run_statement_pipeline_async,
)
from doc_processing.extraction.statement_spans import (
    LocatedSpan,
    build_next_statement_boundary_index,
)
from doc_processing.reconciliation import ReconciliationPolicy
from doc_processing.reconciliation.contracts import RECONCILIATION_POLICY_VERSION
from doc_processing.reconciliation.observability import (
    ProofDecisionCounts,
    ReconciliationObservabilitySummary,
    StatementLinkCounts,
)
from doc_processing.references.tex_overlay import TexReferenceProjectionTotals
from tests.doc_processing.extraction.statement_pipeline_scenarios import (
    _empty_reconciliation_summary,
    _normalized_payload,
    _ocr_block,
    _pdf_backed_layout_context,
    _statement_payload,
    build_test_extraction_stage_result,
)


def _provider_completion(
    response: object,
    *,
    finish_reason: str = "stop",
) -> dict[str, object]:
    return {
        "model": "provider-model",
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        "choices": [
            {
                "message": {"content": json.dumps(response)},
                "finish_reason": finish_reason,
            }
        ],
    }


class _NoopExtractionClient:
    async def close(self) -> None:
        return None


class _RecordingExtractionCache:
    def __init__(self) -> None:
        self.stored: dict[str, dict] = {}
        self.writes: list[str] = []

    async def load_parts(self, *, run_key, chunks):
        del run_key, chunks
        return dict(self.stored)

    async def store_part(self, *, run_key, chunk, payload):
        del run_key
        self.writes.append(chunk.chunk_id)
        self.stored[chunk.chunk_id] = payload


def test_pipeline_result_serializes_one_typed_reconciliation_authority() -> None:
    summary = ReconciliationObservabilitySummary(
        policy_version=RECONCILIATION_POLICY_VERSION,
        link_counts=StatementLinkCounts(
            total=3,
            linked=1,
            unlinked=2,
            by_no_link_reason=(("no_admissible_pair", 2),),
        ),
        proof_counts=ProofDecisionCounts(6, 7, 8, 9, 10, 11, 12, 13),
        reference_projection_totals=TexReferenceProjectionTotals(
            14, 15, 16, 17, 18, 19, 20, 21
        ),
        reference_projection_outcome="full_tex_projection",
    )
    result = StatementPipelineResult.from_pipeline_data(
        chunking={"chunk_count": 1},
        extraction={"processed": 1},
        enrichment={
            "statements_total": 1,
            "reconciliation_totals": {"matched": 999},
            "reference_projection_totals": {"mentions_considered": 999},
        },
        resolved_statements={
            "statements": [],
            "summary": {"reconciliation": {"policy_version": "divergent"}},
        },
        reconciliation_summary=summary,
    )

    payload = result.to_payload()
    summary_payload = summary.to_payload()
    assert not isinstance(result, Mapping)
    with pytest.raises(TypeError):
        result["resolved_statements"]  # type: ignore[index]
    assert result.reconciliation_summary is summary
    assert result.resolved_statements["statements"] == []
    assert payload["resolved_statements"]["summary"]["reconciliation"] == (
        summary_payload
    )
    assert (
        payload["enrichment"]["reconciliation_totals"] == summary_payload["link_counts"]
    )
    assert (
        payload["enrichment"]["reference_projection_totals"]
        == summary_payload["reference_projection_totals"]
    )
    assert json.loads(json.dumps(payload)) == payload

    payload["resolved_statements"]["summary"]["reconciliation"]["policy_version"] = (
        "mutated"
    )
    assert (
        result.to_payload()["resolved_statements"]["summary"]["reconciliation"]
        == summary_payload
    )
    assert result.reconciliation_summary.to_payload() == summary_payload

    with pytest.raises(TypeError, match="from_pipeline_data"):
        StatementPipelineResult(
            _payload=payload,
            reconciliation_summary=summary,
        )


def test_pre_reconciliation_retains_bounded_noncanonical_location() -> None:
    statement_text = (
        "Every bounded sequence in this complete metric space has a convergent "
        "subsequence with the stated limiting property."
    )
    statement = FlattenedStatement.from_payload(
        {
            **_statement_payload(statement=statement_text),
            "index": 0,
            "part_file": "part.json",
            "part_statement_index": 0,
        }
    )

    locations = _pre_reconciliation_locations(
        [statement],
        statement_source_scopes={},
        document_markdown=statement_text[:60],
    )

    result = locations[0]
    assert result.canonical_location is None
    assert result.location.document_span is not None
    assert result.abstention_reason == "noncanonical_location"


def test_pre_reconciliation_does_not_promote_ambiguous_exact_alternative() -> None:
    statement_text = "Lemma. Every compact metric space is complete."
    document_markdown = f"{statement_text}\n\n{statement_text}"
    statement = FlattenedStatement.from_payload(
        {
            **_statement_payload(statement=statement_text),
            "index": 0,
            "part_file": "part.json",
            "part_statement_index": 0,
        }
    )

    locations = _pre_reconciliation_locations(
        [statement],
        statement_source_scopes={},
        document_markdown=document_markdown,
    )

    result = locations[0]
    assert result.location.document_span is None
    assert result.canonical_location is None
    assert result.location.tie_count == 2
    assert len(result.location.alternatives) == 2


def test_indexed_next_statement_boundary_skips_unlocated_later_statement() -> None:
    statements: list[Mapping[str, object]] = [
        {"statement": "First statement"},
        {"statement": "Later statement"},
    ]
    spans = [
        LocatedSpan(
            source_span=None,
            document_span=(0, 15),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
        LocatedSpan(source_span=None, document_span=None),
    ]
    boundary_index = build_next_statement_boundary_index(
        statements=statements,
        statement_spans=spans,
    )

    boundary = boundary_index.after(
        0,
        start_at=15,
    )

    assert boundary.has_later_statement is False
    assert boundary.start is None


def test_next_statement_boundaries_are_part_local() -> None:
    statements: list[Mapping[str, object]] = [
        {"statement": "First part statement"},
        {"statement": "Other part statement"},
        {"statement": "First part successor"},
    ]
    spans = [
        LocatedSpan(
            source_span=None,
            document_span=(0, 10),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
        LocatedSpan(
            source_span=None,
            document_span=(0, 10),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
        LocatedSpan(
            source_span=None,
            document_span=(20, 30),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
    ]
    first_part = ("part:first.json:first", 0, 30)
    other_part = ("part:other.json:other", 0, 10)

    boundary_index = build_next_statement_boundary_index(
        statements=statements,
        statement_spans=spans,
        statement_scope_keys=(first_part, other_part, first_part),
    )

    assert boundary_index.after(0, start_at=0).start == 20
    assert boundary_index.after(1, start_at=0).has_later_statement is False


def test_next_statement_boundaries_reject_overlap_within_one_part() -> None:
    statements: list[Mapping[str, object]] = [
        {"statement": "First"},
        {"statement": "Second"},
    ]
    spans = [
        LocatedSpan(
            source_span=None,
            document_span=(0, 20),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
        LocatedSpan(
            source_span=None,
            document_span=(10, 30),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
    ]
    same_part = ("part:part.json:part", 0, 30)

    with pytest.raises(
        ValueError,
        match="monotonic and disjoint within scope",
    ):
        build_next_statement_boundary_index(
            statements=statements,
            statement_spans=spans,
            statement_scope_keys=(same_part, same_part),
        )


async def test_typed_post_extraction_classifies_admitted_statement_location_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statement_text = "Theorem 1. Every compact metric space is complete."
    calls = 0
    original = statement_location_module.classify_statement_span_offsets

    def counting_classification(**kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        calls += 1
        return original(**kwargs)

    monkeypatch.setattr(
        statement_location_module,
        "classify_statement_span_offsets",
        counting_classification,
    )
    config = StatementPipelineConfig()
    extraction = build_test_extraction_stage_result(
        statement_text,
        [
            _normalized_payload(
                source_file="chunk_001.md",
                response=[_statement_payload(statement=statement_text)],
            )
        ],
    )

    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=statement_text,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=statement_text,
            ocr_blocks=[[_ocr_block(0, statement_text)]],
        ),
        config=config,
        extraction=extraction,
    )

    assert calls == 1
    assert result.to_payload()["extraction"] == extraction.summary


def test_public_live_pipeline_signatures_do_not_accept_fixture_payloads() -> None:
    assert (
        "extraction_payloads"
        not in inspect.signature(run_statement_pipeline_async).parameters
    )
    assert (
        "extraction_payloads"
        not in inspect.signature(run_statement_pipeline).parameters
    )


def test_llm_extraction_accepts_only_complete_cache_context() -> None:
    parameters = inspect.signature(_run_llm_extraction).parameters

    assert "cache_context" in parameters
    assert "extraction_cache" not in parameters
    assert "run_key" not in parameters

    class _Cache:
        async def load_parts(self, *, run_key, chunks):
            return {}

        async def store_part(self, *, run_key, chunk, payload):
            return None

    with pytest.raises(TypeError):
        ExtractionCacheContext(cache=_Cache())  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ExtractionCacheContext(run_key="test-run-key")  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="requires a cache"):
        ExtractionCacheContext(cache=None, run_key="test-run-key")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires a run key"):
        ExtractionCacheContext(cache=_Cache(), run_key="")


async def test_live_extraction_without_cache_does_not_build_run_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_llm_extraction(*args, **kwargs):  # type: ignore[no-untyped-def]
        del args
        assert kwargs["cached_payloads"] == {}
        assert kwargs["cache_context"] is None
        return []

    monkeypatch.setattr(
        extraction_runner_module,
        "build_extraction_run_key",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("run keys are cache-only values")
        ),
    )
    monkeypatch.setattr(
        extraction_runner_module,
        "_run_llm_extraction",
        fake_llm_extraction,
    )

    result = await run_live_extraction_async(
        [],
        ExtractionConfig(api_key="key"),
        markdown_text="",
        chunk_limit=30_000,
    )

    assert result.parts == ()


async def test_missing_api_key_fails_before_chunk_jobs_are_scheduled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduled = False

    async def fail_if_scheduled(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal scheduled
        del args, kwargs
        scheduled = True
        raise AssertionError("missing credentials must fail before job scheduling")

    monkeypatch.setattr(extraction_runner_module, "run_llm_jobs", fail_if_scheduled)

    with pytest.raises(ValueError, match="API key"):
        await run_live_extraction_async(
            [MarkdownChunk("chunk_001", "Theorem 1. Test.", 0, 16, {})],
            ExtractionConfig(api_key=None),
            markdown_text="Theorem 1. Test.",
            chunk_limit=30_000,
        )

    assert scheduled is False


async def test_llm_extraction_passes_custom_provider_to_client(monkeypatch) -> None:
    captured: dict[str, object] = {}

    class _FakeClient:
        async def close(self) -> None:
            captured["closed"] = True

    def fake_get_client(**kwargs):
        captured["client_kwargs"] = kwargs
        return _FakeClient()

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        captured["request_model"] = model
        return _provider_completion([])

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.get_client", fake_get_client
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )
    result = await run_live_extraction_async(
        [
            MarkdownChunk(
                chunk_id="chunk_001",
                source_text="Theorem 1. Test.",
                start=0,
                end=16,
                metadata={},
            )
        ],
        ExtractionConfig(
            api_key="frontend-key",
            base_url="https://api.z.ai/api/paas/v4/",
            custom_llm_provider="zai",
            model="glm-5.1",
            reasoning_effort="none",
            concurrency=1,
            delay_seconds=0,
            delay_after_request=0,
        ),
        markdown_text="Theorem 1. Test.",
        chunk_limit=30_000,
    )

    assert captured["client_kwargs"] == {
        "api_key": "frontend-key",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "custom_llm_provider": "zai",
        "reasoning_effort": "none",
    }
    assert captured["request_model"] == "glm-5.1"
    assert captured["closed"] is True
    assert len(result.parts) == 1
    assert result.summary["provider"] == "llm"


async def test_live_and_test_extraction_share_owned_stage_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    markdown = "First.\n\nSecond."
    chunks = [
        MarkdownChunk("chunk_001", "First.\n", 0, 7, {}),
        MarkdownChunk("chunk_002", "Second.", 8, 15, {}),
    ]
    payloads = [
        _normalized_payload(
            source_file=f"{chunk.chunk_id}.md",
            response=[_statement_payload(statement=chunk.source_text)],
        )
        for chunk in chunks
    ]
    fixture_result = build_test_extraction_stage_result(
        markdown,
        payloads,
        chunk_limit=7,
    )

    async def fake_llm_extraction(*args, **kwargs):  # type: ignore[no-untyped-def]
        del args, kwargs
        return list(fixture_result.parts)

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner._run_llm_extraction",
        fake_llm_extraction,
    )
    provider_result = await run_live_extraction_async(
        chunks,
        ExtractionConfig(provider="llm"),
        markdown_text=markdown,
        chunk_limit=7,
    )

    assert isinstance(fixture_result, ExtractionStageResult)
    assert isinstance(provider_result, ExtractionStageResult)
    assert isinstance(fixture_result.parts, tuple)
    assert isinstance(provider_result.parts, tuple)
    assert [part.source_chunk_id for part in provider_result.parts] == [
        "chunk_001",
        "chunk_002",
    ]
    assert fixture_result.summary == {
        "provider": "test-fixture",
        "model": "fixture-model",
        "prompt_file": "test-owned-fixture",
        "processed": 2,
        "skipped": 0,
        "errors": 0,
    }


@pytest.mark.parametrize("include_valid_candidate", [False, True])
async def test_invalid_provider_candidates_retry_before_caching(
    monkeypatch,
    include_valid_candidate: bool,
) -> None:
    cache_writes: list[tuple[str, dict]] = []
    provider_calls: list[dict[str, object]] = []
    malformed_statement = _statement_payload(statement="Theorem 1. Invalid.")
    del malformed_statement["inferred"]
    first_response = [malformed_statement]
    if include_valid_candidate:
        first_response.insert(
            0,
            _statement_payload(statement="Valid candidate must not be cached alone."),
        )
    corrected_statement = _statement_payload(statement="Theorem 1. Corrected.")

    class _FakeCache:
        async def load_parts(self, *, run_key, chunks):
            return {}

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            cache_writes.append((chunk.chunk_id, payload))

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        provider_calls.append(
            {
                "content": content,
                "system_prompt": system_prompt,
                "llm_call_id": kwargs["llm_call_id"],
            }
        )
        response = first_response if len(provider_calls) == 1 else [corrected_statement]
        return _provider_completion(response)

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.get_client",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )

    cache = _FakeCache()
    parts = await _run_llm_extraction(
        [MarkdownChunk("chunk_001", "Theorem 1. Invalid.", 0, 19, {})],
        ExtractionConfig(
            api_key="key",
            base_url="https://example.test",
            concurrency=1,
            delay_seconds=0,
            delay_after_request=0,
        ),
        system_prompt="Extract statements.",
        cached_payloads={},
        cache_context=ExtractionCacheContext(cache=cache, run_key="test-run-key"),
    )

    assert len(provider_calls) == 2
    assert provider_calls[0]["content"] == provider_calls[1]["content"]
    assert "Output correction:" not in provider_calls[0]["system_prompt"]
    assert "required statement fields" in provider_calls[1]["system_prompt"]
    assert provider_calls[0]["llm_call_id"] != provider_calls[1]["llm_call_id"]
    assert [chunk_id for chunk_id, _payload in cache_writes] == ["chunk_001"]
    assert cache_writes[0][1]["response"] == [corrected_statement]
    assert parts[0].payload["response"] == [corrected_statement]


@pytest.mark.parametrize(
    ("response", "expected_response"),
    [
        pytest.param([], [], id="bare-empty-array"),
        pytest.param({"response": []}, [], id="empty-response-envelope"),
        pytest.param(
            [_statement_payload(statement="Valid first-attempt statement.")],
            [_statement_payload(statement="Valid first-attempt statement.")],
            id="nonempty-array",
        ),
    ],
)
async def test_valid_output_caches_without_retry(
    monkeypatch: pytest.MonkeyPatch,
    response: object,
    expected_response: list[object],
) -> None:
    calls = 0
    cache = _RecordingExtractionCache()
    progress: list[tuple[int, int]] = []

    async def fake_send(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        del args, kwargs
        calls += 1
        return _provider_completion(response)

    monkeypatch.setattr(
        extraction_runner_module, "get_client", lambda **_: _NoopExtractionClient()
    )
    monkeypatch.setattr(extraction_runner_module, "send_llm_request", fake_send)

    parts = await _run_llm_extraction(
        [MarkdownChunk("chunk_001", "No formal statement here.", 0, 25, {})],
        ExtractionConfig(
            api_key="key", concurrency=1, delay_seconds=0, delay_after_request=0
        ),
        system_prompt="Extract statements.",
        cached_payloads={},
        cache_context=ExtractionCacheContext(cache=cache, run_key="run-key"),
        progress_callback=lambda completed, total: progress.append((completed, total)),
    )

    assert calls == 1
    assert cache.writes == ["chunk_001"]
    assert progress == [(1, 1)]
    assert parts[0].payload["response"] == expected_response


async def test_first_singleton_retry_caches_corrected_complete_array(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    singleton = _statement_payload(statement="Only the visible prefix.")
    complete = [
        _statement_payload(statement="First complete statement."),
        _statement_payload(statement="Second complete statement."),
    ]
    responses = iter((_provider_completion(singleton), _provider_completion(complete)))
    call_ids: list[str] = []
    cache = _RecordingExtractionCache()
    progress: list[tuple[int, int]] = []

    async def fake_send(*args, **kwargs):  # type: ignore[no-untyped-def]
        del args
        call_ids.append(kwargs["llm_call_id"])
        return next(responses)

    monkeypatch.setattr(
        extraction_runner_module, "get_client", lambda **_: _NoopExtractionClient()
    )
    monkeypatch.setattr(extraction_runner_module, "send_llm_request", fake_send)

    [part] = await _run_llm_extraction(
        [MarkdownChunk("chunk_001", "Source chunk.", 0, 13, {})],
        ExtractionConfig(
            api_key="key", concurrency=1, delay_seconds=0, delay_after_request=0
        ),
        system_prompt="Extract statements.",
        cached_payloads={},
        cache_context=ExtractionCacheContext(cache=cache, run_key="run-key"),
        progress_callback=lambda completed, total: progress.append((completed, total)),
    )

    assert len(set(call_ids)) == 2
    assert cache.writes == ["chunk_001"]
    assert progress == [(1, 1)]
    assert part.payload["response"] == complete


@pytest.mark.parametrize(
    "first_content",
    [
        pytest.param("singleton", id="singleton-first"),
        pytest.param("not-json", id="malformed-first"),
    ],
)
async def test_second_complete_singleton_is_canonicalized(
    monkeypatch: pytest.MonkeyPatch,
    first_content: str,
) -> None:
    singleton = _statement_payload(statement="A genuine singleton statement.")
    first_completion = (
        _provider_completion(singleton)
        if first_content == "singleton"
        else {
            "model": "provider-model",
            "choices": [{"finish_reason": "stop", "message": {"content": "not-json"}}],
        }
    )
    responses = iter((first_completion, _provider_completion(singleton)))
    cache = _RecordingExtractionCache()

    async def fake_send(*args, **kwargs):  # type: ignore[no-untyped-def]
        del args, kwargs
        return next(responses)

    monkeypatch.setattr(
        extraction_runner_module, "get_client", lambda **_: _NoopExtractionClient()
    )
    monkeypatch.setattr(extraction_runner_module, "send_llm_request", fake_send)

    [part] = await _run_llm_extraction(
        [MarkdownChunk("chunk_001", "Source chunk.", 0, 13, {})],
        ExtractionConfig(
            api_key="key", concurrency=1, delay_seconds=0, delay_after_request=0
        ),
        system_prompt="Extract statements.",
        cached_payloads={},
        cache_context=ExtractionCacheContext(cache=cache, run_key="run-key"),
    )

    assert part.payload["response"] == [singleton]
    assert cache.writes == ["chunk_001"]


async def test_truncated_array_inner_object_retries_instead_of_caching_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    singleton = _statement_payload(statement="Balanced inner statement.")
    corrected = [_statement_payload(statement="Corrected full statement list.")]
    truncated = f'[{json.dumps(singleton)}, {{"type":'
    responses = iter(
        (
            {
                "model": "provider-model",
                "choices": [
                    {"finish_reason": "stop", "message": {"content": truncated}}
                ],
            },
            _provider_completion(corrected),
        )
    )
    cache = _RecordingExtractionCache()

    async def fake_send(*args, **kwargs):  # type: ignore[no-untyped-def]
        del args, kwargs
        return next(responses)

    monkeypatch.setattr(
        extraction_runner_module, "get_client", lambda **_: _NoopExtractionClient()
    )
    monkeypatch.setattr(extraction_runner_module, "send_llm_request", fake_send)

    [part] = await _run_llm_extraction(
        [MarkdownChunk("chunk_001", "Source chunk.", 0, 13, {})],
        ExtractionConfig(
            api_key="key", concurrency=1, delay_seconds=0, delay_after_request=0
        ),
        system_prompt="Extract statements.",
        cached_payloads={},
        cache_context=ExtractionCacheContext(cache=cache, run_key="run-key"),
    )

    assert part.payload["response"] == corrected
    assert cache.writes == ["chunk_001"]


async def test_exhausted_output_retry_leaves_chunk_uncached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = _RecordingExtractionCache()
    calls = 0

    async def fake_send(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        del args, kwargs
        calls += 1
        return {
            "model": "provider-model",
            "choices": [{"finish_reason": "length", "message": {"content": "["}}],
        }

    monkeypatch.setattr(
        extraction_runner_module, "get_client", lambda **_: _NoopExtractionClient()
    )
    monkeypatch.setattr(extraction_runner_module, "send_llm_request", fake_send)

    with pytest.raises(ExtractionOutputContractError):
        await _run_llm_extraction(
            [MarkdownChunk("chunk_001", "Source chunk.", 0, 13, {})],
            ExtractionConfig(
                api_key="key", concurrency=1, delay_seconds=0, delay_after_request=0
            ),
            system_prompt="Extract statements.",
            cached_payloads={},
            cache_context=ExtractionCacheContext(cache=cache, run_key="run-key"),
        )

    assert calls == 2
    assert cache.writes == []


async def test_each_chunk_owns_retry_budget_and_later_chunks_still_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = _RecordingExtractionCache()
    calls = {"bad": 0, "retry-success": 0, "valid": 0}
    progress: list[tuple[int, int]] = []

    async def fake_send(client, content, system_prompt, model, **kwargs):
        del client, system_prompt, model, kwargs
        calls[content] += 1
        await asyncio.sleep(0)
        if content == "bad":
            return {"choices": [{"message": {"content": "truncated ["}}]}
        if content == "retry-success" and calls[content] == 1:
            return {"choices": [{"message": {"content": ""}}]}
        return _provider_completion(
            [_statement_payload(statement=f"Statement from {content}.")]
        )

    monkeypatch.setattr(
        extraction_runner_module, "get_client", lambda **_: _NoopExtractionClient()
    )
    monkeypatch.setattr(extraction_runner_module, "send_llm_request", fake_send)
    chunks = [
        MarkdownChunk("chunk_001", "bad", 0, 3, {}),
        MarkdownChunk("chunk_002", "retry-success", 4, 17, {}),
        MarkdownChunk("chunk_003", "valid", 18, 23, {}),
    ]

    with pytest.raises(ExtractionOutputContractError):
        await _run_llm_extraction(
            chunks,
            ExtractionConfig(
                api_key="key", concurrency=3, delay_seconds=0, delay_after_request=0
            ),
            system_prompt="Extract statements.",
            cached_payloads={},
            cache_context=ExtractionCacheContext(cache=cache, run_key="run-key"),
            progress_callback=lambda completed, total: progress.append(
                (completed, total)
            ),
        )

    assert calls == {"bad": 2, "retry-success": 2, "valid": 1}
    assert set(cache.writes) == {"chunk_002", "chunk_003"}
    assert set(cache.stored) == {"chunk_002", "chunk_003"}
    assert progress == [(1, 3), (2, 3)]


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            _normalized_payload(source_file="chunk_001.md", response={}),
            r"payload\['response'\] must be a list; got dict",
        ),
        (
            _normalized_payload(source_file="chunk_001.md", response=["bad"]),
            r"response\[0\] must be an object; got str",
        ),
        (
            _normalized_payload(
                source_file="chunk_001.md",
                response=[{"type": "Theorem", "statement": "Missing fields."}],
            ),
            r"violates normalized extraction contract.*Statement 0 keys mismatch",
        ),
    ],
)
def test_malformed_fixture_payload_fails_in_test_stage_result_builder(
    payload,
    message: str,
) -> None:
    with pytest.raises(ExtractionPartPayloadError, match=message):
        build_test_extraction_stage_result(
            "Statement text.",
            [payload],
        )


async def test_llm_extraction_resume_calls_provider_only_for_missing_parts(
    monkeypatch,
) -> None:
    stored: dict[str, dict] = {}
    provider_calls: list[str] = []
    second_chunk_attempts = 0

    class _FakeCache:
        async def load_parts(self, *, run_key, chunks):
            return dict(stored)

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            stored[chunk.chunk_id] = payload

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        nonlocal second_chunk_attempts
        provider_calls.append(content)
        if "Second" in content:
            second_chunk_attempts += 1
        if second_chunk_attempts == 1 and "Second" in content:
            raise RuntimeError("provider failed")
        return _provider_completion(
            [_statement_payload(statement=content)],
        )

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.get_client",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )
    chunks = [
        MarkdownChunk("chunk_001", "First chunk.", 0, 12, {}),
        MarkdownChunk("chunk_002", "Second chunk.", 13, 26, {}),
    ]

    try:
        cache = _FakeCache()
        await _run_llm_extraction(
            chunks,
            ExtractionConfig(
                api_key="key",
                base_url="https://example.test",
                concurrency=1,
                delay_seconds=0,
                delay_after_request=0,
            ),
            system_prompt="Extract statements.",
            cached_payloads=await cache.load_parts(
                run_key="test-run-key", chunks=chunks
            ),
            cache_context=ExtractionCacheContext(cache=cache, run_key="test-run-key"),
        )
    except RuntimeError as exc:
        assert str(exc) == "provider failed"
    else:
        raise AssertionError("Expected provider failure to be re-raised.")

    assert list(stored) == ["chunk_001"]
    assert stored["chunk_001"]["source_file"] == "chunk_001.md"

    cache = _FakeCache()
    cached_payloads = await cache.load_parts(run_key="test-run-key", chunks=chunks)
    parts = await _run_llm_extraction(
        chunks,
        ExtractionConfig(
            api_key="key",
            base_url="https://example.test",
            concurrency=1,
            delay_seconds=0,
            delay_after_request=0,
        ),
        system_prompt="Extract statements.",
        cached_payloads=cached_payloads,
        cache_context=ExtractionCacheContext(cache=cache, run_key="test-run-key"),
    )

    assert provider_calls == ["First chunk.", "Second chunk.", "Second chunk."]
    assert [part.source_chunk_id for part in parts] == ["chunk_001", "chunk_002"]
    assert list(stored) == ["chunk_001", "chunk_002"]


async def test_llm_extraction_skips_cached_parts(monkeypatch) -> None:
    calls: list[str] = []

    class _FakeCache:
        async def load_parts(self, *, run_key, chunks):
            return {
                "chunk_001": _normalized_payload(
                    source_file="chunk_001.md",
                    response=[_statement_payload(statement="cached")],
                )
            }

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            return None

    class _FakeClient:
        async def close(self) -> None:
            return None

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        calls.append(content)
        return _provider_completion(
            [_statement_payload(statement=content)],
        )

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.get_client",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )
    chunks = [
        MarkdownChunk("chunk_001", "First chunk.", 0, 12, {}),
        MarkdownChunk("chunk_002", "Second chunk.", 13, 26, {}),
    ]

    cache = _FakeCache()
    cached_payloads = await cache.load_parts(run_key="test-run-key", chunks=chunks)
    parts = await _run_llm_extraction(
        chunks,
        ExtractionConfig(
            api_key="key",
            base_url="https://example.test",
            concurrency=1,
            delay_seconds=0,
            delay_after_request=0,
        ),
        system_prompt="Extract statements.",
        cached_payloads=cached_payloads,
        cache_context=ExtractionCacheContext(cache=cache, run_key="test-run-key"),
    )

    assert calls == ["Second chunk."]
    assert [part.payload["response"][0]["statement"] for part in parts] == [
        "cached",
        "Second chunk.",
    ]


async def test_llm_extraction_full_cache_hit_never_constructs_provider(
    monkeypatch,
) -> None:
    payload = _normalized_payload(
        source_file="chunk_001.md",
        response=[_statement_payload(statement="cached")],
    )

    class _FullCache:
        async def load_parts(self, *, run_key, chunks):
            return {"chunk_001": payload}

    def fail_provider_construction(**_kwargs):
        raise AssertionError("a complete cache replay must not construct a provider")

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.get_client",
        fail_provider_construction,
    )
    result = await run_live_extraction_async(
        [MarkdownChunk("chunk_001", "Cached chunk.", 0, 13, {})],
        ExtractionConfig(),
        markdown_text="Cached chunk.",
        chunk_limit=30_000,
        extraction_cache=_FullCache(),
    )

    [part] = result.parts
    assert part.payload == payload


async def test_changed_matcher_policy_reuses_llm_cache_and_reruns_enrichment(
    monkeypatch,
) -> None:
    markdown = "A cached theorem is reconciled under each matcher policy."
    cache_run_keys: list[object] = []
    enrichment_recovery_settings: list[bool] = []
    enrichment_diagnostics_settings: list[bool] = []

    class _FakeCache:
        async def load_parts(self, *, run_key, chunks):
            cache_run_keys.append(run_key)
            return {
                chunks[0].chunk_id: _normalized_payload(
                    source_file=f"{chunks[0].chunk_id}.md",
                    response=[_statement_payload(statement=markdown)],
                )
            }

        async def clear_parts(self, *, run_key, chunks):
            raise AssertionError("cache must not be cleared")

        async def store_part(self, *, run_key, chunk, payload):
            raise AssertionError("cache hit must not be rewritten")

    def fake_structural_reconciliation(extraction, **kwargs):
        assert isinstance(extraction, ExtractionStageResult)
        policy = kwargs["reconciliation_policy"]
        enrichment_recovery_settings.append(policy.automatic_recovery_enabled)
        enrichment_diagnostics_settings.append(kwargs["collect_matcher_diagnostics"])
        return SimpleNamespace(
            statements=(),
            automatic_recovery_enabled=policy.automatic_recovery_enabled,
        )

    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline."
        "run_structural_reconciliation_stage",
        fake_structural_reconciliation,
    )
    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline.run_geometry_enrichment_stage",
        lambda structural, **kwargs: SimpleNamespace(
            statements=(),
            structural=structural,
        ),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline.run_base_reference_graph_stage",
        lambda *args, **kwargs: SimpleNamespace(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline."
        "run_tex_reference_projection_stage",
        lambda *args, **kwargs: SimpleNamespace(outcome="no_tex"),
    )

    def fake_publication(projection, **kwargs):
        del projection, kwargs
        return SimpleNamespace(
            resolved_statements={"statements": [], "summary": {}},
            enrichment={"automatic_recovery_enabled": enrichment_recovery_settings[-1]},
            reconciliation_summary=_empty_reconciliation_summary(),
        )

    monkeypatch.setattr(
        "doc_processing.extraction.statement_pipeline.run_statement_publication_stage",
        fake_publication,
    )
    layout = _pdf_backed_layout_context(
        document_id="doc",
        markdown_text=markdown,
        ocr_blocks=[[_ocr_block(1, markdown)]],
    )
    for recovery_enabled in (False, True):
        await run_statement_pipeline_async(
            document_id="doc",
            markdown_text=markdown,
            layout_context=layout,
            config=StatementPipelineConfig(
                extraction=ExtractionConfig(api_key="test-api-key")
            ),
            extraction_cache=_FakeCache(),
            reconciliation_policy=ReconciliationPolicy(
                automatic_recovery_enabled=recovery_enabled
            ),
            collect_matcher_diagnostics=recovery_enabled,
        )

    assert len(cache_run_keys) == 2
    assert cache_run_keys[0] == cache_run_keys[1]
    assert enrichment_recovery_settings == [False, True]
    assert enrichment_diagnostics_settings == [False, True]


def test_extraction_run_key_changes_when_cache_inputs_change() -> None:
    base_config = ExtractionConfig(
        provider="llm",
        custom_llm_provider="openrouter",
        model="model-a",
        base_url="https://provider.test/v1",
        reasoning_effort="low",
    )
    base_key = build_extraction_run_key(
        markdown_text="OCR text",
        chunk_limit=30_000,
        system_prompt="prompt",
        config=base_config,
    )

    variants = [
        {"markdown_text": "OCR text changed"},
        {"chunk_limit": 20_000},
        {"system_prompt": "prompt changed"},
        {"config": replace(base_config, model="model-b")},
        {"config": replace(base_config, custom_llm_provider="openai")},
        {"config": replace(base_config, base_url="https://other.test/v1")},
        {"config": replace(base_config, reasoning_effort="high")},
    ]

    for variant in variants:
        assert (
            build_extraction_run_key(
                markdown_text=variant.get("markdown_text", "OCR text"),
                chunk_limit=variant.get("chunk_limit", 30_000),
                system_prompt=variant.get("system_prompt", "prompt"),
                config=variant.get("config", base_config),
            )
            != base_key
        )


def test_extraction_run_key_changes_when_cache_schema_version_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ExtractionConfig()
    inputs = {
        "markdown_text": "OCR text",
        "chunk_limit": 30_000,
        "system_prompt": "prompt",
        "config": config,
    }
    monkeypatch.setattr(extraction_runner_module, "EXTRACTION_CACHE_SCHEMA_VERSION", 1)
    version_one_key = build_extraction_run_key(**inputs)
    monkeypatch.setattr(extraction_runner_module, "EXTRACTION_CACHE_SCHEMA_VERSION", 3)
    current_key = build_extraction_run_key(**inputs)

    assert extraction_runner_module.EXTRACTION_CACHE_SCHEMA_VERSION == 3
    assert current_key != version_one_key
