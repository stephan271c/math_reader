from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from dataclasses import replace

import pytest

import doc_processing.extraction.extraction_runner as extraction_runner_module
import doc_processing.extraction.region_enrichment as region_enrichment_module
import doc_processing.extraction.statement_location as statement_location_module
from doc_processing.extraction.chunks import MarkdownChunk
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    ExtractionStageResult,
    StatementPipelineConfig,
)
from doc_processing.extraction.extraction_runner import (
    ExtractionCheckpointContext,
    _run_llm_extraction,
    build_extraction_run_key,
    run_live_extraction_async,
)
from doc_processing.extraction.normalization import (
    ExtractionOutputContractError,
    ExtractionOutputFailureReason,
)
from doc_processing.extraction.parts import (
    ExtractionPartPayloadError,
    FlattenedStatement,
)
from doc_processing.extraction.prepared_statement_search import (
    extraction_part_source_scope,
)
from doc_processing.extraction.region_enrichment import (
    _pre_reconciliation_locations,
    _selected_reconciliation_location,
    run_base_reference_graph_stage,
    run_geometry_enrichment_stage,
    run_statement_publication_stage,
    run_structural_reconciliation_stage,
    run_tex_reference_projection_stage,
)
from doc_processing.extraction.statement_pipeline import (
    StatementPipelineResult,
    run_post_extraction_pipeline_async,
)
from doc_processing.extraction.statement_location import MissingExtractionScopeError
from doc_processing.extraction.statement_spans import (
    SpanLocationEvidence,
    build_next_statement_boundary_index,
)
from doc_processing.reconciliation.contracts import RECONCILIATION_POLICY_VERSION
from doc_processing.reconciliation.observability import (
    ReconciliationObservabilitySummary,
)
from doc_processing.references.tex_overlay import TexReferenceProjectionTotals
from doc_processing.llm_io.text_generation import (
    TextGenerationResponseError,
    TextGenerationResult,
)
from doc_processing.llm_io.protocol_correction import (
    ProtocolMismatch,
    ProviderProtocolMismatchError,
)
from tests.doc_processing.extraction.statement_pipeline_scenarios import (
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


class _RecordingExtractionCheckpoint:
    def __init__(self) -> None:
        self.stored: dict[str, dict] = {}
        self.writes: list[str] = []

    async def load_parts(self, *, run_key, chunks):
        del run_key, chunks
        return dict(self.stored)

    async def store_raw_response(self, *, run_key, chunk, completion):
        return None

    async def store_part(self, *, run_key, chunk, payload):
        del run_key
        self.writes.append(chunk.chunk_id)
        self.stored[chunk.chunk_id] = payload


def test_pipeline_result_serializes_one_typed_reconciliation_authority() -> None:
    summary = ReconciliationObservabilitySummary(
        policy_version=RECONCILIATION_POLICY_VERSION,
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
    assert payload["enrichment"]["reconciliation_totals"] == {
        "render_admission": summary_payload["render_admission_counts"],
        "author_number": summary_payload["author_number_counts"],
        "statement_pairs": summary_payload["statement_pair_counts"],
        "statement_fragments": summary_payload["statement_fragment_counts"],
        "proof_admission": summary_payload["proof_admission_counts"],
        "canonical_proofs": summary_payload["canonical_proof_counts"],
        "search_bounds": summary_payload["search_bound_counts"],
        "residual_geometry_abstentions": summary_payload[
            "residual_geometry_abstention_count"
        ],
    }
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

    document_markdown = statement_text[:60]
    source_scope = extraction_part_source_scope(
        part_name="part.json",
        source_chunk_id="part",
        raw_text=document_markdown,
        document_start=0,
        document_end=len(document_markdown),
        document_markdown=document_markdown,
    )
    locations = _pre_reconciliation_locations(
        [statement],
        statement_source_scopes={0: source_scope},
        document_markdown=document_markdown,
    )

    result = locations[0]
    assert result.canonical_location is None
    assert result.location.document_span is not None
    assert result.abstention_reason == "noncanonical_location"
    selected = _selected_reconciliation_location(result)
    assert selected is not None
    assert selected.location_method == result.location.location_method
    assert selected.location_method in {"bounded_one_sided", "weak_interval"}


@pytest.mark.parametrize(
    (
        "document_markdown",
        "statement_text",
        "proof_text",
        "expected_method",
        "expected_carried_atom_count",
    ),
    [
        (
            "Source leading clause. Lemma alpha beta gamma trailing source clause."
            "\n\nProof.",
            "Lemma alpha beta gamma trailing source clause.",
            "Proof.",
            "bounded_one_sided",
            1,
        ),
        (
            " ".join(
                [
                    *(f"token{index}" for index in range(8)),
                    "noise0",
                    "noise1",
                    "noise2",
                    "noise3",
                    *(f"token{index}" for index in range(12, 20)),
                ]
            ),
            " ".join(f"token{index}" for index in range(20)),
            None,
            "weak_interval",
            2,
        ),
    ],
)
def test_standalone_best_effort_location_remains_honest_through_publication(
    document_markdown: str,
    statement_text: str,
    proof_text: str | None,
    expected_method: str,
    expected_carried_atom_count: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    extraction = build_test_extraction_stage_result(
        document_markdown,
        [
            _normalized_payload(
                source_file="chunk_001.md",
                response=[
                    _statement_payload(statement=statement_text, proof=proof_text)
                ],
            )
        ],
    )
    config = StatementPipelineConfig()
    layout_context = _pdf_backed_layout_context(
        document_id="doc",
        markdown_text=document_markdown,
        ocr_blocks=[[_ocr_block(0, document_markdown)]],
    )

    structural = run_structural_reconciliation_stage(
        extraction,
        markdown_text=document_markdown,
    )
    carried = structural.statement_location_results[0]
    selected = _selected_reconciliation_location(carried)
    reconciled_location = dict(structural.reconciliation.statement_locations)[0]

    assert selected is not None
    assert isinstance(reconciled_location, SpanLocationEvidence)
    assert reconciled_location == selected
    assert reconciled_location.location_method == expected_method
    assert len(carried.statement_atoms) == expected_carried_atom_count
    assert all(not atom.canonical for atom in carried.statement_atoms)

    statement_selections = []
    original_select = region_enrichment_module.select_primary_location_atom

    def record_final_atom_selection(
        atoms,
        *,
        source_kind,
        canonical_offsets,
    ):
        selected_atom = original_select(
            atoms,
            source_kind=source_kind,
            canonical_offsets=canonical_offsets,
        )
        if source_kind == "statement":
            statement_selections.append(
                (tuple(atoms), canonical_offsets, selected_atom)
            )
        return selected_atom

    monkeypatch.setattr(
        region_enrichment_module,
        "select_primary_location_atom",
        record_final_atom_selection,
    )
    geometry = run_geometry_enrichment_stage(
        structural,
        markdown_text=document_markdown,
        layout_context=layout_context,
        config=config.enrichment,
    )
    [(final_atoms, canonical_offsets, final_atom)] = statement_selections
    assert canonical_offsets is None
    assert final_atom is not None
    assert final_atom.canonical is False
    assert final_atom.method == reconciled_location.location_method
    assert final_atom.start_evidence == reconciled_location.start_evidence
    assert final_atom.end_evidence == reconciled_location.end_evidence
    assert final_atom.anomalies == reconciled_location.anomalies
    assert final_atom.tie_count == reconciled_location.tie_count
    assert final_atom.candidate_truncated == reconciled_location.candidate_truncated
    matching_final_atoms = [
        atom
        for atom in final_atoms
        if (atom.span.start, atom.span.end) == reconciled_location.document_span
    ]
    assert matching_final_atoms == [final_atom]

    base = run_base_reference_graph_stage(
        geometry,
        layout_context=layout_context,
        config=config.enrichment,
        tex_result=None,
    )
    projection = run_tex_reference_projection_stage(base, tex_result=None)
    publication = run_statement_publication_stage(projection, document_id="doc")

    [published] = publication.resolved_statements["statements"]
    published_locations = published["statement_location"]["text_locations"]
    assert all(location["role"] == "best_effort" for location in published_locations)
    assert [location["span"] for location in published_locations] == [
        {"start_offset": atom.span.start, "end_offset": atom.span.end}
        for atom in carried.statement_atoms
    ]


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

    source_scope = extraction_part_source_scope(
        part_name="part.json",
        source_chunk_id="part",
        raw_text=document_markdown,
        document_start=0,
        document_end=len(document_markdown),
        document_markdown=document_markdown,
    )
    locations = _pre_reconciliation_locations(
        [statement],
        statement_source_scopes={0: source_scope},
        document_markdown=document_markdown,
    )

    result = locations[0]
    assert result.location.document_span is None
    assert result.canonical_location is None
    assert result.location.tie_count == 2
    assert len(result.location.alternatives) == 2


def test_pre_reconciliation_requires_originating_chunk_scope() -> None:
    statement_text = "Lemma. Every compact metric space is complete."
    statement = FlattenedStatement.from_payload(
        {
            **_statement_payload(statement=statement_text),
            "index": 7,
            "part_file": "part.json",
            "part_statement_index": 0,
        }
    )

    with pytest.raises(
        MissingExtractionScopeError,
        match=r"missing their originating chunk scope: statement_indices=\[7\]",
    ):
        _pre_reconciliation_locations(
            [statement],
            statement_source_scopes={},
            document_markdown=statement_text,
        )


def test_indexed_next_statement_boundary_skips_unlocated_later_statement() -> None:
    statements: list[Mapping[str, object]] = [
        {"statement": "First statement"},
        {"statement": "Later statement"},
    ]
    spans = [
        SpanLocationEvidence(
            source_span=None,
            document_span=(0, 15),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
        SpanLocationEvidence(source_span=None, document_span=None),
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
        SpanLocationEvidence(
            source_span=None,
            document_span=(0, 10),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
        SpanLocationEvidence(
            source_span=None,
            document_span=(0, 10),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
        SpanLocationEvidence(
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
        SpanLocationEvidence(
            source_span=None,
            document_span=(0, 20),
            location_method="exact_raw",
            start_evidence="raw_exact",
            end_evidence="raw_exact",
        ),
        SpanLocationEvidence(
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

    assert calls >= 1
    assert result.to_payload()["extraction"] == extraction.summary


async def test_post_extraction_orders_mixed_actual_protocols() -> None:
    first = "Theorem 1. Every compact metric space is complete."
    second = "Theorem 2. Every finite metric space is compact."
    markdown = f"{first}\n\n{second}"
    extraction = build_test_extraction_stage_result(
        markdown,
        [
            {
                **_normalized_payload(
                    source_file="chunk_001.md",
                    response=[_statement_payload(statement=first)],
                ),
                "api_protocol": "responses",
            },
            {
                **_normalized_payload(
                    source_file="chunk_002.md",
                    response=[_statement_payload(statement=second)],
                ),
                "api_protocol": "chat_completions",
            },
        ],
        chunk_limit=50,
    )

    result = await run_post_extraction_pipeline_async(
        document_id="doc",
        markdown_text=markdown,
        layout_context=_pdf_backed_layout_context(
            document_id="doc",
            markdown_text=markdown,
            ocr_blocks=[[_ocr_block(0, markdown)]],
        ),
        config=StatementPipelineConfig(extraction_chunk_limit=50),
        extraction=extraction,
    )

    assert result.actual_protocols == ("chat_completions", "responses")


async def test_extraction_reuses_corrected_protocol_for_later_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request_legs: list[str] = []

    async def reject_chat(*_args, **_kwargs):  # type: ignore[no-untyped-def]
        request_legs.append("chat_completions")
        raise ProviderProtocolMismatchError(
            ProtocolMismatch("chat_completions", "responses"),
            provider_error=RuntimeError("wrong endpoint"),
        )

    async def accept_responses(
        _client,
        content,
        *_args,
        **_kwargs,  # type: ignore[no-untyped-def]
    ) -> TextGenerationResult:
        request_legs.append("responses")
        return TextGenerationResult(
            text=json.dumps([_statement_payload(statement=content)]),
            model="provider-model",
            usage={},
            finish_reason="completed",
            reasoning=[],
            api_protocol="responses",
        )

    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation.send_llm_request",
        reject_chat,
    )
    monkeypatch.setattr(
        "doc_processing.llm_io.text_generation._send_responses_request",
        accept_responses,
    )

    parts = await _run_llm_extraction(
        [
            MarkdownChunk("chunk_001", "First statement.", 0, 16, {}),
            MarkdownChunk("chunk_002", "Second statement.", 17, 34, {}),
        ],
        ExtractionConfig(
            api_key="key",
            api_protocol="chat_completions",
            concurrency=1,
            delay_seconds=0,
            success_cooldown_seconds=0,
        ),
        system_prompt="Extract statements.",
        checkpointed_payloads={},
    )

    assert request_legs == ["chat_completions", "responses", "responses"]
    assert [part.payload["api_protocol"] for part in parts] == [
        "responses",
        "responses",
    ]


def test_extraction_checkpoint_context_requires_complete_checkpoint_pair() -> None:
    class _Checkpoint:
        async def load_parts(self, *, run_key, chunks):
            return {}

        async def store_raw_response(self, *, run_key, chunk, completion):
            return None

        async def store_part(self, *, run_key, chunk, payload):
            return None

    with pytest.raises(TypeError):
        ExtractionCheckpointContext(checkpoint=_Checkpoint())  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ExtractionCheckpointContext(run_key="test-run-key")  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="requires a checkpoint"):
        ExtractionCheckpointContext(checkpoint=None, run_key="test-run-key")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires a run key"):
        ExtractionCheckpointContext(checkpoint=_Checkpoint(), run_key="")


async def test_live_extraction_without_cache_does_not_build_run_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_llm_extraction(*args, **kwargs):  # type: ignore[no-untyped-def]
        del args
        assert kwargs["checkpointed_payloads"] == {}
        assert kwargs["checkpoint_context"] is None
        return []

    monkeypatch.setattr(
        extraction_runner_module,
        "build_extraction_run_key",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("run keys are checkpoint-only values")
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

    def fake_build_client_config(**kwargs):
        captured["client_kwargs"] = kwargs
        return _FakeClient()

    async def fake_send_llm_request(client, content, system_prompt, model, **kwargs):
        captured["request_model"] = model
        return _provider_completion([])

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        fake_build_client_config,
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
            retries_after_initial=7,
            reasoning_effort="none",
            concurrency=1,
            delay_seconds=0,
            success_cooldown_seconds=0,
        ),
        markdown_text="Theorem 1. Test.",
        chunk_limit=30_000,
    )

    assert captured["client_kwargs"] == {
        "api_key": "frontend-key",
        "base_url": "https://api.z.ai/api/paas/v4/",
        "custom_llm_provider": "zai",
        "api_protocol": "chat_completions",
        "adapter_family": None,
        "timeout": 1200.0,
        "retries_after_initial": 7,
        "request_scheduler": None,
        "reasoning_effort": "none",
        "reasoning_control_kind": None,
        "thinking_enabled": False,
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
async def test_invalid_provider_candidates_fail_without_retry_or_caching(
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

    class _FakeCheckpoint:
        async def load_parts(self, *, run_key, chunks):
            return {}

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_raw_response(self, *, run_key, chunk, completion):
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
        return _provider_completion(first_response)

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        lambda **kwargs: _FakeClient(),
    )
    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.send_llm_request",
        fake_send_llm_request,
    )

    checkpoint = _FakeCheckpoint()
    with pytest.raises(ExtractionOutputContractError):
        await _run_llm_extraction(
            [MarkdownChunk("chunk_001", "Theorem 1. Invalid.", 0, 19, {})],
            ExtractionConfig(
                api_key="key",
                base_url="https://example.test",
                concurrency=1,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Extract statements.",
            checkpointed_payloads={},
            checkpoint_context=ExtractionCheckpointContext(
                checkpoint=checkpoint, run_key="test-run-key"
            ),
        )

    assert len(provider_calls) == 1
    assert "Output correction:" not in provider_calls[0]["system_prompt"]
    assert cache_writes == []


async def test_adapter_output_failure_is_not_retried_by_extraction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_prompts: list[str] = []

    async def fake_send(_client, _content, system_prompt, _model, **_kwargs):
        provider_prompts.append(system_prompt)
        raise TextGenerationResponseError("adapter output failed")

    monkeypatch.setattr(
        extraction_runner_module,
        "build_client_config",
        lambda **_: _NoopExtractionClient(),
    )
    monkeypatch.setattr(extraction_runner_module, "send_llm_request", fake_send)

    with pytest.raises(TextGenerationResponseError):
        await _run_llm_extraction(
            [MarkdownChunk("chunk_001", "Source chunk.", 0, 13, {})],
            ExtractionConfig(
                api_key="key",
                concurrency=1,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Extract statements.",
            checkpointed_payloads={},
        )

    assert provider_prompts == ["Extract statements."]


@pytest.mark.parametrize(
    ("response", "expected_response"),
    [
        pytest.param([], [], id="bare-empty-array"),
        pytest.param(
            _statement_payload(statement="Complete singleton statement."),
            [_statement_payload(statement="Complete singleton statement.")],
            id="singleton",
        ),
        pytest.param(
            {"response": [_statement_payload(statement="Wrapped statement.")]},
            [_statement_payload(statement="Wrapped statement.")],
            id="response-envelope",
        ),
        pytest.param(
            [_statement_payload(statement="Valid first-attempt statement.")],
            [_statement_payload(statement="Valid first-attempt statement.")],
            id="one-element-array",
        ),
        pytest.param(
            [
                _statement_payload(statement="First statement."),
                _statement_payload(statement="Second statement."),
            ],
            [
                _statement_payload(statement="First statement."),
                _statement_payload(statement="Second statement."),
            ],
            id="multiple-element-array",
        ),
    ],
)
async def test_valid_output_caches_without_retry(
    monkeypatch: pytest.MonkeyPatch,
    response: object,
    expected_response: list[object],
) -> None:
    calls = 0
    checkpoint = _RecordingExtractionCheckpoint()
    progress: list[tuple[int, int]] = []

    async def fake_send(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        del args, kwargs
        calls += 1
        return _provider_completion(response)

    monkeypatch.setattr(
        extraction_runner_module,
        "build_client_config",
        lambda **_: _NoopExtractionClient(),
    )
    monkeypatch.setattr(extraction_runner_module, "send_llm_request", fake_send)

    parts = await _run_llm_extraction(
        [MarkdownChunk("chunk_001", "No formal statement here.", 0, 25, {})],
        ExtractionConfig(
            api_key="key", concurrency=1, delay_seconds=0, success_cooldown_seconds=0
        ),
        system_prompt="Extract statements.",
        checkpointed_payloads={},
        checkpoint_context=ExtractionCheckpointContext(
            checkpoint=checkpoint, run_key="run-key"
        ),
        progress_callback=lambda completed, total: progress.append((completed, total)),
    )

    assert calls == 1
    assert checkpoint.writes == ["chunk_001"]
    assert progress == [(1, 1)]
    assert parts[0].payload["response"] == expected_response


@pytest.mark.parametrize(
    ("provider_output", "expected_reason"),
    [
        pytest.param(
            "A string instead of statements.",
            ExtractionOutputFailureReason.UNSUPPORTED_TOP_LEVEL,
            id="string",
        ),
        pytest.param(
            {"response": "A string instead of statements."},
            ExtractionOutputFailureReason.UNSUPPORTED_RESPONSE_ENVELOPE,
            id="response-envelope",
        ),
    ],
)
async def test_unsupported_output_fails_without_retry_cache_or_progress(
    monkeypatch: pytest.MonkeyPatch,
    provider_output: object,
    expected_reason: ExtractionOutputFailureReason,
) -> None:
    call_ids: list[str] = []
    checkpoint = _RecordingExtractionCheckpoint()
    progress: list[tuple[int, int]] = []

    async def fake_send(*args, **kwargs):  # type: ignore[no-untyped-def]
        del args
        call_ids.append(kwargs["llm_call_id"])
        return _provider_completion(provider_output)

    monkeypatch.setattr(
        extraction_runner_module,
        "build_client_config",
        lambda **_: _NoopExtractionClient(),
    )
    monkeypatch.setattr(extraction_runner_module, "send_llm_request", fake_send)

    with pytest.raises(ExtractionOutputContractError) as exc_info:
        await _run_llm_extraction(
            [MarkdownChunk("chunk_001", "Source chunk.", 0, 13, {})],
            ExtractionConfig(
                api_key="key",
                concurrency=1,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Extract statements.",
            checkpointed_payloads={},
            checkpoint_context=ExtractionCheckpointContext(
                checkpoint=checkpoint, run_key="run-key"
            ),
            progress_callback=lambda completed, total: progress.append(
                (completed, total)
            ),
        )

    assert len(call_ids) == 1
    assert exc_info.value.reason is expected_reason
    assert checkpoint.writes == []
    assert progress == []


async def test_truncated_array_fails_without_retry_or_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    singleton = _statement_payload(statement="Balanced inner statement.")
    truncated = f'[{json.dumps(singleton)}, {{"type":'
    checkpoint = _RecordingExtractionCheckpoint()
    calls = 0

    async def fake_send(*args, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal calls
        del args, kwargs
        calls += 1
        return {
            "model": "provider-model",
            "choices": [{"finish_reason": "stop", "message": {"content": truncated}}],
        }

    monkeypatch.setattr(
        extraction_runner_module,
        "build_client_config",
        lambda **_: _NoopExtractionClient(),
    )
    monkeypatch.setattr(extraction_runner_module, "send_llm_request", fake_send)

    with pytest.raises(ExtractionOutputContractError):
        await _run_llm_extraction(
            [MarkdownChunk("chunk_001", "Source chunk.", 0, 13, {})],
            ExtractionConfig(
                api_key="key",
                concurrency=1,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Extract statements.",
            checkpointed_payloads={},
            checkpoint_context=ExtractionCheckpointContext(
                checkpoint=checkpoint, run_key="run-key"
            ),
        )

    assert calls == 1
    assert checkpoint.writes == []


async def test_invalid_output_leaves_chunk_uncached_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _RecordingExtractionCheckpoint()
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
        extraction_runner_module,
        "build_client_config",
        lambda **_: _NoopExtractionClient(),
    )
    monkeypatch.setattr(extraction_runner_module, "send_llm_request", fake_send)

    with pytest.raises(ExtractionOutputContractError):
        await _run_llm_extraction(
            [MarkdownChunk("chunk_001", "Source chunk.", 0, 13, {})],
            ExtractionConfig(
                api_key="key",
                concurrency=1,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Extract statements.",
            checkpointed_payloads={},
            checkpoint_context=ExtractionCheckpointContext(
                checkpoint=checkpoint, run_key="run-key"
            ),
        )

    assert calls == 1
    assert checkpoint.writes == []


async def test_each_chunk_makes_one_call_and_valid_chunks_still_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint = _RecordingExtractionCheckpoint()
    calls = {"bad": 0, "retry-success": 0, "valid": 0}
    progress: list[tuple[int, int]] = []

    async def fake_send(client, content, system_prompt, model, **kwargs):
        del client, system_prompt, model, kwargs
        calls[content] += 1
        await asyncio.sleep(0)
        if content == "bad":
            return {"choices": [{"message": {"content": "truncated ["}}]}
        if content == "retry-success":
            return {"choices": [{"message": {"content": ""}}]}
        return _provider_completion(
            [_statement_payload(statement=f"Statement from {content}.")]
        )

    monkeypatch.setattr(
        extraction_runner_module,
        "build_client_config",
        lambda **_: _NoopExtractionClient(),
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
                api_key="key",
                concurrency=3,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Extract statements.",
            checkpointed_payloads={},
            checkpoint_context=ExtractionCheckpointContext(
                checkpoint=checkpoint, run_key="run-key"
            ),
            progress_callback=lambda completed, total: progress.append(
                (completed, total)
            ),
        )

    assert calls == {"bad": 1, "retry-success": 1, "valid": 1}
    assert checkpoint.writes == ["chunk_003"]
    assert set(checkpoint.stored) == {"chunk_003"}
    assert progress == [(1, 3)]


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

    class _FakeCheckpoint:
        async def load_parts(self, *, run_key, chunks):
            return dict(stored)

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_raw_response(self, *, run_key, chunk, completion):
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
        "doc_processing.extraction.extraction_runner.build_client_config",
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
        checkpoint = _FakeCheckpoint()
        await _run_llm_extraction(
            chunks,
            ExtractionConfig(
                api_key="key",
                base_url="https://example.test",
                concurrency=1,
                delay_seconds=0,
                success_cooldown_seconds=0,
            ),
            system_prompt="Extract statements.",
            checkpointed_payloads=await checkpoint.load_parts(
                run_key="test-run-key", chunks=chunks
            ),
            checkpoint_context=ExtractionCheckpointContext(
                checkpoint=checkpoint, run_key="test-run-key"
            ),
        )
    except RuntimeError as exc:
        assert str(exc) == "provider failed"
    else:
        raise AssertionError("Expected provider failure to be re-raised.")

    assert list(stored) == ["chunk_001"]
    assert stored["chunk_001"]["source_file"] == "chunk_001.md"

    checkpoint = _FakeCheckpoint()
    checkpointed_payloads = await checkpoint.load_parts(
        run_key="test-run-key", chunks=chunks
    )
    parts = await _run_llm_extraction(
        chunks,
        ExtractionConfig(
            api_key="key",
            base_url="https://example.test",
            concurrency=1,
            delay_seconds=0,
            success_cooldown_seconds=0,
        ),
        system_prompt="Extract statements.",
        checkpointed_payloads=checkpointed_payloads,
        checkpoint_context=ExtractionCheckpointContext(
            checkpoint=checkpoint, run_key="test-run-key"
        ),
    )

    assert provider_calls == ["First chunk.", "Second chunk.", "Second chunk."]
    assert [part.source_chunk_id for part in parts] == ["chunk_001", "chunk_002"]
    assert list(stored) == ["chunk_001", "chunk_002"]


async def test_llm_extraction_skips_cached_parts(monkeypatch) -> None:
    calls: list[str] = []

    class _FakeCheckpoint:
        async def load_parts(self, *, run_key, chunks):
            return {
                "chunk_001": _normalized_payload(
                    source_file="chunk_001.md",
                    response=[_statement_payload(statement="cached")],
                )
            }

        async def clear_parts(self, *, run_key, chunks):
            return None

        async def store_raw_response(self, *, run_key, chunk, completion):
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
        "doc_processing.extraction.extraction_runner.build_client_config",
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

    checkpoint = _FakeCheckpoint()
    checkpointed_payloads = await checkpoint.load_parts(
        run_key="test-run-key", chunks=chunks
    )
    parts = await _run_llm_extraction(
        chunks,
        ExtractionConfig(
            api_key="key",
            base_url="https://example.test",
            concurrency=1,
            delay_seconds=0,
            success_cooldown_seconds=0,
        ),
        system_prompt="Extract statements.",
        checkpointed_payloads=checkpointed_payloads,
        checkpoint_context=ExtractionCheckpointContext(
            checkpoint=checkpoint, run_key="test-run-key"
        ),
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

    class _FullCheckpoint:
        async def load_parts(self, *, run_key, chunks):
            return {"chunk_001": payload}

    def fail_provider_construction(**_kwargs):
        raise AssertionError(
            "a complete checkpoint replay must not construct a provider"
        )

    monkeypatch.setattr(
        "doc_processing.extraction.extraction_runner.build_client_config",
        fail_provider_construction,
    )
    result = await run_live_extraction_async(
        [MarkdownChunk("chunk_001", "Cached chunk.", 0, 13, {})],
        ExtractionConfig(),
        markdown_text="Cached chunk.",
        chunk_limit=30_000,
        extraction_checkpoint=_FullCheckpoint(),
    )

    [part] = result.parts
    assert part.payload == payload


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
    monkeypatch.setattr(
        extraction_runner_module, "EXTRACTION_CHECKPOINT_SCHEMA_VERSION", 1
    )
    current_key = build_extraction_run_key(**inputs)
    monkeypatch.setattr(
        extraction_runner_module, "EXTRACTION_CHECKPOINT_SCHEMA_VERSION", 2
    )
    future_key = build_extraction_run_key(**inputs)

    assert extraction_runner_module.EXTRACTION_CHECKPOINT_SCHEMA_VERSION == 2
    assert future_key != current_key
