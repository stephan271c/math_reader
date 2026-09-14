from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from dataclasses import replace
from typing import Any

import pytest

import scripts.external_sources.sync_external_source_corpora as sync_command_module
from app.core.config import Settings
from scripts.external_sources.evaluate_external_source_search import (
    QueryObservation,
    calculate_source_metrics,
    load_judgments,
    observe_passage,
)
from app.external_sources.retrieval import (
    ExternalSourceMatchKind,
    ExternalSourceSearchResult,
)
from app.external_sources.models import ExternalSource
from app.external_sources.sync import (
    ExternalSourceSyncProgress,
    ExternalSourceSyncResult,
)
from app.settings.application_preferences import (
    ApplicationPreferencesRepository,
    VectorEmbeddingPreference,
)
from scripts.external_sources.sync_external_source_corpora import (
    _format_progress,
    _result_state,
    build_parser as build_sync_parser,
)


def test_sync_command_accepts_omitted_sources_for_both_corpora_default() -> None:
    arguments = build_sync_parser().parse_args([])
    assert arguments.sources == []
    assert arguments.rebuild is False


def test_sync_command_accepts_explicit_rebuild() -> None:
    arguments = build_sync_parser().parse_args(["--rebuild", "stacks"])

    assert arguments.sources == ["stacks"]
    assert arguments.rebuild is True


def test_sync_command_rejects_wikipedia_from_git_only_manual_sync() -> None:
    with pytest.raises(SystemExit):
        build_sync_parser().parse_args(["wikipedia"])


def test_sync_command_distinguishes_current_and_forced_rebuild_progress() -> None:
    assert (
        _format_progress(ExternalSourceSyncProgress(ExternalSource.NLAB, "current"))
        is None
    )
    assert (
        _format_progress(
            ExternalSourceSyncProgress(ExternalSource.NLAB, "rebuilding", 2, 5)
        )
        == "nlab: rebuilding documents 2/5; parsed=0, chunks=0, "
        "vectors(reused=0, computed=0); "
        "inference(calls=0, requested=0, batches=(), oversized=0, isolated-over-target=0)"
    )
    assert (
        _result_state(
            ExternalSourceSyncResult(ExternalSource.NLAB, "a" * 40, "a" * 40, 0, 0)
        )
        == "current"
    )
    assert (
        _result_state(
            ExternalSourceSyncResult(ExternalSource.NLAB, "a" * 40, "a" * 40, 1, 0)
        )
        == "updated"
    )
    assert (
        _result_state(
            ExternalSourceSyncResult(
                ExternalSource.NLAB,
                "a" * 40,
                "a" * 40,
                5,
                0,
                rebuilt=True,
            )
        )
        == "rebuilt"
    )


def test_sync_command_resolves_saved_gpu_mode_over_raw_cpu_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.json"
    ApplicationPreferencesRepository(path).write_vector_embeddings(
        VectorEmbeddingPreference(device="gpu")
    )
    monkeypatch.setattr(
        sync_command_module,
        "resolve_process_application_preferences_path",
        lambda: path,
    )
    monkeypatch.setattr(
        sync_command_module,
        "resolve_vector_embedding_device",
        lambda _preference: "cuda",
    )
    raw_settings = Settings(embedding_device="cpu")

    preference, resolved_settings = sync_command_module._resolve_embedding_settings(
        raw_settings
    )

    assert preference.device == "gpu"
    assert raw_settings.embedding_device == "cpu"
    assert resolved_settings.embedding_device == "cuda"


def test_sync_command_saved_cpu_mode_disables_available_gpu(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.json"
    ApplicationPreferencesRepository(path).write_vector_embeddings(
        VectorEmbeddingPreference(device="cpu")
    )
    monkeypatch.setattr(
        sync_command_module,
        "resolve_process_application_preferences_path",
        lambda: path,
    )
    raw_settings = Settings(embedding_device="cuda")

    preference, resolved_settings = sync_command_module._resolve_embedding_settings(
        raw_settings
    )

    assert preference.device == "cpu"
    assert raw_settings.embedding_device == "cuda"
    assert resolved_settings.embedding_device == "cpu"


def test_sync_command_reports_gpu_fallback_and_device_before_corpus_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[Any, ...]] = []
    settings = Settings(embedding_device="cpu")
    preference = VectorEmbeddingPreference(device="gpu")

    monkeypatch.setattr(sync_command_module, "get_settings", lambda: settings)
    monkeypatch.setattr(
        sync_command_module,
        "_resolve_embedding_settings",
        lambda _settings: (preference, settings),
    )

    def record_print(*values: object, **kwargs: object) -> None:
        events.append(("print", " ".join(str(value) for value in values), kwargs))

    monkeypatch.setattr(sync_command_module, "print", record_print, raising=False)

    @asynccontextmanager
    async def session_context():
        events.append(("session",))
        yield object()

    monkeypatch.setattr(
        sync_command_module,
        "task_session_factory_context",
        session_context,
    )

    class Runtime:
        def __init__(self, runtime_settings: Settings) -> None:
            events.append(("runtime", runtime_settings.embedding_device))

    class Synchronizer:
        def __init__(self, _session_factory: object, **kwargs: object) -> None:
            configured = kwargs["settings"]
            assert isinstance(configured, Settings)
            events.append(("synchronizer", configured.embedding_device))

    monkeypatch.setattr(sync_command_module, "EmbeddingModelCache", Runtime)
    monkeypatch.setattr(sync_command_module, "ExternalSourceSynchronizer", Synchronizer)

    asyncio.run(sync_command_module._run([]))

    assert events[0][0:2] == (
        "print",
        "WARNING: GPU embeddings are configured, but this PyTorch runtime "
        "has no supported GPU; using CPU.",
    )
    assert events[0][2]["file"] is sync_command_module.sys.stderr
    assert events[1][0:2] == (
        "print",
        "Vector embedding device: cpu (saved mode: gpu).",
    )
    assert events[2:] == [
        ("session",),
        ("runtime", "cpu"),
        ("synchronizer", "cpu"),
    ]


def test_checked_in_external_source_judgments_define_a_supported_cutoff() -> None:
    fixture = (
        Path(__file__).resolve().parents[2]
        / "fixtures/external_source_search/synthetic_judged_queries.json"
    )

    cutoff, queries = load_judgments(fixture)

    assert cutoff == 5
    assert {query.case_id for query in queries} >= {
        "fixture-nlab-title",
        "fixture-stacks-tag",
        "fixture-wikipedia-title",
        "fixture-negative",
    }


def test_source_metrics_calculate_recall_mrr_negative_hits_and_latency() -> None:
    observations = (
        QueryObservation(
            case_id="hit-at-two",
            source="nlab",
            kind="definition",
            relevant=("nlab:target",),
            returned=("nlab:distractor", "nlab:target"),
            first_relevant_rank=2,
            elapsed_ms=1.0,
        ),
        QueryObservation(
            case_id="miss",
            source="nlab",
            kind="formula",
            relevant=("nlab:missing",),
            returned=("nlab:distractor",),
            first_relevant_rank=None,
            elapsed_ms=2.0,
        ),
        QueryObservation(
            case_id="negative",
            source="nlab",
            kind="negative",
            relevant=(),
            returned=("nlab:first", "nlab:second"),
            first_relevant_rank=None,
            elapsed_ms=4.0,
        ),
    )

    metrics = calculate_source_metrics(observations, cutoff=5)

    assert metrics["recall_at_5"] == 0.5
    assert metrics["mrr_positive"] == 0.25
    assert metrics["negative_query_hit_count"] == 2
    assert metrics["negative_query_hits"] == {"negative": 2}
    assert metrics["latency_ms"] == pytest.approx({"p50": 2.0, "p95": 3.8})


def test_evaluation_credits_combined_tags_at_passage_rank_and_checks_source_evidence() -> (
    None
):
    markdown = "Chapter\n\nDefinition. A flat module.\nProof. It is flat."
    result = ExternalSourceSearchResult(
        source=ExternalSource.STACKS,
        source_rank=1,
        match_kind=ExternalSourceMatchKind.EXACT_TAG,
        source_key="fixture-algebra.tex",
        section_tag="Z0HT",
        title="Algebra",
        canonical_url="https://stacks.math.columbia.edu/tag/Z0HT",
        chunk_key="passage:1",
        section_keys=("tag:Z0HS", "tag:Z0HT", "tag:Z0HT:proof"),
        kind="passage",
        heading_path=("Algebra",),
        start_line=34,
        canonical_text=markdown[9:],
        model_text=markdown[9:],
        display_markdown=markdown[9:],
        start_offset=9,
        end_offset=len(markdown),
        canonical_source_length=len(markdown),
    )
    passage = observe_passage(result, ("module", "proof"), markdown)
    assert set(passage.identities) == {"stacks:Z0HS", "stacks:Z0HT"}
    assert passage.start_line != passage.start_offset
    assert passage.evidence_matches_source
    observation = QueryObservation(
        case_id="combined",
        source="stacks",
        kind="tag",
        relevant=("stacks:Z0HS", "stacks:Z0HT"),
        returned=("stacks:Z0HT",),
        first_relevant_rank=1,
        elapsed_ms=1,
        passages=(passage,),
        passage_terms=("module", "proof"),
    )
    metrics = calculate_source_metrics((observation,), cutoff=1)
    assert metrics["recall_at_1"] == 1
    assert metrics["passage_context_hit_rate_at_1"] == 1
    assert metrics["passage_evidence_mismatch_count"] == 0

    broken = observe_passage(replace(result, start_offset=10), ("descent",), markdown)
    assert not broken.evidence_matches_source
    assert broken.missing_passage_terms == ("descent",)
    metrics = calculate_source_metrics(
        (replace(observation, passages=(broken,)),), cutoff=1
    )
    assert metrics["passage_context_hit_rate_at_1"] == 0
    assert metrics["passage_evidence_mismatch_count"] == 1


def test_evaluation_uses_wikipedia_identity_and_case_insensitive_context() -> None:
    result = ExternalSourceSearchResult(
        source=ExternalSource.WIKIPEDIA,
        source_rank=1,
        match_kind=ExternalSourceMatchKind.EXACT_TITLE,
        source_key="Vector_fixture",
        section_tag=None,
        title="Vector fixture",
        canonical_url="https://en.wikipedia.org/wiki/Vector_fixture",
        chunk_key="lead",
        section_keys=("lead",),
        kind="passage",
        heading_path=(),
        start_line=1,
        canonical_text="Fixture composition",
        model_text="Fixture composition",
        display_markdown="Fixture composition",
        start_offset=0,
        end_offset=19,
        canonical_source_length=19,
    )
    passage = observe_passage(result, ("fixture", "composition"), result.canonical_text)
    assert passage.identities == ("wikipedia:vector-fixture",)
    assert passage.missing_passage_terms == ()
    assert passage.evidence_matches_source
