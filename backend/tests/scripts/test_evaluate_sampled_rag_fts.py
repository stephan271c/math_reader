import sqlite3

import pytest

from app.core.config import Settings
from scripts.retrieval_evaluation.eval_embedding_cache import (
    CachedEmbedding,
    EmbeddingCacheSpec,
    EmbeddingSqliteCache,
)
from scripts.retrieval_evaluation.evaluate_sampled_rag_fts import (
    EvalChunk,
    _embed_for_evaluation,
    query_metrics,
)
from scripts.retrieval_evaluation.sampled_rag_bm25 import BM25_VARIANTS, bm25_ranking


def test_query_metrics_supports_multiple_graded_relevant_chunks() -> None:
    metrics = query_metrics(
        ["other", "best", "partial", "also"],
        {"best": 3, "partial": 1, "also": 2},
        depth=4,
    )

    assert metrics["success_at_4"] == 1.0
    assert metrics["mrr_at_4"] == 0.5
    assert metrics["precision_at_4"] == 0.5
    assert metrics["pooled_recall_at_4"] == 1.0
    assert 0.0 < metrics["ndcg_at_4"] < 1.0


def test_query_metrics_uses_zero_when_no_relevant_chunk_is_retrieved() -> None:
    metrics = query_metrics(["other"], {"best": 3}, depth=1)

    assert metrics == {
        "success_at_1": 0.0,
        "mrr_at_1": 0.0,
        "precision_at_1": 0.0,
        "pooled_recall_at_1": 0.0,
        "ndcg_at_1": 0.0,
    }


def test_embedding_cache_round_trips_float32_and_validates_dimensions(
    tmp_path,
) -> None:
    cache_path = tmp_path / "embeddings.sqlite3"
    cache = EmbeddingSqliteCache(cache_path)
    spec = EmbeddingCacheSpec(
        kind="passage",
        model="model",
        model_fingerprint="model@commit",
        sentence_transformers_version="5.1.0",
        transformers_version="5.0.0",
        backend="torch",
        backend_version="2.10.0",
        prompt_name=None,
    )
    cache_key = spec.cache_key("paper text")
    request = {
        "chunk": ("passage", cache_key),
        "duplicate-text-chunk": ("passage", cache_key),
    }

    assert cache.lookup(request) == {}
    cache.store(
        [
            CachedEmbedding(
                cache_key=cache_key,
                kind="passage",
                text_sha256="text-sha",
                vector=[0.1, 0.2],
            )
        ]
    )
    vectors = cache.lookup(request)
    assert set(vectors) == set(request)
    assert vectors["chunk"] == pytest.approx([0.1, 0.2])
    assert vectors["duplicate-text-chunk"] == pytest.approx([0.1, 0.2])

    with sqlite3.connect(cache_path) as connection:
        connection.execute(
            "UPDATE embeddings SET dimensions = 3 WHERE cache_key = ?",
            (cache_key,),
        )
    with pytest.raises(ValueError, match="dimension mismatch"):
        cache.lookup(request)


def test_embedding_cache_key_covers_encode_semantics() -> None:
    base = EmbeddingCacheSpec(
        kind="query",
        model="model",
        model_fingerprint="model@commit-a",
        sentence_transformers_version="5.1.0",
        transformers_version="5.0.0",
        backend="torch",
        backend_version="2.10.0",
        prompt_name="web_search_query",
    )

    assert base.cache_key("same text") == base.cache_key("same text")
    assert base.cache_key("same text") != base.cache_key("changed text")
    assert base.cache_key("same text") != EmbeddingCacheSpec(
        kind="passage",
        model="model",
        model_fingerprint="model@commit-a",
        sentence_transformers_version="5.1.0",
        transformers_version="5.0.0",
        backend="torch",
        backend_version="2.10.0",
        prompt_name=None,
    ).cache_key("same text")
    assert base.cache_key("same text") != EmbeddingCacheSpec(
        kind="query",
        model="model",
        model_fingerprint="model@commit-b",
        sentence_transformers_version="5.1.0",
        transformers_version="5.0.0",
        backend="torch",
        backend_version="2.10.0",
        prompt_name="web_search_query",
    ).cache_key("same text")
    assert base.cache_key("same text") != EmbeddingCacheSpec(
        kind="query",
        model="model",
        model_fingerprint="model@commit-a",
        sentence_transformers_version="5.1.0",
        transformers_version="5.1.0",
        backend="torch",
        backend_version="2.10.0",
        prompt_name="web_search_query",
    ).cache_key("same text")


def test_embedding_eval_reuses_cache_without_loading_model(
    tmp_path, monkeypatch
) -> None:
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "config.json").write_text('{"model": "fixture"}')
    settings = Settings(
        _env_file=None,
        embedding_model_name=str(model_path),
        embedding_query_prompt_name="web_search_query",
        embedding_device="cpu",
        embedding_backend="torch",
    )
    chunks = [
        EvalChunk(
            paper_id="paper",
            chunk_id=f"chunk_{index}",
            text=text,
            normalized_text=text,
            start=0,
            end=len(text),
            sha256=f"sha-{index}",
        )
        for index, text in enumerate(("first passage", "second passage"), start=1)
    ]
    cases = [{"id": "question", "query": "what is first?"}]
    encode_calls = []

    class FakeArray:
        def __init__(self, rows):
            self.rows = rows

        def tolist(self):
            return self.rows

    class FakeModel:
        def encode(self, texts, **kwargs):
            encode_calls.append((texts, kwargs))
            return FakeArray([[float(len(text)), 1.0] for text in texts])

    class FakeRuntime:
        def __init__(self, _settings):
            pass

        def load_model(self, *_args, **_kwargs):
            return FakeModel()

    monkeypatch.setattr(
        "scripts.retrieval_evaluation.evaluate_sampled_rag_fts.EmbeddingModelCache",
        FakeRuntime,
    )
    cache_path = tmp_path / "cache" / "embeddings.sqlite3"
    first = _embed_for_evaluation(
        chunks=chunks,
        cases=cases,
        settings=settings,
        cache_path=cache_path,
        requested_device="cpu",
        batch_size=2,
    )

    assert first.passage_misses == 2
    assert first.query_misses == 1
    assert first.passage_hits == 0
    assert first.query_hits == 0
    assert first.used_device == "cpu"
    assert len(encode_calls) == 2
    assert encode_calls[0][1]["batch_size"] == 2
    assert "prompt_name" not in encode_calls[0][1]
    assert encode_calls[1][1]["prompt_name"] == "web_search_query"

    class ModelLoadForbidden:
        def __init__(self, _settings):
            raise AssertionError("A full cache hit must not construct the runtime")

    monkeypatch.setattr(
        "scripts.retrieval_evaluation.evaluate_sampled_rag_fts.EmbeddingModelCache",
        ModelLoadForbidden,
    )
    second = _embed_for_evaluation(
        chunks=chunks,
        cases=cases,
        settings=settings,
        cache_path=cache_path,
        requested_device="auto",
        batch_size=64,
    )

    assert second.passage_vectors == first.passage_vectors
    assert second.query_vectors == first.query_vectors
    assert second.passage_hits == 2
    assert second.query_hits == 1
    assert second.passage_misses == 0
    assert second.query_misses == 0
    assert second.used_device is None


def test_bm25_ranking_excludes_signed_zero_nonmatches() -> None:
    class FakeCursor:
        def execute(self, _statement, _params) -> None:
            pass

        def fetchall(self):
            return [("matching", 2.5), ("nonmatching", -0.0)]

    assert bm25_ranking(
        FakeCursor(),
        query="ranked search",
        variant=BM25_VARIANTS[0],
        paper_id="paper",
        scope="document",
        candidate_limit=20,
    ) == [{"chunk_id": "matching", "score": 2.5}]
