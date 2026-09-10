"""Build and evaluate a paper-disjoint PostgreSQL hybrid-retrieval pilot."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import subprocess
from typing import Any, Literal

import psycopg
from psycopg import sql
from pgvector.psycopg import register_vector

from app.core.config import Settings
from app.rag.embeddings import EmbeddingModelCache
from app.rag.retrieval import RRF_K
from doc_processing.markdown.planning import build_chunk_plan
from doc_processing.retrieval.search_normalization import (
    SEARCH_NORMALIZATION_PROFILE,
    normalize_search_text,
    normalize_websearch_query,
)
from scripts.retrieval_evaluation.eval_embedding_cache import (
    CachedEmbedding,
    EmbeddingCacheSpec,
    EmbeddingSqliteCache,
)
from scripts.retrieval_evaluation.sampled_rag_bm25 import (
    bm25_modes,
    create_bm25_indexes,
)


Scope = Literal["document", "corpus"]
LexicalEngine = Literal["postgres_fts", "pg_textsearch"]
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
GRADE_RELEVANT_MIN = 2
DEFAULT_CANDIDATE_LIMIT = 150
DEFAULT_POOL_DEPTH = 20
DEFAULT_METRIC_DEPTHS = (5, 10)
DEFAULT_EMBEDDING_CACHE = (
    REPOSITORY_ROOT / "artifacts/hybrid_rag_fts_eval/embedding_cache.sqlite3"
)


@dataclass(frozen=True, slots=True)
class EvalChunk:
    paper_id: str
    chunk_id: str
    text: str
    normalized_text: str
    start: int
    end: int
    sha256: str

    @property
    def global_id(self) -> str:
        return f"{self.paper_id}:{self.chunk_id}"


@dataclass(frozen=True, slots=True)
class ModelFingerprint:
    value: str
    load_source: str
    resolved: bool


@dataclass(frozen=True, slots=True)
class EmbeddingRun:
    passage_vectors: list[list[float]]
    query_vectors: dict[str, list[float]]
    model_fingerprint: str
    requested_device: str
    used_device: str | None
    batch_size: int
    cache_path: Path
    passage_hits: int
    passage_misses: int
    query_hits: int
    query_misses: int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    export = subparsers.add_parser("export-chunks")
    export.add_argument("--papers", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    _add_chunking_args(export)

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--database-url", required=True)
    evaluate.add_argument("--papers", type=Path, required=True)
    evaluate.add_argument("--cases", type=Path, required=True)
    evaluate.add_argument("--judgments", type=Path)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--pool-output", type=Path, required=True)
    evaluate.add_argument(
        "--candidate-limit", type=int, default=DEFAULT_CANDIDATE_LIMIT
    )
    evaluate.add_argument("--pool-depth", type=int, default=DEFAULT_POOL_DEPTH)
    evaluate.add_argument("--bootstrap-samples", type=int, default=2_000)
    evaluate.add_argument("--bootstrap-seed", type=int, default=20260731)
    evaluate.add_argument(
        "--embedding-cache", type=Path, default=DEFAULT_EMBEDDING_CACHE
    )
    evaluate.add_argument(
        "--embedding-device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Device used for cache misses; cache entries are device-independent.",
    )
    evaluate.add_argument("--embedding-batch-size", type=int, default=32)
    evaluate.add_argument(
        "--lexical-engine",
        choices=("postgres_fts", "pg_textsearch"),
        default="postgres_fts",
        help="Rank lexical candidates with strict built-in FTS or pg_textsearch BM25.",
    )
    _add_chunking_args(evaluate)
    return parser


def _add_chunking_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-chars", type=int, default=4_000)
    parser.add_argument("--min-chunk-chars", type=int, default=1_000)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _workspace_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def load_chunks(
    papers_path: Path,
    *,
    max_chars: int,
    min_chunk_chars: int,
) -> tuple[dict[str, Any], list[EvalChunk]]:
    manifest = _read_json(papers_path)
    chunks: list[EvalChunk] = []
    seen_papers: set[str] = set()
    for paper in manifest["papers"]:
        paper_id = str(paper["paper_id"])
        if paper_id in seen_papers:
            raise ValueError(f"Duplicate paper_id: {paper_id}")
        seen_papers.add(paper_id)
        markdown_path = _workspace_path(paper["markdown_path"])
        text = markdown_path.read_text(encoding="utf-8")
        plan = build_chunk_plan(
            text,
            max_chars=max_chars,
            min_chunk_chars=min_chunk_chars,
        )
        for index, span in enumerate(plan.spans, start=1):
            chunk_text = text[span.start : span.end]
            chunks.append(
                EvalChunk(
                    paper_id=paper_id,
                    chunk_id=f"chunk_{index:04d}",
                    text=chunk_text,
                    normalized_text=normalize_search_text(chunk_text),
                    start=span.start,
                    end=span.end,
                    sha256=hashlib.sha256(chunk_text.encode()).hexdigest(),
                )
            )
    return manifest, chunks


def export_chunks(args: argparse.Namespace) -> int:
    papers, chunks = load_chunks(
        args.papers,
        max_chars=args.max_chars,
        min_chunk_chars=args.min_chunk_chars,
    )
    by_paper: dict[str, list[EvalChunk]] = defaultdict(list)
    for chunk in chunks:
        by_paper[chunk.paper_id].append(chunk)
    paper_metadata = {paper["paper_id"]: paper for paper in papers["papers"]}
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "chunker": {
            "implementation": "build_chunk_plan",
            "max_chars": args.max_chars,
            "min_chunk_chars": args.min_chunk_chars,
            "statement_protected_spans": False,
        },
        "papers": [
            {
                **paper_metadata[paper_id],
                "chunks": [
                    {
                        "chunk_id": chunk.chunk_id,
                        "start": chunk.start,
                        "end": chunk.end,
                        "sha256": chunk.sha256,
                        "text": chunk.text,
                    }
                    for chunk in paper_chunks
                ],
            }
            for paper_id, paper_chunks in by_paper.items()
        ],
    }
    _write_json(args.output, payload)
    return 0


def _global_chunk_id(paper_id: str, chunk_id: str) -> str:
    return chunk_id if ":" in chunk_id else f"{paper_id}:{chunk_id}"


def _load_cases(path: Path, available: set[str]) -> list[dict[str, Any]]:
    payload = _read_json(path)
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in payload["cases"]:
        case = dict(raw)
        case_id = str(case["id"])
        if case_id in seen:
            raise ValueError(f"Duplicate case id: {case_id}")
        seen.add(case_id)
        paper_id = str(case["paper_id"])
        authored = {
            _global_chunk_id(paper_id, chunk_id): int(grade)
            for chunk_id, grade in case["authored_relevance"].items()
        }
        missing = authored.keys() - available
        if missing:
            raise ValueError(f"Case {case_id} references missing chunks: {missing}")
        if not any(grade >= GRADE_RELEVANT_MIN for grade in authored.values()):
            raise ValueError(f"Case {case_id} has no answer-bearing authored chunk")
        case["authored_relevance"] = authored
        cases.append(case)
    return cases


def _load_judgments(
    path: Path | None, available: set[str]
) -> dict[str, dict[str, int]]:
    if path is None:
        return {}
    payload = _read_json(path)
    result: dict[str, dict[str, int]] = defaultdict(dict)
    for item in payload["judgments"]:
        chunk_id = str(item["chunk_id"])
        if chunk_id not in available:
            raise ValueError(f"Judgment references missing chunk: {chunk_id}")
        grade = int(item["grade"])
        if grade < 0 or grade > 3:
            raise ValueError(f"Invalid relevance grade {grade} for {chunk_id}")
        prior = result[str(item["case_id"])].get(chunk_id)
        if prior is not None and prior != grade:
            raise ValueError(
                f"Conflicting judgments for {item['case_id']} / {chunk_id}"
            )
        result[str(item["case_id"])][chunk_id] = grade
    return dict(result)


def _ranking_rows(cursor: psycopg.Cursor[Any]) -> list[dict[str, Any]]:
    return [
        {"chunk_id": chunk_id, "score": float(score)}
        for chunk_id, score in cursor.fetchall()
    ]


def _semantic_ranking(
    cursor: psycopg.Cursor[Any],
    *,
    query_embedding: list[float],
    paper_id: str,
    scope: Scope,
    candidate_limit: int,
) -> list[dict[str, Any]]:
    scope_sql = sql.SQL("WHERE paper_id = %s") if scope == "document" else sql.SQL("")
    params: list[object] = [query_embedding]
    if scope == "document":
        params.append(paper_id)
    params.extend([query_embedding, candidate_limit])
    cursor.execute(
        sql.SQL(
            """
            SELECT chunk_id, -(embedding <#> %s::vector) AS score
            FROM sampled_rag_fts_eval
            {scope_sql}
            ORDER BY embedding <#> %s::vector, chunk_id
            LIMIT %s
            """
        ).format(scope_sql=scope_sql),
        params,
    )
    return _ranking_rows(cursor)


def _keyword_ranking(
    cursor: psycopg.Cursor[Any],
    *,
    query: str,
    column: str,
    config: str,
    paper_id: str,
    scope: Scope,
    candidate_limit: int,
) -> list[dict[str, Any]]:
    scope_sql = sql.SQL("AND paper_id = %s") if scope == "document" else sql.SQL("")
    statement = sql.SQL(
        """
        SELECT chunk_id,
               ts_rank_cd(
                   to_tsvector({config}, {column}),
                   websearch_to_tsquery({config}, %s)
               ) AS score
        FROM sampled_rag_fts_eval
        WHERE to_tsvector({config}, {column})
              @@ websearch_to_tsquery({config}, %s)
              {scope_sql}
        ORDER BY score DESC, chunk_id
        LIMIT %s
        """
    ).format(
        config=sql.Literal(config),
        column=sql.Identifier(column),
        scope_sql=scope_sql,
    )
    params: list[object] = [query, query]
    if scope == "document":
        params.append(paper_id)
    params.append(candidate_limit)
    cursor.execute(statement, params)
    return _ranking_rows(cursor)


def _fused_ranking(
    semantic: Sequence[Mapping[str, Any]],
    keyword: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    semantic_ranks = {
        str(row["chunk_id"]): rank for rank, row in enumerate(semantic, start=1)
    }
    keyword_ranks = {
        str(row["chunk_id"]): rank for rank, row in enumerate(keyword, start=1)
    }
    candidates = semantic_ranks.keys() | keyword_ranks.keys()
    rows = [
        {
            "chunk_id": chunk_id,
            "score": (
                (1 / (RRF_K + semantic_ranks[chunk_id]))
                if chunk_id in semantic_ranks
                else 0
            )
            + (
                (1 / (RRF_K + keyword_ranks[chunk_id]))
                if chunk_id in keyword_ranks
                else 0
            ),
            "semantic_rank": semantic_ranks.get(chunk_id),
            "keyword_rank": keyword_ranks.get(chunk_id),
        }
        for chunk_id in candidates
    ]
    rows.sort(
        key=lambda row: (
            -float(row["score"]),
            row["semantic_rank"] or math.inf,
            row["keyword_rank"] or math.inf,
            row["chunk_id"],
        )
    )
    return rows


def _gain(grade: int) -> int:
    return (2**grade) - 1


def query_metrics(
    ranking: Sequence[str],
    relevance: Mapping[str, int],
    *,
    depth: int,
) -> dict[str, float]:
    relevant = {chunk_id for chunk_id, grade in relevance.items() if grade >= 2}
    retrieved = list(ranking[:depth])
    relevant_ranks = [
        rank for rank, chunk_id in enumerate(retrieved, start=1) if chunk_id in relevant
    ]
    dcg = sum(
        _gain(relevance.get(chunk_id, 0)) / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved, start=1)
    )
    ideal_grades = sorted(relevance.values(), reverse=True)[:depth]
    idcg = sum(
        _gain(grade) / math.log2(rank + 1)
        for rank, grade in enumerate(ideal_grades, start=1)
    )
    return {
        f"success_at_{depth}": float(bool(relevant_ranks)),
        f"mrr_at_{depth}": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
        f"precision_at_{depth}": (
            sum(chunk_id in relevant for chunk_id in retrieved) / depth
        ),
        f"pooled_recall_at_{depth}": (
            len({chunk_id for chunk_id in retrieved if chunk_id in relevant})
            / len(relevant)
            if relevant
            else 0.0
        ),
        f"ndcg_at_{depth}": dcg / idcg if idcg else 0.0,
    }


def _mean_metrics(rows: Sequence[Mapping[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: round(sum(row[key] for row in rows) / len(rows), 4) for key in rows[0]}


def _paper_cluster_ci(
    rows: Sequence[tuple[str, Mapping[str, float]]],
    *,
    samples: int,
    seed: int,
) -> dict[str, list[float]]:
    by_paper: dict[str, list[Mapping[str, float]]] = defaultdict(list)
    for paper_id, metrics in rows:
        by_paper[paper_id].append(metrics)
    paper_ids = sorted(by_paper)
    rng = random.Random(seed)
    distributions: dict[str, list[float]] = defaultdict(list)
    for _ in range(samples):
        sampled = [rng.choice(paper_ids) for _ in paper_ids]
        metric_rows = [row for paper_id in sampled for row in by_paper[paper_id]]
        for key, value in _mean_metrics(metric_rows).items():
            distributions[key].append(value)
    result: dict[str, list[float]] = {}
    for key, values in distributions.items():
        ordered = sorted(values)
        low = ordered[max(0, round(0.025 * (len(ordered) - 1)))]
        high = ordered[min(len(ordered) - 1, round(0.975 * (len(ordered) - 1)))]
        result[key] = [round(low, 4), round(high, 4)]
    return result


def _hash_chunks(chunks: Iterable[EvalChunk]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.global_id.encode())
        digest.update(b"\0")
        digest.update(chunk.sha256.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _git_sha() -> str | None:
    result = subprocess.run(
        ("git", "rev-parse", "HEAD"),
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() or None


def _discover_model_fingerprint(model_name: str) -> ModelFingerprint:
    model_path = Path(model_name).expanduser()
    if model_path.exists():
        resolved = model_path.resolve()
        return ModelFingerprint(
            value=_fingerprint_local_model(resolved),
            load_source=str(resolved),
            resolved=True,
        )

    snapshot = _cached_hugging_face_snapshot(model_name)
    if snapshot is not None:
        return ModelFingerprint(
            value=f"huggingface:{model_name}@{snapshot.name}",
            load_source=str(snapshot),
            resolved=True,
        )
    return ModelFingerprint(
        value=f"model-id:{model_name}",
        load_source=model_name,
        resolved=False,
    )


def _cached_hugging_face_snapshot(model_name: str) -> Path | None:
    try:
        from huggingface_hub import snapshot_download

        snapshot = Path(snapshot_download(model_name, local_files_only=True)).resolve()
    except (ImportError, OSError, ValueError):
        return None
    return snapshot if snapshot.is_dir() else None


def _fingerprint_local_model(model_path: Path) -> str:
    # Hugging Face snapshot directory names are immutable commit hashes. Avoid
    # reading multi-gigabyte weight files when that stronger identifier exists.
    if model_path.parent.name == "snapshots" and len(model_path.name) >= 7:
        return f"huggingface-snapshot:{model_path.name}"
    digest = hashlib.sha256()
    for path in sorted(item for item in model_path.rglob("*") if item.is_file()):
        relative = path.relative_to(model_path)
        stat = path.stat()
        digest.update(str(relative).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(stat.st_size).encode())
        digest.update(b"\0")
        if stat.st_size <= 1_000_000:
            digest.update(path.read_bytes())
        else:
            digest.update(str(stat.st_mtime_ns).encode())
        digest.update(b"\n")
    return f"local-manifest:{digest.hexdigest()}"


def _embedding_spec(
    *,
    kind: Literal["passage", "query"],
    settings: Settings,
    fingerprint: ModelFingerprint,
) -> EmbeddingCacheSpec:
    prompt_name = settings.embedding_query_prompt_name if kind == "query" else None
    prompt_name = prompt_name.strip() if prompt_name is not None else None
    return EmbeddingCacheSpec(
        kind=kind,
        model=settings.embedding_model_name,
        model_fingerprint=fingerprint.value,
        sentence_transformers_version=version("sentence-transformers"),
        transformers_version=version("transformers"),
        backend=settings.embedding_backend,
        backend_version=version(
            {
                "torch": "torch",
                "onnx": "onnxruntime",
                "openvino": "openvino",
            }[settings.embedding_backend]
        ),
        prompt_name=prompt_name or None,
        normalize_embeddings=False,
        truncate_dim=None,
        precision="float32",
    )


def _cache_requests(
    texts: Mapping[str, str],
    spec: EmbeddingCacheSpec,
) -> dict[str, tuple[Literal["passage", "query"], str]]:
    return {
        request_id: (spec.kind, spec.cache_key(text))
        for request_id, text in texts.items()
    }


def _resolve_embedding_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    import torch

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                "--embedding-device=cuda requested but CUDA is unavailable"
            )
        return "cuda"
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError(f"Unsupported embedding device: {requested}")


def _encode_missing(
    model: Any,
    texts: Sequence[str],
    *,
    spec: EmbeddingCacheSpec,
    device: str,
    batch_size: int,
) -> list[list[float]]:
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "show_progress_bar": len(texts) > batch_size,
        "output_value": "sentence_embedding",
        "precision": spec.precision,
        "convert_to_numpy": True,
        "device": device,
        "normalize_embeddings": spec.normalize_embeddings,
        "truncate_dim": spec.truncate_dim,
    }
    if spec.prompt_name:
        kwargs["prompt_name"] = spec.prompt_name
    embeddings = model.encode(list(texts), **kwargs)
    rows = embeddings.tolist()
    if len(rows) != len(texts):
        raise ValueError(
            f"Embedding model returned {len(rows)} vectors for {len(texts)} texts"
        )
    result = [[float(value) for value in row] for row in rows]
    dimensions = {len(row) for row in result}
    if not result or len(dimensions) != 1 or next(iter(dimensions)) <= 0:
        raise ValueError(f"Invalid computed embedding dimensions: {sorted(dimensions)}")
    if not all(math.isfinite(value) for row in result for value in row):
        raise ValueError("Embedding model returned a non-finite value")
    return result


def _embed_for_evaluation(
    *,
    chunks: Sequence[EvalChunk],
    cases: Sequence[Mapping[str, Any]],
    settings: Settings,
    cache_path: Path,
    requested_device: str,
    batch_size: int,
) -> EmbeddingRun:
    if batch_size <= 0:
        raise ValueError("embedding-batch-size must be positive")
    passage_texts = {chunk.global_id: chunk.text for chunk in chunks}
    query_texts = {str(case["id"]): str(case["query"]) for case in cases}
    if not passage_texts or not query_texts:
        raise ValueError("At least one passage and query are required")

    fingerprint = _discover_model_fingerprint(settings.embedding_model_name)
    passage_spec = _embedding_spec(
        kind="passage", settings=settings, fingerprint=fingerprint
    )
    query_spec = _embedding_spec(
        kind="query", settings=settings, fingerprint=fingerprint
    )
    passage_requests = _cache_requests(passage_texts, passage_spec)
    query_requests = _cache_requests(query_texts, query_spec)
    cache = EmbeddingSqliteCache(cache_path)
    passage_vectors = cache.lookup(passage_requests) if fingerprint.resolved else {}
    query_vectors = cache.lookup(query_requests) if fingerprint.resolved else {}
    computed_passage_count = 0
    computed_query_count = 0
    used_device: str | None = None

    if len(passage_vectors) < len(passage_texts) or len(query_vectors) < len(
        query_texts
    ):
        used_device = _resolve_embedding_device(requested_device)
        runtime = EmbeddingModelCache(settings)
        model = runtime.load_model(
            fingerprint.load_source,
            device=used_device,
            backend=settings.embedding_backend,
        )

        # A first load may have populated the Hugging Face snapshot cache. Rekey
        # against its immutable commit before doing expensive inference.
        loaded_fingerprint = _discover_model_fingerprint(settings.embedding_model_name)
        if loaded_fingerprint.resolved and loaded_fingerprint != fingerprint:
            fingerprint = loaded_fingerprint
            passage_spec = _embedding_spec(
                kind="passage", settings=settings, fingerprint=fingerprint
            )
            query_spec = _embedding_spec(
                kind="query", settings=settings, fingerprint=fingerprint
            )
            passage_requests = _cache_requests(passage_texts, passage_spec)
            query_requests = _cache_requests(query_texts, query_spec)
            passage_vectors = cache.lookup(passage_requests)
            query_vectors = cache.lookup(query_requests)

        missing_passage_ids = [
            request_id
            for request_id in passage_texts
            if request_id not in passage_vectors
        ]
        if missing_passage_ids:
            computed_passage_count = len(missing_passage_ids)
            computed = _encode_missing(
                model,
                [passage_texts[request_id] for request_id in missing_passage_ids],
                spec=passage_spec,
                device=used_device,
                batch_size=batch_size,
            )
            entries: list[CachedEmbedding] = []
            for request_id, vector in zip(missing_passage_ids, computed, strict=True):
                passage_vectors[request_id] = vector
                entries.append(
                    CachedEmbedding(
                        cache_key=passage_requests[request_id][1],
                        kind="passage",
                        text_sha256=hashlib.sha256(
                            passage_texts[request_id].encode("utf-8")
                        ).hexdigest(),
                        vector=vector,
                    )
                )
            cache.store(entries)

        missing_query_ids = [
            request_id for request_id in query_texts if request_id not in query_vectors
        ]
        if missing_query_ids:
            computed_query_count = len(missing_query_ids)
            computed = _encode_missing(
                model,
                [query_texts[request_id] for request_id in missing_query_ids],
                spec=query_spec,
                device=used_device,
                batch_size=batch_size,
            )
            entries = []
            for request_id, vector in zip(missing_query_ids, computed, strict=True):
                query_vectors[request_id] = vector
                entries.append(
                    CachedEmbedding(
                        cache_key=query_requests[request_id][1],
                        kind="query",
                        text_sha256=hashlib.sha256(
                            query_texts[request_id].encode("utf-8")
                        ).hexdigest(),
                        vector=vector,
                    )
                )
            cache.store(entries)

    dimensions = {
        len(vector) for vector in [*passage_vectors.values(), *query_vectors.values()]
    }
    if len(dimensions) != 1:
        raise ValueError(
            f"Mixed passage/query embedding dimensions: {sorted(dimensions)}"
        )
    return EmbeddingRun(
        passage_vectors=[passage_vectors[chunk.global_id] for chunk in chunks],
        query_vectors={case_id: query_vectors[case_id] for case_id in query_texts},
        model_fingerprint=fingerprint.value,
        requested_device=requested_device,
        used_device=used_device,
        batch_size=batch_size,
        cache_path=cache_path,
        passage_hits=len(passage_texts) - computed_passage_count,
        passage_misses=computed_passage_count,
        query_hits=len(query_texts) - computed_query_count,
        query_misses=computed_query_count,
    )


def _database_provenance(cursor: psycopg.Cursor[Any]) -> dict[str, Any]:
    cursor.execute("SHOW server_version")
    server_version = cursor.fetchone()[0]
    cursor.execute(
        "SELECT extname, extversion FROM pg_extension "
        "WHERE extname IN ('vector', 'pg_textsearch')"
    )
    extensions = dict(cursor.fetchall())
    cursor.execute("SELECT to_regclass('public.alembic_version')")
    migration_table = cursor.fetchone()[0]
    migration_version = None
    if migration_table is not None:
        cursor.execute("SELECT version_num FROM alembic_version")
        migration_version = cursor.fetchone()[0]
    return {
        "postgresql_version": server_version,
        "pgvector_version": extensions.get("vector"),
        "pg_textsearch_version": extensions.get("pg_textsearch"),
        "alembic_version": migration_version,
    }


def _create_eval_table(
    cursor: psycopg.Cursor[Any],
    *,
    chunks: Sequence[EvalChunk],
    embeddings: Sequence[Sequence[float]],
    lexical_engine: LexicalEngine,
) -> None:
    dimensions = len(embeddings[0])
    cursor.execute(
        sql.SQL(
            """
            CREATE TEMP TABLE sampled_rag_fts_eval (
                paper_id text NOT NULL,
                chunk_id text PRIMARY KEY,
                raw_text text NOT NULL,
                normalized_text text NOT NULL,
                embedding vector({dimensions}) NOT NULL
            ) ON COMMIT DROP
            """
        ).format(dimensions=sql.Literal(dimensions))
    )
    cursor.executemany(
        "INSERT INTO sampled_rag_fts_eval VALUES (%s, %s, %s, %s, %s)",
        [
            (
                chunk.paper_id,
                chunk.global_id,
                chunk.text,
                chunk.normalized_text,
                list(embedding),
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ],
    )
    if lexical_engine == "postgres_fts":
        for name, column, config in (
            ("raw_simple", "raw_text", "simple"),
            ("raw_english", "raw_text", "english"),
            ("custom_simple", "normalized_text", "simple"),
            ("custom_english", "normalized_text", "english"),
        ):
            cursor.execute(
                sql.SQL(
                    "CREATE INDEX {name} ON sampled_rag_fts_eval USING GIN "
                    "(to_tsvector({config}, {column}))"
                ).format(
                    name=sql.Identifier(f"sampled_rag_{name}_gin"),
                    config=sql.Literal(config),
                    column=sql.Identifier(column),
                )
            )
    elif lexical_engine == "pg_textsearch":
        create_bm25_indexes(cursor)
    else:
        raise AssertionError(lexical_engine)
    cursor.execute(
        "CREATE INDEX sampled_rag_embedding_hnsw ON sampled_rag_fts_eval "
        "USING hnsw (embedding vector_ip_ops)"
    )
    cursor.execute("ANALYZE sampled_rag_fts_eval")


def evaluate(args: argparse.Namespace) -> int:
    if (
        args.candidate_limit <= 0
        or args.pool_depth <= 0
        or args.embedding_batch_size <= 0
    ):
        raise ValueError(
            "candidate-limit, pool-depth, and embedding-batch-size must be positive"
        )
    papers, chunks = load_chunks(
        args.papers,
        max_chars=args.max_chars,
        min_chunk_chars=args.min_chunk_chars,
    )
    available = {chunk.global_id for chunk in chunks}
    cases = _load_cases(args.cases, available)
    judgments = _load_judgments(args.judgments, available)
    settings = Settings()
    embedding_run = _embed_for_evaluation(
        chunks=chunks,
        cases=cases,
        settings=settings,
        cache_path=args.embedding_cache.resolve(),
        requested_device=args.embedding_device,
        batch_size=args.embedding_batch_size,
    )
    passage_embeddings = embedding_run.passage_vectors
    query_embeddings = embedding_run.query_vectors

    rankings: list[dict[str, Any]] = []
    with psycopg.connect(args.database_url) as connection:
        register_vector(connection)
        with connection.cursor() as cursor:
            provenance = _database_provenance(cursor)
            if (
                args.lexical_engine == "pg_textsearch"
                and provenance["pg_textsearch_version"] is None
            ):
                raise ValueError(
                    "--lexical-engine=pg_textsearch requires the pg_textsearch "
                    "extension to be installed and preloaded"
                )
            _create_eval_table(
                cursor,
                chunks=chunks,
                embeddings=passage_embeddings,
                lexical_engine=args.lexical_engine,
            )
            cursor.execute("SET LOCAL hnsw.ef_search = 200")
            for case in cases:
                normalized_query = normalize_websearch_query(case["query"])
                for scope in ("document", "corpus"):
                    semantic = _semantic_ranking(
                        cursor,
                        query_embedding=query_embeddings[case["id"]],
                        paper_id=case["paper_id"],
                        scope=scope,
                        candidate_limit=args.candidate_limit,
                    )
                    if args.lexical_engine == "postgres_fts":
                        strict_fts = {
                            "raw_simple_fts": _keyword_ranking(
                                cursor,
                                query=case["query"],
                                column="raw_text",
                                config="simple",
                                paper_id=case["paper_id"],
                                scope=scope,
                                candidate_limit=args.candidate_limit,
                            ),
                            "raw_english_fts": _keyword_ranking(
                                cursor,
                                query=case["query"],
                                column="raw_text",
                                config="english",
                                paper_id=case["paper_id"],
                                scope=scope,
                                candidate_limit=args.candidate_limit,
                            ),
                            "custom_simple_fts": _keyword_ranking(
                                cursor,
                                query=normalized_query,
                                column="normalized_text",
                                config="simple",
                                paper_id=case["paper_id"],
                                scope=scope,
                                candidate_limit=args.candidate_limit,
                            ),
                            "custom_english_fts": _keyword_ranking(
                                cursor,
                                query=normalized_query,
                                column="normalized_text",
                                config="english",
                                paper_id=case["paper_id"],
                                scope=scope,
                                candidate_limit=args.candidate_limit,
                            ),
                        }
                        lexical = strict_fts
                    else:
                        lexical = bm25_modes(
                            cursor,
                            raw_query=case["query"],
                            normalized_query=normalized_query,
                            paper_id=case["paper_id"],
                            scope=scope,
                            candidate_limit=args.candidate_limit,
                        )
                    modes = {
                        "vector_only": semantic,
                        **lexical,
                        **{
                            f"vector_{name}_rrf": _fused_ranking(semantic, rows)
                            for name, rows in lexical.items()
                        },
                    }
                    rankings.append(
                        {
                            "case_id": case["id"],
                            "paper_id": case["paper_id"],
                            "query_type": case.get("query_type", "unspecified"),
                            "scope": scope,
                            "normalized_query": normalized_query,
                            "modes": {
                                name: rows[: args.pool_depth]
                                for name, rows in modes.items()
                            },
                        }
                    )

    case_by_id = {case["id"]: case for case in cases}
    per_mode: dict[tuple[str, str], list[tuple[str, dict[str, float]]]] = defaultdict(
        list
    )
    query_results: list[dict[str, Any]] = []
    for result in rankings:
        case = case_by_id[result["case_id"]]
        relevance = dict(case["authored_relevance"])
        relevance.update(judgments.get(case["id"], {}))
        mode_metrics: dict[str, dict[str, float]] = {}
        for mode, rows in result["modes"].items():
            ranking = [row["chunk_id"] for row in rows]
            metrics: dict[str, float] = {}
            for depth in DEFAULT_METRIC_DEPTHS:
                metrics.update(query_metrics(ranking, relevance, depth=depth))
            mode_metrics[mode] = metrics
            per_mode[(result["scope"], mode)].append((case["paper_id"], metrics))
        query_results.append(
            {
                "case_id": case["id"],
                "paper_id": case["paper_id"],
                "query_type": case.get("query_type", "unspecified"),
                "scope": result["scope"],
                "relevance": relevance,
                "metrics": mode_metrics,
            }
        )

    aggregate: dict[str, dict[str, Any]] = defaultdict(dict)
    for (scope, mode), rows in per_mode.items():
        aggregate[scope][mode] = {
            "queries": len(rows),
            "metrics": _mean_metrics([metrics for _paper, metrics in rows]),
            "paper_cluster_bootstrap_95_ci": _paper_cluster_ci(
                rows,
                samples=args.bootstrap_samples,
                seed=args.bootstrap_seed,
            ),
        }

    chunk_by_id = {chunk.global_id: chunk for chunk in chunks}
    pool_items: list[dict[str, Any]] = []
    for result in rankings:
        pooled_ids = {
            row["chunk_id"]
            for rows in result["modes"].values()
            for row in rows[: args.pool_depth]
        }
        for chunk_id in sorted(pooled_ids):
            chunk = chunk_by_id[chunk_id]
            pool_items.append(
                {
                    "case_id": result["case_id"],
                    "query": case_by_id[result["case_id"]]["query"],
                    "scope": result["scope"],
                    "chunk_id": chunk_id,
                    "paper_id": chunk.paper_id,
                    "text": chunk.text,
                }
            )

    output = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "normalization_profile": SEARCH_NORMALIZATION_PROFILE,
        "embedding": {
            "model": settings.embedding_model_name,
            "query_prompt_name": settings.embedding_query_prompt_name,
            "model_fingerprint": embedding_run.model_fingerprint,
            "requested_device": embedding_run.requested_device,
            "used_device": embedding_run.used_device,
            "backend": settings.embedding_backend,
            "sentence_transformers_version": version("sentence-transformers"),
            "transformers_version": version("transformers"),
            "batch_size": embedding_run.batch_size,
            "dimensions": len(passage_embeddings[0]),
            "precision": "float32",
            "normalize_embeddings": False,
            "truncate_dim": None,
            "cache": {
                "path": str(embedding_run.cache_path),
                "passage_hits": embedding_run.passage_hits,
                "passage_misses": embedding_run.passage_misses,
                "query_hits": embedding_run.query_hits,
                "query_misses": embedding_run.query_misses,
                "total_hits": embedding_run.passage_hits + embedding_run.query_hits,
                "total_misses": embedding_run.passage_misses
                + embedding_run.query_misses,
            },
            "passages_reembedded_for_run": embedding_run.passage_misses > 0,
        },
        "chunker": {
            "implementation": "build_chunk_plan",
            "max_chars": args.max_chars,
            "min_chunk_chars": args.min_chunk_chars,
            "statement_protected_spans": False,
        },
        "database": provenance,
        "lexical_engine": args.lexical_engine,
        "rrf_k": RRF_K,
        "candidate_limit": args.candidate_limit,
        "pool_depth": args.pool_depth,
        "paper_count": len(papers["papers"]),
        "chunk_count": len(chunks),
        "query_count": len(cases),
        "corpus_chunk_sha256": _hash_chunks(chunks),
        "judgments_supplied": args.judgments is not None,
        "relevance_threshold": GRADE_RELEVANT_MIN,
        "aggregate": dict(aggregate),
        "queries": query_results,
        "rankings": rankings,
    }
    _write_json(args.output, output)
    _write_json(
        args.pool_output,
        {
            "schema_version": 1,
            "description": "Deduplicated per-case candidate pool; system identity is omitted.",
            "pool_depth": args.pool_depth,
            "items": pool_items,
        },
    )
    return 0


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "export-chunks":
        return export_chunks(args)
    if args.command == "evaluate":
        return evaluate(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
