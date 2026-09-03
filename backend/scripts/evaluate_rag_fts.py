"""Evaluate lexical and hybrid retrieval on labeled persisted RAG chunks."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import math
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from app.core.config import get_settings
from app.rag.embeddings import embed_query
from app.rag.retrieval import RRF_K
from doc_processing.retrieval.search_normalization import (
    SEARCH_NORMALIZATION_PROFILE,
    normalize_search_text,
    normalize_websearch_query,
)

CANDIDATE_LIMIT = 100


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--database-url", required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _vector(value: object) -> list[float]:
    if isinstance(value, str):
        return [float(component) for component in value.strip("[]").split(",")]
    return [float(component) for component in value]  # type: ignore[arg-type]


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _keyword_ranks(
    cursor: psycopg.Cursor[Any],
    *,
    query: str,
    column: str,
    config: str,
) -> dict[str, int]:
    statement = sql.SQL(
        """
        SELECT chunk_id
        FROM rag_fts_eval
        WHERE to_tsvector({config}, {column})
              @@ websearch_to_tsquery({config}, %s)
        ORDER BY ts_rank_cd(
                     to_tsvector({config}, {column}),
                     websearch_to_tsquery({config}, %s)
                 ) DESC,
                 chunk_id ASC
        LIMIT {candidate_limit}
        """
    ).format(
        config=sql.Literal(config),
        column=sql.Identifier(column),
        candidate_limit=sql.Literal(CANDIDATE_LIMIT),
    )
    cursor.execute(statement, (query, query))
    return {chunk_id: rank for rank, (chunk_id,) in enumerate(cursor, start=1)}


def _fused_ranking(
    semantic_ranks: dict[str, int],
    keyword_ranks: dict[str, int],
) -> list[str]:
    candidates = semantic_ranks.keys() | keyword_ranks.keys()
    return sorted(
        candidates,
        key=lambda chunk_id: (
            -(
                (1 / (RRF_K + semantic_ranks[chunk_id]))
                if chunk_id in semantic_ranks
                else 0
            )
            - (
                (1 / (RRF_K + keyword_ranks[chunk_id]))
                if chunk_id in keyword_ranks
                else 0
            ),
            semantic_ranks.get(chunk_id, math.inf),
            keyword_ranks.get(chunk_id, math.inf),
            chunk_id,
        ),
    )


def _rank_or_none(ranking: list[str], target: str) -> int | None:
    try:
        return ranking.index(target) + 1
    except ValueError:
        return None


def _metrics(ranks: list[int | None]) -> dict[str, float | int]:
    count = len(ranks)
    return {
        "queries": count,
        "recall_at_5": round(
            sum(rank is not None and rank <= 5 for rank in ranks) / count, 4
        ),
        "recall_at_10": round(
            sum(rank is not None and rank <= 10 for rank in ranks) / count,
            4,
        ),
        "mrr_at_10": round(
            sum(1 / rank for rank in ranks if rank is not None and rank <= 10) / count,
            4,
        ),
        "ndcg_at_10": round(
            sum(
                1 / math.log2(rank + 1)
                for rank in ranks
                if rank is not None and rank <= 10
            )
            / count,
            4,
        ),
    }


def evaluate(database_url: str, cases_path: Path) -> dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))["cases"]
    document_ids = {case["document_id"] for case in cases}
    if len(document_ids) != 1:
        raise ValueError("The focused evaluator currently requires one document.")
    document_id = next(iter(document_ids))

    with psycopg.connect(database_url) as connection, connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT chunk_id, text, embedding
            FROM document_chunks
            WHERE document_id = %s AND embedding IS NOT NULL
            ORDER BY chunk_id
            """,
            (document_id,),
        )
        chunks = [
            (chunk_id, text, _vector(embedding))
            for chunk_id, text, embedding in cursor.fetchall()
        ]
        targets = {case["target_chunk_id"] for case in cases}
        available = {chunk_id for chunk_id, _text, _embedding in chunks}
        missing = targets - available
        if missing:
            raise ValueError(f"Benchmark target chunks are missing: {sorted(missing)}")

        cursor.execute(
            """
            CREATE TEMP TABLE rag_fts_eval (
                chunk_id text PRIMARY KEY,
                raw_text text NOT NULL,
                normalized_text text NOT NULL
            ) ON COMMIT DROP
            """
        )
        cursor.executemany(
            "INSERT INTO rag_fts_eval VALUES (%s, %s, %s)",
            [
                (chunk_id, text, normalize_search_text(text))
                for chunk_id, text, _embedding in chunks
            ],
        )

        modes = {
            "vector_only": [],
            "raw_simple_fts": [],
            "raw_english_fts": [],
            "custom_simple_fts": [],
            "custom_english_fts": [],
            "vector_raw_simple_rrf": [],
            "vector_raw_english_rrf": [],
            "vector_custom_simple_rrf": [],
            "vector_custom_english_rrf": [],
        }
        query_results = []
        for case in cases:
            query = case["query"]
            target = case["target_chunk_id"]
            query_embedding = embed_query(query)
            semantic_order = [
                chunk_id
                for chunk_id, _text, embedding in sorted(
                    chunks,
                    key=lambda chunk: (-_dot(query_embedding, chunk[2]), chunk[0]),
                )[:CANDIDATE_LIMIT]
            ]
            semantic_ranks = {
                chunk_id: rank for rank, chunk_id in enumerate(semantic_order, start=1)
            }
            normalized_query = normalize_websearch_query(query)
            lexical = {
                "raw_simple": _keyword_ranks(
                    cursor,
                    query=query,
                    column="raw_text",
                    config="simple",
                ),
                "raw_english": _keyword_ranks(
                    cursor,
                    query=query,
                    column="raw_text",
                    config="english",
                ),
                "custom_simple": _keyword_ranks(
                    cursor,
                    query=normalized_query,
                    column="normalized_text",
                    config="simple",
                ),
                "custom_english": _keyword_ranks(
                    cursor,
                    query=normalized_query,
                    column="normalized_text",
                    config="english",
                ),
            }
            rankings = {
                "vector_only": semantic_order,
                **{f"{name}_fts": list(ranks) for name, ranks in lexical.items()},
                **{
                    f"vector_{name}_rrf": _fused_ranking(semantic_ranks, ranks)
                    for name, ranks in lexical.items()
                },
            }
            ranks = {
                name: _rank_or_none(ranking, target)
                for name, ranking in rankings.items()
            }
            for name, rank in ranks.items():
                modes[name].append(rank)
            query_results.append(
                {
                    "case_id": case["id"],
                    "target_chunk_id": target,
                    "normalized_query": normalized_query,
                    "ranks": ranks,
                }
            )

    settings = get_settings()
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "normalization_profile": SEARCH_NORMALIZATION_PROFILE,
        "embedding_model": settings.embedding_model_name,
        "embedding_query_prompt_name": settings.embedding_query_prompt_name,
        "rrf_k": RRF_K,
        "candidate_limit": CANDIDATE_LIMIT,
        "document_id": document_id,
        "chunk_count": len(chunks),
        "metrics": {name: _metrics(ranks) for name, ranks in modes.items()},
        "queries": query_results,
    }


def main() -> int:
    args = build_parser().parse_args()
    result = evaluate(args.database_url, args.cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
