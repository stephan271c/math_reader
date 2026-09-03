"""pg_textsearch BM25 helpers for the sampled-paper retrieval evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import psycopg
from psycopg import sql


Scope = Literal["document", "corpus"]
EVAL_TABLE = "sampled_rag_fts_eval"


@dataclass(frozen=True, slots=True)
class Bm25Variant:
    name: str
    column: str
    text_config: str

    @property
    def index_name(self) -> str:
        return f"sampled_rag_{self.name}_bm25"


BM25_VARIANTS: tuple[Bm25Variant, ...] = (
    Bm25Variant("raw_english", "raw_text", "english"),
    Bm25Variant("custom_english", "normalized_text", "english"),
)


def create_bm25_indexes(cursor: psycopg.Cursor[Any]) -> None:
    """Build all lexical challengers after the temporary table is populated."""

    cursor.execute(
        sql.SQL("CREATE INDEX sampled_rag_paper_id_btree ON {table} (paper_id)").format(
            table=sql.Identifier(EVAL_TABLE)
        )
    )
    for variant in BM25_VARIANTS:
        cursor.execute(
            sql.SQL(
                "CREATE INDEX {index} ON {table} USING bm25 ({column}) "
                "WITH (text_config={text_config})"
            ).format(
                index=sql.Identifier(variant.index_name),
                table=sql.Identifier(EVAL_TABLE),
                column=sql.Identifier(variant.column),
                text_config=sql.Literal(variant.text_config),
            )
        )
    cursor.execute(sql.SQL("ANALYZE {table}").format(table=sql.Identifier(EVAL_TABLE)))


def bm25_ranking(
    cursor: psycopg.Cursor[Any],
    *,
    query: str,
    variant: Bm25Variant,
    paper_id: str,
    scope: Scope,
    candidate_limit: int,
) -> list[dict[str, Any]]:
    """Return pg_textsearch's optional-term BM25 ranking for one query."""

    scope_sql = sql.SQL("WHERE paper_id = %s") if scope == "document" else sql.SQL("")
    score = sql.SQL("{column} <@> to_bm25query(%s, {index_name})").format(
        column=sql.Identifier(variant.column),
        index_name=sql.Literal(variant.index_name),
    )
    statement = sql.SQL(
        """
        SELECT chunk_id, -({select_score}) AS score
        FROM {table}
        {scope_sql}
        ORDER BY {order_score}
        LIMIT %s
        """
    ).format(
        select_score=score,
        table=sql.Identifier(EVAL_TABLE),
        scope_sql=scope_sql,
        order_score=score,
    )
    params: list[object] = [query]
    if scope == "document":
        params.append(paper_id)
    params.extend([query, candidate_limit])
    cursor.execute(statement, params)
    rows = [
        {"chunk_id": chunk_id, "score": float(value)}
        for chunk_id, value in cursor.fetchall()
    ]
    # A selective document filter can make PostgreSQL choose a filtered scan
    # that also emits nonmatching rows with a signed-zero score. Those are not
    # lexical candidates and must not participate in RRF.
    return [row for row in rows if float(row["score"]) > 0]


def bm25_modes(
    cursor: psycopg.Cursor[Any],
    *,
    raw_query: str,
    normalized_query: str,
    paper_id: str,
    scope: Scope,
    candidate_limit: int,
) -> dict[str, Sequence[dict[str, Any]]]:
    """Evaluate raw and math-normalized text with English BM25 tokenization.

    pg_textsearch requires an explicitly named index to be the planner's chosen
    index. Keeping one BM25 index per source column avoids ambiguity between
    differently tokenized indexes over the same expression.
    """

    return {
        f"{variant.name}_bm25": bm25_ranking(
            cursor,
            query=(
                normalized_query if variant.column == "normalized_text" else raw_query
            ),
            variant=variant,
            paper_id=paper_id,
            scope=scope,
            candidate_limit=candidate_limit,
        )
        for variant in BM25_VARIANTS
    }
