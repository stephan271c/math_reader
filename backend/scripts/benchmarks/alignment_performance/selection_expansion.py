"""Bounded expansion benchmark with real SQL against ephemeral in-memory SQLite.

Run from backend: uv run python -m
scripts.benchmarks.alignment_performance.selection_expansion
Preparation/seeding is excluded. Each sample uses a fresh ORM session, warm database
and prepared alignment. SQLite timings are not production PostgreSQL latency.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
import json
from statistics import median
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session
import app.db.models  # noqa: F401

from app.documents.regions import AppLineRegion
from app.documents.selection.response_drafts import ResolvedSelectionDraft
from app.documents.selection import statement_expansion as expansion
from app.statement_index.models import (
    DocumentStatement,
    DocumentStatementEdge,
    DocumentStatementLabel,
)
from doc_processing.markdown.parsing import MarkdownSentenceSpan
from doc_processing.selection.resolution import (
    SelectionOffsets,
    sentence_indices_for_span,
)
from doc_processing.selection.shards import (
    AlignmentFragmentReadModel,
    AlignmentLineReadModel,
    SelectionAlignmentIndex,
)


class CountedSentences(Sequence):
    def __init__(self, spans):
        self.spans = spans
        self.visits = 0

    def __len__(self):
        return len(self.spans)

    def __getitem__(self, index):
        self.visits += 1
        return self.spans[index]


class AsyncSessionAdapter:
    """Harness-only adapter: exercise production SQL using a disposable SQLite DB."""

    def __init__(self, session, counts):
        self.session = session
        self.counts = counts

    async def scalars(self, statement):
        result = self.session.scalars(statement)
        # ORM hydration is performed when all() is called by the production query.
        return CountedRows(result, self.counts)

    async def execute(self, statement):
        return CountedRows(self.session.execute(statement), self.counts)


class CountedRows:
    def __init__(self, rows, counts):
        self.rows = rows
        self.counts = counts

    def all(self):
        rows = self.rows.all()
        self.counts["query_rows"] += len(rows)
        return rows


def fixture(count):
    document_id = uuid4()
    texts = [f"Lemma {i}. Statement content." for i in range(count)]
    markdown = "\n".join(texts)
    lines = []
    spans = []
    rows = []
    start = 0
    for i, text in enumerate(texts):
        end = start + len(text)
        spans.append(
            MarkdownSentenceSpan(sentence_index=i, start=start, end=end, text=text)
        )
        lines.append(
            AlignmentLineReadModel(
                global_line_index=i,
                page_index=i // 20,
                block_index=0,
                line_index=i % 20,
                bbox_2d=(0.0, float(i % 20 * 20), 100.0, float(i % 20 * 20 + 15)),
                text=text,
                text_excerpt=text,
                markdown_fragments=(
                    AlignmentFragmentReadModel(
                        text=text, markdown_start=start, markdown_end=end
                    ),
                ),
                match_modes=("direct",),
            )
        )
        rows.append(
            dict(
                id=uuid4(),
                document_id=document_id,
                statement_index=i,
                statement_type="Lemma",
                author_label=str(i),
                system_number=str(i),
                statement_text=text,
                markdown_start_offset=start,
                markdown_end_offset=end,
            )
        )
        start = end + 1
    engine = create_engine("sqlite://")
    for model in (DocumentStatement, DocumentStatementLabel, DocumentStatementEdge):
        model.__table__.create(engine)
    with engine.begin() as connection:
        connection.execute(DocumentStatement.__table__.insert(), rows)
    return (
        engine,
        document_id,
        markdown,
        SelectionAlignmentIndex(lines=tuple(lines)),
        spans,
    )


async def benchmark(count, repeats):
    engine, document_id, markdown, alignment, spans = fixture(count)
    for location, indices in [("beginning", (0, 1)), ("end", (count - 2, count - 1))]:
        for mode in ("offset", "no_offset"):
            samples = []
            for _ in range(repeats):
                counts = Counter(
                    sql_queries=0,
                    relationship_queries=0,
                    query_rows=0,
                    geometry_calls=0,
                    hydrated_regions=0,
                    bbox_or_identity_comparisons=0,
                    page_mapping_visits=0,
                )
                sentences = CountedSentences(spans)
                selected = [alignment.lines[i] for i in indices]
                start = selected[0].markdown_fragments[0].markdown_start
                end = selected[-1].markdown_fragments[0].markdown_end
                draft = ResolvedSelectionDraft(
                    document_id=document_id,
                    text="\n".join(line.text for line in selected),
                    sentence_indices=[],
                    source_offsets=SelectionOffsets(
                        start=start if mode == "offset" else None,
                        end=end if mode == "offset" else None,
                    ),
                    line_regions=[
                        AppLineRegion(
                            page_index=line.page_index,
                            bbox_2d=line.bbox_2d,
                            global_line_index=line.global_line_index,
                        )
                        for line in selected
                    ],
                )
                original_regions = (
                    SelectionAlignmentIndex.line_regions_for_markdown_span
                )
                original_overlap = expansion._line_regions_overlap
                original_page = SelectionAlignmentIndex.mappings_for_page

                def regions(self, start, end):
                    result = original_regions(self, start, end)
                    counts["geometry_calls"] += 1
                    counts["hydrated_regions"] += len(result)
                    return result

                def page_mappings(self, page_index):
                    mappings = original_page(self, page_index)
                    counts["page_mapping_visits"] += len(mappings)
                    return mappings

                def overlap(left, right):
                    counts["bbox_or_identity_comparisons"] += 1
                    return original_overlap(left, right)

                def sql(conn, cursor, statement, parameters, context, executemany):
                    counts["sql_queries"] += 1
                    if (
                        "document_statement_labels" in statement
                        or "document_statement_edges" in statement
                    ):
                        counts["relationship_queries"] += 1

                event.listen(engine, "before_cursor_execute", sql)
                with Session(engine) as session, ExitStack() as stack:
                    stack.enter_context(
                        patch.object(
                            SelectionAlignmentIndex,
                            "line_regions_for_markdown_span",
                            regions,
                        )
                    )
                    stack.enter_context(
                        patch.object(expansion, "_line_regions_overlap", overlap)
                    )
                    stack.enter_context(
                        patch.object(
                            SelectionAlignmentIndex, "mappings_for_page", page_mappings
                        )
                    )
                    then = perf_counter()
                    result = await expansion.expand_selection_to_statements(
                        document_id=document_id,
                        markdown_text=markdown,
                        sentence_spans=(),
                        selection=draft,
                        session=AsyncSessionAdapter(session, counts),
                        alignment_index=alignment,
                    )
                    expansion_ms = (perf_counter() - then) * 1000
                    assert result.text == markdown[start:end].strip()
                    assert result.source_offsets == SelectionOffsets(start, end)
                    assert [
                        region.global_line_index for region in result.line_regions
                    ] == list(indices)
                    then = perf_counter()
                    result.to_response(fallback_pages=[])
                    response_ms = (perf_counter() - then) * 1000
                event.remove(engine, "before_cursor_execute", sql)
                then = perf_counter()
                sentence_indices_for_span(sentences, start, end)
                sentence_ms = (perf_counter() - then) * 1000
                samples.append(
                    dict(
                        counts,
                        expansion_ms=expansion_ms,
                        response_ms=response_ms,
                        sentence_ms=sentence_ms,
                        sentence_visits=sentences.visits,
                    )
                )
            print(
                json.dumps(
                    dict(
                        statements=count,
                        location=location,
                        mode=mode,
                        **{
                            key: median(sample.get(key, 0) for sample in samples)
                            for key in set().union(
                                *(sample.keys() for sample in samples)
                            )
                        },
                    )
                )
            )
    engine.dispose()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[100, 1000])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    for count in args.sizes:
        await benchmark(count, args.repeats)


if __name__ == "__main__":
    asyncio.run(main())
