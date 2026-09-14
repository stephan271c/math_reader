"""Evaluate synchronized external-source lexical rankings and passage evidence."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import task_session_factory_context
from app.external_sources.models import (
    ExternalSourceSyncState,
    ExternalSourceDocument,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
    ExternalSource,
)
from app.external_sources.retrieval import (
    MAX_EXTERNAL_SOURCE_RESULTS_PER_SOURCE,
    ExternalSourceRetrievalService,
    ExternalSourceSearchResult,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIXTURE = (
    REPOSITORY_ROOT
    / "backend/evaluation/benchmarks/external_source_search/judged_queries.json"
)


@dataclass(frozen=True, slots=True)
class JudgedQuery:
    case_id: str
    query: str
    sources: tuple[ExternalSource, ...]
    relevant: tuple[str, ...]
    kind: str
    passage_terms: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PassageObservation:
    """Returned context, including identities hidden by a mixed passage URL."""

    identities: tuple[str, ...]
    chunk_key: str
    heading_path: tuple[str, ...]
    start_line: int
    start_offset: int
    end_offset: int
    canonical_chars: int
    model_input_chars: int
    evidence_matches_source: bool
    missing_passage_terms: tuple[str, ...]
    context_excerpt: str


@dataclass(frozen=True, slots=True)
class QueryObservation:
    case_id: str
    source: str
    kind: str
    relevant: tuple[str, ...]
    returned: tuple[str, ...]
    first_relevant_rank: int | None
    elapsed_ms: float
    passages: tuple[PassageObservation, ...] = ()
    passage_terms: tuple[str, ...] = ()


def load_judgments(path: Path) -> tuple[int, tuple[JudgedQuery, ...]]:
    """Load the versioned fixture and reject ambiguous evaluation inputs."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("External-source judgment fixture schema_version must be 1.")
    cutoff = payload.get("cutoff")
    if (
        not isinstance(cutoff, int)
        or isinstance(cutoff, bool)
        or not 1 <= cutoff <= MAX_EXTERNAL_SOURCE_RESULTS_PER_SOURCE
    ):
        raise ValueError(
            "External-source judgment fixture cutoff must be an integer supported by "
            "ExternalSourceRetrievalService."
        )
    raw_queries = payload.get("queries")
    if not isinstance(raw_queries, list) or not raw_queries:
        raise ValueError("External-source judgment fixture requires non-empty queries.")

    queries: list[JudgedQuery] = []
    seen_ids: set[str] = set()
    for raw in raw_queries:
        if not isinstance(raw, dict):
            raise ValueError("Every external-source judgment must be an object.")
        case_id = _required_string(raw, "id")
        if case_id in seen_ids:
            raise ValueError(f"Duplicate external-source judgment id: {case_id}")
        seen_ids.add(case_id)
        raw_sources = raw.get("sources")
        raw_relevant = raw.get("relevant")
        if not isinstance(raw_sources, list) or not raw_sources:
            raise ValueError(f"External-source judgment {case_id} requires sources.")
        if not isinstance(raw_relevant, list) or any(
            not isinstance(value, str) or not value for value in raw_relevant
        ):
            raise ValueError(
                f"External-source judgment {case_id} has invalid relevance."
            )
        sources = tuple(dict.fromkeys(ExternalSource(value) for value in raw_sources))
        relevant = tuple(raw_relevant)
        passage_terms = raw.get("passage_terms", [])
        if not isinstance(passage_terms, list) or any(
            not isinstance(term, str) or not term.strip() for term in passage_terms
        ):
            raise ValueError(
                f"External-source judgment {case_id} has invalid passage terms."
            )
        allowed_prefixes = {f"{source.value}:" for source in sources}
        if any(
            not any(value.startswith(prefix) for prefix in allowed_prefixes)
            for value in relevant
        ):
            raise ValueError(
                f"External-source judgment {case_id} has relevance outside its sources."
            )
        queries.append(
            JudgedQuery(
                case_id=case_id,
                query=_required_string(raw, "query"),
                sources=sources,
                relevant=relevant,
                kind=_required_string(raw, "kind"),
                passage_terms=tuple(passage_terms),
            )
        )
    return cutoff, tuple(queries)


def calculate_source_metrics(
    observations: tuple[QueryObservation, ...], *, cutoff: int
) -> dict[str, object]:
    """Calculate source-local retrieval metrics from deterministic rankings."""

    positive = [observation for observation in observations if observation.relevant]
    relevant_count = sum(len(set(observation.relevant)) for observation in positive)
    recalled_count = sum(
        len(set(observation.relevant) & _returned_identities(observation, cutoff))
        for observation in positive
    )
    reciprocal_ranks = [
        0.0
        if observation.first_relevant_rank is None
        else 1 / observation.first_relevant_rank
        for observation in positive
    ]
    negative_hits = {
        observation.case_id: len(observation.returned[:cutoff])
        for observation in observations
        if observation.kind == "negative"
    }
    latencies = [observation.elapsed_ms for observation in observations]
    passages = [passage for item in observations for passage in item.passages[:cutoff]]
    context_judgments = [item for item in positive if item.passage_terms]
    context_hits = sum(
        any(
            set(passage.identities) & set(item.relevant)
            and not passage.missing_passage_terms
            and passage.evidence_matches_source
            for passage in item.passages[:cutoff]
        )
        for item in context_judgments
    )
    return {
        "positive_query_count": len(positive),
        "relevant_item_count": relevant_count,
        "recalled_item_count": recalled_count,
        f"recall_at_{cutoff}": _rounded_ratio(recalled_count, relevant_count),
        "mrr_positive": _rounded_mean(reciprocal_ranks),
        "negative_query_hit_count": sum(negative_hits.values()),
        "negative_query_hits": negative_hits,
        "passage_evidence_mismatch_count": sum(
            not passage.evidence_matches_source for passage in passages
        ),
        "passage_context_judgment_count": len(context_judgments),
        f"passage_context_hit_rate_at_{cutoff}": _rounded_ratio(
            context_hits, len(context_judgments)
        ),
        "returned_model_input_chars": {
            "p50": _rounded_number(
                _percentile([p.model_input_chars for p in passages], 0.50)
            ),
            "p95": _rounded_number(
                _percentile([p.model_input_chars for p in passages], 0.95)
            ),
            "maximum": max((p.model_input_chars for p in passages), default=0),
        },
        "latency_ms": {
            "p50": round(_percentile(latencies, 0.50), 3),
            "p95": round(_percentile(latencies, 0.95), 3),
        },
    }


async def evaluate(
    session: AsyncSession,
    queries: tuple[JudgedQuery, ...],
    *,
    cutoff: int,
) -> tuple[QueryObservation, ...]:
    """Invoke production retrieval once per judged query and source."""

    service = ExternalSourceRetrievalService(session)
    observations: list[QueryObservation] = []
    for judged in queries:
        for source in judged.sources:
            started = perf_counter()
            results = await service.search(
                judged.query,
                sources=(source,),
                limit_per_source=cutoff,
            )
            elapsed_ms = (perf_counter() - started) * 1_000
            returned = tuple(_evaluation_identities(result)[0] for result in results)
            passages = []
            for result in results:
                markdown = await session.scalar(
                    select(ExternalSourceDocument.markdown).where(
                        ExternalSourceDocument.source == result.source.value,
                        ExternalSourceDocument.source_key == result.source_key,
                    )
                )
                passages.append(observe_passage(result, judged.passage_terms, markdown))
            relevant = tuple(
                value
                for value in judged.relevant
                if value.startswith(f"{source.value}:")
            )
            first_rank = next(
                (
                    rank
                    for rank, passage in enumerate(passages, start=1)
                    if set(passage.identities) & set(relevant)
                ),
                None,
            )
            observations.append(
                QueryObservation(
                    case_id=judged.case_id,
                    source=source.value,
                    kind=judged.kind,
                    relevant=relevant,
                    returned=returned,
                    first_relevant_rank=first_rank,
                    elapsed_ms=round(elapsed_ms, 3),
                    passages=tuple(passages),
                    passage_terms=judged.passage_terms,
                )
            )
    return tuple(observations)


async def build_report(
    session: AsyncSession,
    queries: tuple[JudgedQuery, ...],
    *,
    cutoff: int,
    fixture: Path,
) -> dict[str, object]:
    """Build a report inside a caller-enforced read-only transaction."""

    settings = get_settings()
    sources = tuple(
        dict.fromkeys(source for query in queries for source in query.sources)
    )
    commits = {
        source.value: await session.scalar(
            select(ExternalSourceSyncState.upstream_commit).where(
                ExternalSourceSyncState.source == source.value
            )
        )
        for source in sources
    }
    missing = [source for source, commit in commits.items() if commit is None]
    if missing:
        raise RuntimeError(
            "Synchronize external-source corpora before evaluation; missing state for: "
            + ", ".join(missing)
        )
    structure = {
        source.value: await _structural_summary(session, source) for source in sources
    }
    observations = await evaluate(session, queries, cutoff=cutoff)
    metrics = {
        source.value: calculate_source_metrics(
            tuple(
                observation
                for observation in observations
                if observation.source == source.value
            ),
            cutoff=cutoff,
        )
        for source in sources
    }
    return {
        "schema_version": 1,
        "run_metadata": {
            "generated_at": datetime.now(UTC).isoformat(),
            "fixture": str(fixture.resolve()),
            "timing_clock": "time.perf_counter",
            "retrieval_mode": "lexical_exact_first",
            "embedding_evaluation": "Not run: model-input character lengths are not token counts or truncation measurements.",
        },
        "cutoff": cutoff,
        "chunk_soft_chars": {
            "minimum": settings.external_source_chunk_soft_min_chars,
            "maximum": settings.external_source_chunk_soft_max_chars,
        },
        "upstream_commits": commits,
        "structure": structure,
        "metrics": metrics,
        "observations": [asdict(observation) for observation in observations],
    }


async def _structural_summary(
    session: AsyncSession, source: ExternalSource
) -> dict[str, object]:
    document_count = await session.scalar(
        select(func.count())
        .select_from(ExternalSourceDocument)
        .where(ExternalSourceDocument.source == source.value)
    )
    section_sizes = await _size_summary(session, ExternalSourceSection, source)
    chunk_sizes = await _size_summary(
        session,
        ExternalSourceSearchChunk,
        source,
    )
    return {
        "document_count": int(document_count or 0),
        "section_character_sizes": section_sizes,
        "chunk_character_sizes": chunk_sizes,
    }


async def _size_summary(
    session: AsyncSession,
    model: type[ExternalSourceSection] | type[ExternalSourceSearchChunk],
    source: ExternalSource,
) -> dict[str, int | float]:
    length = model.end_offset - model.start_offset
    row = (
        await session.execute(
            select(
                func.count(),
                func.min(length),
                func.percentile_cont(0.50).within_group(length),
                func.percentile_cont(0.95).within_group(length),
                func.percentile_cont(0.99).within_group(length),
                func.max(length),
            )
            .join(
                ExternalSourceDocument,
                model.document_id == ExternalSourceDocument.id,
            )
            .where(ExternalSourceDocument.source == source.value)
        )
    ).one()
    return {
        "count": int(row[0]),
        "minimum": int(row[1] or 0),
        "p50": _rounded_number(row[2]),
        "p95": _rounded_number(row[3]),
        "p99": _rounded_number(row[4]),
        "maximum": int(row[5] or 0),
    }


def _evaluation_identities(result: ExternalSourceSearchResult) -> tuple[str, ...]:
    if result.source is ExternalSource.STACKS:
        tags = ([result.section_tag] if result.section_tag else []) + [
            key.split(":")[1] for key in result.section_keys if key.startswith("tag:")
        ]
        return tuple(dict.fromkeys(f"stacks:{tag.upper()}" for tag in tags)) or (
            f"stacks:document:{result.source_key}",
        )
    return (f"{result.source.value}:{_slug(result.title)}",)


def _returned_identities(observation: QueryObservation, cutoff: int) -> set[str]:
    if observation.passages:
        return {
            identity
            for passage in observation.passages[:cutoff]
            for identity in passage.identities
        }
    return set(observation.returned[:cutoff])


def observe_passage(
    result: ExternalSourceSearchResult,
    passage_terms: tuple[str, ...],
    markdown: str | None,
) -> PassageObservation:
    """Check citation evidence against canonical source, independently of read start line."""

    return PassageObservation(
        identities=_evaluation_identities(result),
        chunk_key=result.chunk_key,
        heading_path=result.heading_path,
        start_line=result.start_line,
        start_offset=result.start_offset,
        end_offset=result.end_offset,
        canonical_chars=len(result.canonical_text),
        model_input_chars=len(result.model_text),
        evidence_matches_source=(
            markdown is not None
            and 0 <= result.start_offset < result.end_offset <= len(markdown)
            and markdown[result.start_offset : result.end_offset]
            == result.canonical_text
        ),
        missing_passage_terms=tuple(
            term
            for term in passage_terms
            if term.casefold() not in result.model_text.casefold()
        ),
        context_excerpt=result.model_text[:1200],
    )


def _slug(value: str) -> str:
    characters = [
        character if character.isalnum() else "-" for character in value.casefold()
    ]
    return "-".join(part for part in "".join(characters).split("-") if part)


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"External-source judgment {key} must be a non-empty string.")
    return value


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _rounded_ratio(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def _rounded_mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 6) if values else 0.0


def _rounded_number(value: Any) -> int | float:
    if value is None:
        return 0
    rounded = round(float(value), 3)
    return int(rounded) if rounded.is_integer() else rounded


async def _run(fixture: Path) -> dict[str, object]:
    cutoff, queries = load_judgments(fixture)
    async with task_session_factory_context() as session_factory:
        async with session_factory() as session, session.begin():
            # PostgreSQL enforces the evaluator's no-corpus-mutation contract.
            await session.execute(text("SET TRANSACTION READ ONLY"))
            return await build_report(
                session,
                queries,
                cutoff=cutoff,
                fixture=fixture,
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument("--output", type=Path)
    return parser


def main() -> int:
    arguments = build_parser().parse_args()
    report = asyncio.run(_run(arguments.fixture))
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is not None:
        arguments.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
