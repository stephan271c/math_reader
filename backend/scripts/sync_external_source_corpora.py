"""Synchronize the local nLab and Stacks external-source corpora."""

from __future__ import annotations

import argparse
import asyncio

from app.core.config import get_settings
from app.db.session import task_session_factory_context
from app.external_sources.models import ExternalSource
from app.external_sources.sync import (
    ExternalSourceSyncProgress,
    ExternalSourceSyncResult,
    ExternalSourceSynchronizer,
)
from app.rag.embeddings import EmbeddingModelCache


GIT_EXTERNAL_SOURCES = (ExternalSource.NLAB, ExternalSource.STACKS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources",
        nargs="*",
        choices=[source.value for source in GIT_EXTERNAL_SOURCES],
        help="External-source corpora to synchronize (default: both).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help=(
            "Reparse and rechunk every selected external-source document at the "
            "fetched commit."
        ),
    )
    return parser


async def _run(sources: list[str], *, rebuild: bool = False) -> None:
    settings = get_settings()

    def report(progress: ExternalSourceSyncProgress) -> None:
        if rendered := _format_progress(progress):
            print(rendered, flush=True)

    async with task_session_factory_context() as session_factory:
        synchronizer = ExternalSourceSynchronizer(
            session_factory,
            settings=settings,
            embedding_runtime=EmbeddingModelCache(settings),
            progress_reporter=report,
        )
        for value in sources:
            result = await synchronizer.synchronize(
                ExternalSource(value), rebuild=rebuild
            )
            state = _result_state(result)
            print(
                f"{result.source.value}: {state} at {result.current_commit} "
                f"({result.changed_documents} changed, "
                f"{result.deleted_documents} deleted)"
            )


def _format_progress(progress: ExternalSourceSyncProgress) -> str | None:
    source = progress.source.value
    if progress.stage == "preparing":
        return f"{source}: preparing commit-pinned local checkout"
    if progress.stage in {"applying", "rebuilding"}:
        return (
            f"{source}: {progress.stage} documents "
            f"{progress.completed_documents}/{progress.total_documents}"
        )
    return None


def _result_state(result: ExternalSourceSyncResult) -> str:
    if result.rebuilt:
        return "rebuilt"
    return "current" if result.was_current else "updated"


def main() -> None:
    arguments = build_parser().parse_args()
    sources = arguments.sources or [source.value for source in GIT_EXTERNAL_SOURCES]
    asyncio.run(_run(sources, rebuild=arguments.rebuild))


if __name__ == "__main__":
    main()
