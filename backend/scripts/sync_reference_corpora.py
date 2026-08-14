"""Synchronize the local nLab and Stacks reference corpora."""

from __future__ import annotations

import argparse
import asyncio

from app.core.config import get_settings
from app.db.session import task_session_factory_context
from app.references.models import ReferenceSource
from app.references.sync import (
    CorpusSyncProgress,
    CorpusSyncResult,
    ReferenceCorpusSynchronizer,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources",
        nargs="*",
        choices=[source.value for source in ReferenceSource],
        help="Corpora to synchronize (default: both).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Reparse and rechunk every selected document at the fetched commit.",
    )
    return parser


async def _run(sources: list[str], *, rebuild: bool = False) -> None:
    settings = get_settings()

    def report(progress: CorpusSyncProgress) -> None:
        if rendered := _format_progress(progress):
            print(rendered, flush=True)

    async with task_session_factory_context() as session_factory:
        synchronizer = ReferenceCorpusSynchronizer(
            session_factory,
            settings=settings,
            progress_reporter=report,
        )
        for value in sources:
            result = await synchronizer.synchronize(
                ReferenceSource(value), rebuild=rebuild
            )
            state = _result_state(result)
            print(
                f"{result.source.value}: {state} at {result.current_commit} "
                f"({result.changed_documents} changed, "
                f"{result.deleted_documents} deleted)"
            )


def _format_progress(progress: CorpusSyncProgress) -> str | None:
    source = progress.source.value
    if progress.stage == "preparing":
        return f"{source}: preparing commit-pinned local checkout"
    if progress.stage in {"applying", "rebuilding"}:
        return (
            f"{source}: {progress.stage} documents "
            f"{progress.completed_documents}/{progress.total_documents}"
        )
    return None


def _result_state(result: CorpusSyncResult) -> str:
    if result.rebuilt:
        return "rebuilt"
    return "current" if result.was_current else "updated"


def main() -> None:
    arguments = build_parser().parse_args()
    sources = arguments.sources or [source.value for source in ReferenceSource]
    asyncio.run(_run(sources, rebuild=arguments.rebuild))


if __name__ == "__main__":
    main()
