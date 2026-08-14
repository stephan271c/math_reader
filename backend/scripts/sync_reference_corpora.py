"""Synchronize the local nLab and Stacks reference corpora."""

from __future__ import annotations

import argparse
import asyncio

from app.core.config import get_settings
from app.db.session import task_session_factory_context
from app.references.models import ReferenceSource
from app.references.sync import CorpusSyncProgress, ReferenceCorpusSynchronizer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources",
        nargs="*",
        choices=[source.value for source in ReferenceSource],
        help="Corpora to synchronize (default: both).",
    )
    return parser


async def _run(sources: list[str]) -> None:
    settings = get_settings()

    def report(progress: CorpusSyncProgress) -> None:
        source = progress.source.value
        if progress.stage == "preparing":
            print(f"{source}: preparing commit-pinned local checkout", flush=True)
        elif progress.stage == "applying":
            print(
                f"{source}: applying documents "
                f"{progress.completed_documents}/{progress.total_documents}",
                flush=True,
            )

    async with task_session_factory_context() as session_factory:
        synchronizer = ReferenceCorpusSynchronizer(
            session_factory,
            settings=settings,
            progress_reporter=report,
        )
        for value in sources:
            result = await synchronizer.synchronize(ReferenceSource(value))
            state = "current" if result.was_current else "updated"
            print(
                f"{result.source.value}: {state} at {result.current_commit} "
                f"({result.changed_documents} changed, "
                f"{result.deleted_documents} deleted)"
            )


def main() -> None:
    arguments = build_parser().parse_args()
    sources = arguments.sources or [source.value for source in ReferenceSource]
    asyncio.run(_run(sources))


if __name__ == "__main__":
    main()
