"""Synchronize the local nLab and Stacks external-source corpora."""

from __future__ import annotations

import argparse
import asyncio
import sys

from app.core.config import Settings, get_settings
from app.db.session import task_session_factory_context
from app.external_sources.models import ExternalSource
from app.external_sources.sync import (
    ExternalSourceSyncProgress,
    ExternalSourceSyncResult,
    ExternalSourceSynchronizer,
)
from app.rag.embeddings import EmbeddingModelCache
from app.settings.application_preferences import (
    ApplicationPreferencesRepository,
    VectorEmbeddingPreference,
    resolve_process_application_preferences_path,
)
from app.settings.vector_embedding_runtime import resolve_vector_embedding_device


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
    preference, settings = _resolve_embedding_settings(get_settings())
    if preference.device == "gpu" and settings.embedding_device == "cpu":
        print(
            "WARNING: GPU embeddings are configured, but this PyTorch runtime "
            "has no supported GPU; using CPU.",
            file=sys.stderr,
            flush=True,
        )
    print(
        "Vector embedding device: "
        f"{settings.embedding_device} (saved mode: {preference.device}).",
        flush=True,
    )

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
                f"{result.deleted_documents} deleted; "
                f"{result.parsed_documents} parsed, "
                f"{result.retained_chunks} chunks retained, "
                f"{result.vectors_reused} vectors reused, "
                f"{result.vectors_computed} vectors computed; "
                f"inference calls={result.inference_call_count}, "
                f"requested vectors={result.requested_vector_count}, "
                f"effective batches={result.effective_batch_sizes}, "
                "oversized single-item batches="
                f"{result.oversized_single_item_batches}, "
                "isolated over-target documents="
                f"{len(result.over_target_singletons)})"
            )


def _resolve_embedding_settings(
    settings: Settings,
) -> tuple[VectorEmbeddingPreference, Settings]:
    """Apply the saved application mode to one standalone command process."""

    repository = ApplicationPreferencesRepository(
        resolve_process_application_preferences_path()
    )
    preference = repository.read_vector_embeddings()
    device = resolve_vector_embedding_device(preference)
    return preference, settings.model_copy(update={"embedding_device": device})


def _format_progress(progress: ExternalSourceSyncProgress) -> str | None:
    source = progress.source.value
    if progress.stage == "preparing":
        return f"{source}: preparing commit-pinned local checkout"
    if progress.stage in {"applying", "rebuilding"}:
        return (
            f"{source}: {progress.stage} documents "
            f"{progress.completed_documents}/{progress.total_documents}; "
            f"parsed={progress.parsed_documents}, "
            f"chunks={progress.retained_chunks}, "
            f"vectors(reused={progress.vectors_reused}, "
            f"computed={progress.vectors_computed}); "
            f"inference(calls={progress.inference_call_count}, "
            f"requested={progress.requested_vector_count}, "
            f"batches={progress.effective_batch_sizes}, "
            f"oversized={progress.oversized_single_item_batches}, "
            "isolated-over-target="
            f"{len(progress.over_target_singletons)})"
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
