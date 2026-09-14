"""Celery boundaries for dispatching and running external-source syncs."""

from __future__ import annotations

import asyncio
from importlib import import_module
import logging
from uuid import UUID

from app.celery_app import celery_app, embedding_runtime
from app.core.config import get_settings
from app.db.session import task_session_factory_context
from app.external_sources.background_sync import (
    ExternalSourceSyncStateService,
    ExternalSourceLeaseLostError,
    ExternalSourcePreferenceChanged,
    dispatch_due_external_sources,
    require_current_preference,
)
from app.external_sources.indexing import external_source_index_fingerprints
from app.external_sources.task_publisher import CeleryExternalSourceTaskPublisher
from app.external_sources.models import ExternalSource
from app.external_sources.sync import ExternalSourceSynchronizer
from app.external_sources.task_names import (
    EXTERNAL_SOURCE_DISPATCH_TASK_NAME,
    EXTERNAL_SOURCE_SYNC_TASK_NAME,
)


settings = get_settings()
logger = logging.getLogger(__name__)


async def dispatch_external_source_syncs() -> tuple[str, ...]:
    async with task_session_factory_context() as session_factory:
        admissions = await dispatch_due_external_sources(
            session_factory,
            CeleryExternalSourceTaskPublisher(settings),
            index_fingerprints=external_source_index_fingerprints(settings),
        )
    return tuple(admission.source for admission in admissions)


async def run_external_source_sync(
    source: str, admission_token: UUID, preference_version: int
) -> None:
    async with task_session_factory_context() as session_factory:
        try:
            async with session_factory() as session, session.begin():
                await require_current_preference(session, source, preference_version)
                lease_token = await ExternalSourceSyncStateService(
                    session
                ).claim_admission(source, admission_token)
        except (ExternalSourceLeaseLostError, ExternalSourcePreferenceChanged):
            logger.info(
                "External-source source=%s attempt=%s stage=discarded-admission",
                source,
                admission_token,
            )
            return
        if source == "wikipedia":
            wikipedia_sync = import_module("app.external_sources.wikipedia_sync")
            synchronizer_type = wikipedia_sync.WikipediaExternalSourceSynchronizer

            synchronizer = synchronizer_type(
                session_factory,
                settings=settings,
                embedding_runtime=embedding_runtime,
            )
            await synchronizer.synchronize_admitted(
                lease_token=lease_token,
                preference_version=preference_version,
            )
            return
        synchronizer = ExternalSourceSynchronizer(
            session_factory,
            settings=settings,
            embedding_runtime=embedding_runtime,
        )
        await synchronizer.synchronize_admitted(
            ExternalSource(source),
            lease_token=lease_token,
            preference_version=preference_version,
        )


@celery_app.task(name=EXTERNAL_SOURCE_DISPATCH_TASK_NAME)
def dispatch_external_source_syncs_task() -> tuple[str, ...]:
    return asyncio.run(dispatch_external_source_syncs())


@celery_app.task(
    name=EXTERNAL_SOURCE_SYNC_TASK_NAME,
    acks_late=True,
    reject_on_worker_lost=True,
    soft_time_limit=settings.external_source_task_soft_time_limit_seconds,
    time_limit=settings.external_source_task_time_limit_seconds,
)
def sync_external_source_task(
    source: str, lease_token: str, preference_version: int
) -> None:
    try:
        asyncio.run(
            run_external_source_sync(source, UUID(lease_token), preference_version)
        )
    except (
        asyncio.CancelledError,
        ExternalSourceLeaseLostError,
        ExternalSourcePreferenceChanged,
    ):
        # The synchronizer has settled or lost its authority. Acknowledge this
        # delivery: a new durable admission owns recovery, and cancellation must
        # not escape as BaseException and needlessly kill the prefork child.
        logger.info(
            "External-source source=%s admission=%s stage=interrupted-delivery",
            source,
            lease_token,
        )


__all__ = [
    "CeleryExternalSourceTaskPublisher",
    "dispatch_external_source_syncs",
    "dispatch_external_source_syncs_task",
    "run_external_source_sync",
    "sync_external_source_task",
]
