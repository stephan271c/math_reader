"""Durable publication of already-admitted RAG work."""

from __future__ import annotations

import asyncio
import logging
from typing import Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.document_pipeline.gateway import RAGPhasePublisher
from app.document_pipeline.publication import EnqueuedPipelineTask
from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.document_pipeline.state import DocumentPipelineGenerationStaleError
from app.documents.models import Document
from app.rag.ownership import (
    RAGDispatchReservation,
    RAGLeasePolicy,
    RAGWorkRepository,
)


logger = logging.getLogger(__name__)


class AdmittedRAGPhasePublisher(Protocol):
    """Publish RAG work whose document-level admission is already durable."""

    async def dispatch(self, document_id: UUID) -> EnqueuedPipelineTask | None: ...


class PreparedRAGPhaseDispatcher(Protocol):
    """Admit and publish the automatic statement-to-RAG handoff."""

    async def admit_prepared_handoff_and_dispatch(
        self,
        document_id: UUID,
        *,
        expected_pipeline_generation_id: UUID | None = None,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask | None: ...


class DurableAdmittedRAGPhaseDispatcher:
    """Reserve, publish, and attach one durably admitted RAG delivery."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        lease_policy: RAGLeasePolicy,
        publisher: RAGPhasePublisher,
    ) -> None:
        self.session_factory = session_factory
        self.lease_policy = lease_policy
        self.publisher = publisher

    async def admit_prepared_handoff_and_dispatch(
        self,
        document_id: UUID,
        *,
        expected_pipeline_generation_id: UUID | None = None,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask | None:
        """Durably admit an automatic statement-to-RAG handoff, then publish it."""

        async with self.session_factory() as session:
            admission = await RAGWorkRepository(
                session,
                self.lease_policy,
            ).admit(
                document_id,
                request_id=parent_request_id,
                allow_prepared_handoff=True,
                expected_pipeline_generation_id=(expected_pipeline_generation_id),
            )
            if admission is None:
                current = await session.get(Document, document_id)
                if current is None:
                    raise DocumentPipelineDocumentMissing(
                        f"Document {document_id} was not found."
                    )
                if (
                    expected_pipeline_generation_id is not None
                    and current.pipeline_generation_id
                    != expected_pipeline_generation_id
                ):
                    raise DocumentPipelineGenerationStaleError(
                        f"Pipeline generation {expected_pipeline_generation_id} "
                        f"for document {document_id} is stale."
                    )
                raise RuntimeError(
                    f"Document {document_id} could not admit prepared RAG work."
                )
            await session.commit()
        return await self.dispatch(document_id)

    async def dispatch(self, document_id: UUID) -> EnqueuedPipelineTask | None:
        async with self.session_factory() as session:
            reservation = await RAGWorkRepository(
                session,
                self.lease_policy,
            ).reserve_dispatch(document_id)
            await session.commit()
        if reservation is None:
            return None
        try:
            dispatch = await self.publisher.dispatch_rag(
                document_id,
                parent_request_id=reservation.admitted_request_id,
                run_token=reservation.run_token,
                expected_pipeline_generation_id=(reservation.pipeline_generation_id),
            )
        except Exception:
            try:
                async with self.session_factory() as session:
                    await RAGWorkRepository(
                        session,
                        self.lease_policy,
                    ).dispatch_failed(reservation=reservation)
                    await session.commit()
            except Exception:
                logger.warning(
                    "Failed to record RAG dispatch failure for document %s.",
                    document_id,
                    exc_info=True,
                )
            raise
        attachment = asyncio.create_task(
            self._attach_dispatched_task(reservation, dispatch.celery_task_id)
        )
        cancellation_requested = False
        while not attachment.done():
            try:
                await asyncio.shield(attachment)
            except asyncio.CancelledError:
                cancellation_requested = True
        await attachment
        if cancellation_requested:
            raise asyncio.CancelledError
        await self.publisher.observe_enqueue_best_effort(dispatch)
        return dispatch

    async def _attach_dispatched_task(
        self,
        reservation: RAGDispatchReservation,
        celery_task_id: str,
    ) -> None:
        async with self.session_factory() as session:
            await RAGWorkRepository(
                session,
                self.lease_policy,
            ).attach_dispatched_task(
                reservation=reservation,
                celery_task_id=celery_task_id,
            )
            await session.commit()
