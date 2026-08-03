"""Publication of generation-fenced, already-admitted RAG work."""

from __future__ import annotations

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
    RAGExecutionFence,
    RAGLeasePolicy,
    RAGWorkAdmission,
    RAGWorkRepository,
)


logger = logging.getLogger(__name__)


class AdmittedRAGPhasePublisher(Protocol):
    """Publish RAG work whose document-level admission is already durable."""

    async def dispatch(
        self,
        admission: RAGWorkAdmission,
        *,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask: ...


class PreparedRAGPhaseDispatcher(Protocol):
    """Admit and publish the automatic statement-to-RAG handoff."""

    async def admit_prepared_handoff_and_dispatch(
        self,
        document_id: UUID,
        *,
        expected_pipeline_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask | None: ...


class DurableAdmittedRAGPhaseDispatcher:
    """Publish one directly generation-fenced RAG delivery."""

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
        expected_pipeline_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask | None:
        """Durably admit an automatic statement-to-RAG handoff, then publish it."""

        async with self.session_factory() as session:
            admission = await RAGWorkRepository(
                session,
                self.lease_policy,
            ).admit(
                document_id,
                allow_prepared_handoff=True,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
            )
            if admission is None:
                current = await session.get(Document, document_id)
                if current is None:
                    raise DocumentPipelineDocumentMissing(
                        f"Document {document_id} was not found."
                    )
                if current.pipeline_generation_id != expected_pipeline_generation_id:
                    raise DocumentPipelineGenerationStaleError(
                        f"Pipeline generation {expected_pipeline_generation_id} "
                        f"for document {document_id} is stale."
                    )
                raise RuntimeError(
                    f"Document {document_id} could not admit prepared RAG work."
                )
            await session.commit()
        if not admission.should_dispatch:
            return None
        return await self.dispatch(
            admission,
            parent_request_id=parent_request_id,
        )

    async def dispatch(
        self,
        admission: RAGWorkAdmission,
        *,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        document_id = admission.document.id
        fence = RAGExecutionFence(
            document_id=document_id,
            pipeline_generation_id=admission.pipeline_generation_id,
            run_token=admission.run_token,
        )
        try:
            dispatch = await self.publisher.dispatch_rag(
                document_id,
                parent_request_id=parent_request_id,
                run_token=admission.run_token,
                expected_pipeline_generation_id=admission.pipeline_generation_id,
            )
        except Exception:
            try:
                async with self.session_factory() as session:
                    await RAGWorkRepository(
                        session,
                        self.lease_policy,
                    ).interrupt_if_current(fence=fence)
                    await session.commit()
            except Exception:
                logger.warning(
                    "Failed to record RAG dispatch failure for document %s.",
                    document_id,
                    exc_info=True,
                )
            raise
        await self.publisher.observe_enqueue_best_effort(dispatch)
        return dispatch
