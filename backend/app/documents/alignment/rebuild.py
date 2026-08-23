"""Source-fenced transactional rebuilding of document alignment page shards."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import queue
import threading
from typing import Protocol
from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.alignment.sources import AlignmentPageBuildSource
from app.documents.repositories.alignment import DocumentAlignmentRepository
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.documents.repositories.documents import DocumentsRepository
from doc_processing.layout.artifacts.pdf_line_index import PdfLineIndex
from doc_processing.selection.alignment import (
    AlignmentPageShard,
    iter_alignment_page_shards,
)
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot


@dataclass(frozen=True)
class AlignmentBuildOrReplaceResult:
    """Outcome of replacing the cache; successful replacements always have pages."""

    cache_replaced: bool
    page_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.page_count, int) or isinstance(self.page_count, bool):
            raise TypeError(
                "AlignmentBuildOrReplaceResult.page_count must be an integer."
            )
        if self.page_count < 0:
            raise ValueError(
                "AlignmentBuildOrReplaceResult.page_count must be non-negative."
            )
        if self.cache_replaced and self.page_count == 0:
            raise ValueError(
                "AlignmentBuildOrReplaceResult.cache_replaced=True requires "
                "page_count > 0."
            )
        if not self.cache_replaced and self.page_count != 0:
            raise ValueError(
                "AlignmentBuildOrReplaceResult.cache_replaced=False requires "
                "page_count == 0."
            )

    @property
    def has_pages(self) -> bool:
        return self.page_count > 0

    def __bool__(self) -> bool:
        return self.has_pages


class AlignmentBuildSourceStaleError(RuntimeError):
    """The OCR artifact changed after an alignment repair source was loaded."""


class AlignmentRebuildInvariantError(ValueError):
    """An admitted alignment source produced an invalid rebuild result."""


class _PageShardProducerHandle(Protocol):
    def start(self) -> None: ...

    async def next(self) -> AlignmentPageShard | None: ...

    def stop(self) -> None: ...

    async def join(self) -> None: ...


class AlignmentIndexRebuilder:
    """Atomically rebuild alignment shards from admitted or repaired sources."""

    async def rebuild_alignment_from_source(
        self,
        *,
        source: AlignmentPageBuildSource,
        session: AsyncSession,
        commit_on_success: bool = True,
    ) -> AlignmentBuildOrReplaceResult:
        """Replace all cached page shards from an already validated source snapshot."""

        return await self._replace_alignment_pages(
            source=source,
            session=session,
            commit_on_success=commit_on_success,
        )

    async def _replace_alignment_pages(
        self,
        *,
        source: AlignmentPageBuildSource,
        session: AsyncSession,
        commit_on_success: bool,
    ) -> AlignmentBuildOrReplaceResult:
        alignment_pages = DocumentAlignmentRepository(session)

        try:
            await DocumentPipelineStateService(session).require_current_generation(
                document_id=source.document_id,
                expected_generation_id=source.source.pipeline_generation_id,
                lock=True,
            )
            current_ocr_revision = await DocumentArtifactRepository(
                session
            ).get_ocr_revision(source.document_id)
            if current_ocr_revision != source.ocr_revision:
                raise AlignmentBuildSourceStaleError(
                    f"Alignment source for document {source.document_id} has OCR "
                    f"revision {source.ocr_revision}, but the current revision is "
                    f"{current_ocr_revision}."
                )
            producer: _PageShardProducerHandle = _PageShardProducer(
                document_id=str(source.document_id),
                source=source.source,
                pdf_line_index=source.pdf_line_index,
                ocr_revision=source.ocr_revision,
            )

            try:
                page_count = 0
                alignment_build_id = uuid4()
                async with session.begin_nested():
                    # Delete and stream replacements inside one transaction so
                    # callers do not observe a partially rebuilt cache.
                    await alignment_pages.delete_alignment_pages(
                        document_id=source.document_id
                    )
                    producer.start()
                    pending_pages = 0
                    while True:
                        item = await producer.next()
                        if item is None:
                            break
                        await alignment_pages.add_alignment_page(
                            document_id=source.document_id,
                            shard=item,
                            alignment_build_id=alignment_build_id,
                        )
                        page_count += 1
                        pending_pages += 1
                        if pending_pages >= 10:
                            await session.flush()
                            pending_pages = 0
                    if pending_pages:
                        await session.flush()
                    if page_count == 0:
                        raise AlignmentRebuildInvariantError(
                            "Alignment build for document "
                            f"{source.document_id} produced no page shards."
                        )

                result = AlignmentBuildOrReplaceResult(
                    cache_replaced=True,
                    page_count=page_count,
                )
            finally:
                producer.stop()
                await producer.join()

            if commit_on_success:
                await session.commit()
            return result
        except Exception:
            if commit_on_success:
                await session.rollback()
            raise

    async def rebuild_document_alignment(
        self,
        *,
        document_id: UUID,
        session: AsyncSession,
        commit_on_success: bool = True,
    ) -> AlignmentBuildOrReplaceResult:
        """Repair path that rebuilds from the document artifact source material."""

        source = await DocumentsRepository(session).get_alignment_page_build_source(
            document_id
        )
        if source is None:
            return AlignmentBuildOrReplaceResult(cache_replaced=False, page_count=0)

        try:
            async with session.begin_nested():
                result = await self._replace_alignment_pages(
                    source=source,
                    session=session,
                    commit_on_success=False,
                )

            if commit_on_success:
                await session.commit()
            return result
        except Exception:
            if commit_on_success:
                await session.rollback()
            raise


class _PageShardProducer:
    """Stream page-shard building from a worker thread into async DB writes."""

    def __init__(
        self,
        *,
        document_id: str,
        source: AlignmentSourceSnapshot,
        pdf_line_index: PdfLineIndex,
        ocr_revision: int,
    ) -> None:
        self._document_id = document_id
        self._source = source
        self._pdf_line_index = pdf_line_index
        self._ocr_revision = ocr_revision
        self._queue: queue.Queue[AlignmentPageShard | BaseException | None] = (
            queue.Queue(maxsize=2)
        )
        self._stop = threading.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(asyncio.to_thread(self._produce))

    async def next(self) -> AlignmentPageShard | None:
        item = await asyncio.to_thread(self._queue.get)
        if isinstance(item, BaseException):
            raise item
        return item

    def stop(self) -> None:
        self._stop.set()

    async def join(self) -> None:
        if self._task is not None:
            await self._task

    def _produce(self) -> None:
        try:
            for shard in iter_alignment_page_shards(
                document_id=self._document_id,
                source=self._source,
                pdf_line_index=self._pdf_line_index,
                ocr_revision=self._ocr_revision,
            ):
                if self._stop.is_set():
                    break
                self._put(shard)
        except BaseException as exc:  # pragma: no cover - defensive producer bridge
            self._put(exc)
        finally:
            self._put(None)

    def _put(self, item: AlignmentPageShard | BaseException | None) -> None:
        while True:
            if self._stop.is_set() and item is not None:
                return
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                if self._stop.is_set():
                    return
