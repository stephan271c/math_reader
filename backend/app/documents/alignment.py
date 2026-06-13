from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging
import queue
import threading
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.alignment_repository import DocumentAlignmentRepository
from app.documents.artifact_repository import (
    artifact_source_hashes,
    set_artifact_source_hashes,
)
from app.documents.models import Document
from app.documents.repository import DocumentsRepository
from app.db.sanitization import strip_nul_chars
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_VERSION,
    SelectionAlignmentPageShard,
    iter_selection_alignment_page_shards,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlignmentRebuildResult:
    rebuilt: bool
    error_type: str | None = None
    error_message: str | None = None

    def __bool__(self) -> bool:
        return self.rebuilt


class AlignmentIndexService:
    """Build and serve current page-sharded selection alignment indexes.

    Currentness is owned here rather than by runtime selection resolution:
    stored shards are trusted only when their alignment version and source
    hashes match the document artifact, otherwise this service attempts a
    rebuild and returns no stale shards if that rebuild cannot be verified.
    """

    async def rebuild_all_alignment_pages(
        self,
        *,
        document: Document,
        session: AsyncSession,
        commit_on_rebuild: bool = True,
    ) -> AlignmentRebuildResult:
        documents = DocumentsRepository(session)
        alignment_pages = DocumentAlignmentRepository(session)
        full_document = await documents.get_for_alignment_rebuild(document.id)
        artifact = full_document.artifact if full_document else None
        if (
            artifact is None
            or artifact.ocr_markdown is None
            or artifact.ocr_blocks_json is None
        ):
            return AlignmentRebuildResult(rebuilt=False)

        set_artifact_source_hashes(artifact)
        produced_any = False
        producer: _PageShardProducer | None = None

        try:
            producer = _PageShardProducer(
                document_id=str(document.id),
                markdown_text=artifact.ocr_markdown,
                ocr_blocks=artifact.ocr_blocks_json,
                source_pdf=artifact.source_pdf,
            )
            async with session.begin_nested():
                await alignment_pages.delete_alignment_pages(document_id=document.id)
                producer.start()
                pending_pages = 0
                while True:
                    item = await producer.next()
                    if item is None:
                        break
                    await alignment_pages.add_alignment_page(
                        document_id=document.id,
                        shard=item,
                    )
                    produced_any = True
                    pending_pages += 1
                    if pending_pages >= 10:
                        await session.flush()
                        pending_pages = 0
                if pending_pages:
                    await session.flush()

            if commit_on_rebuild:
                await session.commit()
            return AlignmentRebuildResult(rebuilt=produced_any)
        except Exception as exc:
            if producer is not None:
                producer.stop()
            logger.warning(
                "Failed to rebuild selection alignment pages for document %s",
                document.id,
                exc_info=True,
            )
            if commit_on_rebuild:
                await session.rollback()
            return AlignmentRebuildResult(
                rebuilt=False,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
        finally:
            if producer is not None:
                producer.stop()
                await producer.join()

    async def get_current_page_shards(
        self,
        *,
        document: Document,
        page_indices: set[int],
        session: AsyncSession,
        commit_on_rebuild: bool = True,
    ) -> list[dict[str, Any]]:
        if not page_indices:
            return []

        documents = DocumentsRepository(session)
        alignment_pages = DocumentAlignmentRepository(session)
        artifact = document.artifact
        if artifact is None or artifact.ocr_markdown is None:
            raise ValueError(
                "get_current_page_shards requires a document loaded for selection "
                "resolution"
            )

        current_hashes = artifact_source_hashes(artifact)
        stored_pages = await alignment_pages.list_alignment_pages(
            document_id=document.id,
            page_indices=sorted(page_indices),
        )
        if len(stored_pages) == len(page_indices) and self._pages_are_current(
            stored_pages,
            current_hashes,
        ):
            return [page.alignment_json for page in stored_pages]

        # If any requested shard is missing or stale, rebuild the document-wide
        # alignment-page cache, then reload and validate only the requested pages.
        rebuilt = await self.rebuild_all_alignment_pages(
            document=document,
            session=session,
            commit_on_rebuild=commit_on_rebuild,
        )
        if not rebuilt:
            return []

        refreshed_document = await documents.get_for_selection_resolution(document.id)
        refreshed_hashes = artifact_source_hashes(
            refreshed_document.artifact if refreshed_document else None
        )
        stored_pages = await alignment_pages.list_alignment_pages(
            document_id=document.id,
            page_indices=sorted(page_indices),
        )
        if len(stored_pages) == len(page_indices) and self._pages_are_current(
            stored_pages,
            refreshed_hashes,
        ):
            return [page.alignment_json for page in stored_pages]
        return []

    async def get_current_page_summary(
        self,
        *,
        document: Document,
        page_index: int,
        session: AsyncSession,
        commit_on_rebuild: bool = True,
    ) -> dict[str, Any] | None:
        documents = DocumentsRepository(session)
        artifact = document.artifact
        if artifact is None:
            raise ValueError(
                "get_current_page_summary requires a document loaded for page summary"
            )

        summary = await self._fresh_page_summary(
            document=document,
            page_index=page_index,
            session=session,
            source_hashes=artifact_source_hashes(artifact),
        )
        if summary is not None:
            return summary

        # A missing or stale page summary triggers a document-wide cache rebuild;
        # only the requested page summary is returned after revalidation.
        rebuilt = await self.rebuild_all_alignment_pages(
            document=document,
            session=session,
            commit_on_rebuild=commit_on_rebuild,
        )
        if not rebuilt:
            return None

        refreshed_document = await documents.get_for_page_summary(document.id)
        refreshed_hashes = artifact_source_hashes(
            refreshed_document.artifact if refreshed_document else None
        )
        return await self._fresh_page_summary(
            document=document,
            page_index=page_index,
            session=session,
            source_hashes=refreshed_hashes,
        )

    async def _fresh_page_summary(
        self,
        *,
        document: Document,
        page_index: int,
        session: AsyncSession,
        source_hashes: dict[str, str | None],
    ) -> dict[str, Any] | None:
        page = await DocumentAlignmentRepository(session).get_alignment_page(
            document_id=document.id,
            page_index=page_index,
        )
        if page is None:
            return None
        if not self._pages_are_current([page], source_hashes):
            return None
        if page.markdown_start_line is None or page.markdown_end_line is None:
            return None
        return {
            "page_index": page.page_index,
            "markdown_start_offset": page.markdown_start_offset,
            "markdown_end_offset": page.markdown_end_offset,
            "markdown_start_line": page.markdown_start_line,
            "markdown_end_line": page.markdown_end_line,
            "confidence": page.confidence or "medium",
        }

    def _pages_are_current(
        self,
        pages: list[Any],
        source_hashes: dict[str, str | None],
    ) -> bool:
        if (
            not pages
            or source_hashes.get("ocr_markdown_sha256") is None
            or source_hashes.get("ocr_blocks_sha256") is None
        ):
            return False
        return all(
            page.alignment_version == SELECTION_ALIGNMENT_VERSION
            and page.source_ocr_markdown_sha256 == source_hashes["ocr_markdown_sha256"]
            and page.source_ocr_blocks_sha256 == source_hashes["ocr_blocks_sha256"]
            and page.source_pdf_sha256 == source_hashes["source_pdf_sha256"]
            for page in pages
        )


class _PageShardProducer:
    def __init__(
        self,
        *,
        document_id: str,
        markdown_text: str,
        ocr_blocks: OcrBlocksPayload,
        source_pdf: bytes | None,
    ) -> None:
        self._document_id = document_id
        self._markdown_text = markdown_text
        self._ocr_blocks = ocr_blocks
        self._source_pdf = source_pdf
        self._queue: queue.Queue[SelectionAlignmentPageShard | BaseException | None] = (
            queue.Queue(maxsize=2)
        )
        self._stop = threading.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(asyncio.to_thread(self._produce))

    async def next(self) -> SelectionAlignmentPageShard | None:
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
            for shard in iter_selection_alignment_page_shards(
                document_id=self._document_id,
                markdown_text=self._markdown_text,
                ocr_blocks=self._ocr_blocks,
                source_pdf=self._source_pdf,
            ):
                if self._stop.is_set():
                    break
                self._put(strip_nul_chars(shard))
        except BaseException as exc:  # pragma: no cover - defensive producer bridge
            self._put(exc)
        finally:
            self._put(None)

    def _put(self, item: SelectionAlignmentPageShard | BaseException | None) -> None:
        while True:
            if self._stop.is_set() and item is not None:
                return
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                if self._stop.is_set():
                    return
                continue
